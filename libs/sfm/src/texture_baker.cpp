#include "observe/sfm/texture_baker.hpp"
#include "observe/core/exif_reader.hpp"
#include "observe/core/path_utf8.hpp"

#include <stb_image.h>
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace observe::sfm {

namespace {

using namespace observe::core;

bool is_cancelled(const std::atomic<bool>* flag) noexcept {
    return flag != nullptr && flag->load(std::memory_order_relaxed);
}

void report_prog(const SfmProgressCallback& cb, float frac, std::string stage, std::string detail = {}) {
    if (!cb) return;
    cb(SfmProgress{std::clamp(frac, 0.0f, 1.0f), std::move(stage), std::move(detail)});
}

int choose_threads(int req, std::size_t items) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    int t = req > 0 ? req : std::clamp(hw, 1, 16);
    t = std::clamp(t, 1, 16);
    if (items < static_cast<std::size_t>(t)) t = std::max(1, static_cast<int>(items));
    return t;
}

template <typename Fn>
void parallel_for_tex(std::size_t count, int max_threads, const std::atomic<bool>* cancel_flag, Fn&& fn) {
    if (count == 0) return;
    const int threads = choose_threads(max_threads, count);
    if (threads <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            if (is_cancelled(cancel_flag)) break;
            fn(i);
        }
        return;
    }
    std::atomic<std::size_t> next_i{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            while (!is_cancelled(cancel_flag)) {
                const std::size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                fn(i);
            }
        });
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
}

bool point_in_poly_uv(const std::vector<glm::vec2>& poly, float u, float v) noexcept {
    if (poly.size() < 3) return false;
    bool inside = false;
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const float yi = poly[i].y, yj = poly[j].y;
        const float xi = poly[i].x, xj = poly[j].x;
        if (((yi > v) != (yj > v)) && (u < (xj - xi) * (v - yi) / (yj - yi + 1e-12f) + xi)) {
            inside = !inside;
        }
    }
    return inside;
}

std::vector<unsigned char> orient_rgba_tex(const unsigned char* src, int sw, int sh, int orientation, int& ow, int& oh) {
    if (orientation == 6) {
        ow = sh; oh = sw;
        std::vector<unsigned char> rot(static_cast<std::size_t>(ow) * oh * 4);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const std::size_t si = (static_cast<std::size_t>(y) * sw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(x) * ow + (sh - 1 - y)) * 4;
                for (int c = 0; c < 4; ++c) rot[di + c] = src[si + c];
            }
        }
        return rot;
    }
    if (orientation == 8) {
        ow = sh; oh = sw;
        std::vector<unsigned char> rot(static_cast<std::size_t>(ow) * oh * 4);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const std::size_t si = (static_cast<std::size_t>(y) * sw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(sw - 1 - x) * ow + y) * 4;
                for (int c = 0; c < 4; ++c) rot[di + c] = src[si + c];
            }
        }
        return rot;
    }
    if (orientation == 3) {
        ow = sw; oh = sh;
        std::vector<unsigned char> rot(static_cast<std::size_t>(ow) * oh * 4);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const std::size_t si = (static_cast<std::size_t>(y) * sw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(sh - 1 - y) * ow + (sw - 1 - x)) * 4;
                for (int c = 0; c < 4; ++c) rot[di + c] = src[si + c];
            }
        }
        return rot;
    }
    ow = sw; oh = sh;
    return std::vector<unsigned char>(src, src + static_cast<std::size_t>(sw) * sh * 4);
}

struct TexView {
    std::string photo_id;
    int w = 0;
    int h = 0;
    Extrinsics ext;
    glm::dvec3 center{0.0};
    IntrinsicsMatrix K; // Exact distorted K scaled to (w, h) -> zero double-resampling blur!
    float sharpness_weight = 1.0f;

    std::vector<std::uint8_t> rgb;         // w * h * 3
    std::vector<std::uint8_t> valid_mask;  // Rule R-05: 1 = include_in_texture, 0 = excluded
    std::vector<std::uint8_t> reflective;  // 1 = Reflective class (specular glare downweight)

    // Fast software Z-buffer at reduced resolution for exact visibility / occlusion testing
    int zw = 0;
    int zh = 0;
    double z_scale_x = 1.0;
    double z_scale_y = 1.0;
    std::vector<float> zbuf;
};

inline glm::vec3 sample_view_rgb_bilinear(const TexView& v, float px, float py) noexcept {
    const float cx = std::clamp(px - 0.5f, 0.0f, static_cast<float>(v.w - 1));
    const float cy = std::clamp(py - 0.5f, 0.0f, static_cast<float>(v.h - 1));
    const int x0 = std::clamp(static_cast<int>(cx), 0, v.w - 1);
    const int x1 = std::min(x0 + 1, v.w - 1);
    const float tx = cx - static_cast<float>(x0);
    const int y0 = std::clamp(static_cast<int>(cy), 0, v.h - 1);
    const int y1 = std::min(y0 + 1, v.h - 1);
    const float ty = cy - static_cast<float>(y0);

    auto fetch = [&](int ix, int iy) noexcept -> glm::vec3 {
        const std::size_t o = (static_cast<std::size_t>(iy) * v.w + ix) * 3;
        return {v.rgb[o + 0] / 255.0f, v.rgb[o + 1] / 255.0f, v.rgb[o + 2] / 255.0f};
    };
    const glm::vec3 c00 = fetch(x0, y0), c10 = fetch(x1, y0);
    const glm::vec3 c01 = fetch(x0, y1), c11 = fetch(x1, y1);
    return glm::mix(glm::mix(c00, c10, tx), glm::mix(c01, c11, tx), ty);
}

TexView build_tex_view_from_rgba(const unsigned char* rgba,
                                 int img_w,
                                 int img_h,
                                 const Project& project,
                                 const Photo& photo,
                                 std::string_view group_id,
                                 int max_dim) {
    TexView v;
    v.photo_id = photo.id;
    if (!rgba || img_w < 16 || img_h < 16 || !photo.computed_pose.has_value()) return v;

    const int max_side = std::max(img_w, img_h);
    const float sc = (max_side > max_dim && max_dim >= 128)
        ? (static_cast<float>(max_dim) / static_cast<float>(max_side))
        : 1.0f;
    v.w = std::max(32, static_cast<int>(std::round(static_cast<float>(img_w) * sc)));
    v.h = std::max(32, static_cast<int>(std::round(static_cast<float>(img_h) * sc)));

    v.ext = camera_pose_to_extrinsics(*photo.computed_pose);
    v.center = v.ext.camera_center();
    const IntrinsicsMatrix K_orig = resolve_photo_intrinsics(project, photo, img_w, img_h);
    const double sx = static_cast<double>(v.w) / static_cast<double>(img_w);
    const double sy = static_cast<double>(v.h) / static_cast<double>(img_h);
    v.K = {K_orig.fx * sx, K_orig.fy * sy, K_orig.cx * sx, K_orig.cy * sy, K_orig.k1, K_orig.k2};
    v.sharpness_weight = (photo.sharpness_score >= 0.0)
        ? static_cast<float>(std::clamp(photo.sharpness_score / 120.0, 0.45, 1.85))
        : 1.0f;

    const std::size_t npix = static_cast<std::size_t>(v.w) * v.h;
    v.rgb.resize(npix * 3);
    v.valid_mask.assign(npix, 1);
    v.reflective.assign(npix, 0);

    const SemanticClass def_cls = project.effective_default_class(group_id);
    std::array<bool, static_cast<std::size_t>(SemanticClass::Count)> cls_tex_ok{};
    for (std::size_t c = 0; c < cls_tex_ok.size(); ++c) {
        cls_tex_ok[c] = project.effective_policy(group_id, static_cast<SemanticClass>(c)).include_in_texture;
    }

    const float inv_sx = static_cast<float>(img_w) / static_cast<float>(v.w);
    const float inv_sy = static_cast<float>(img_h) / static_cast<float>(v.h);
    const bool has_mask = !photo.bitmap_mask.empty() || !photo.regions.empty();

    auto sample_src = [&](float fx, float fy) noexcept -> glm::vec3 {
        const float cx = std::clamp(fx, 0.0f, static_cast<float>(img_w - 1));
        const float cy = std::clamp(fy, 0.0f, static_cast<float>(img_h - 1));
        const int x0 = std::clamp(static_cast<int>(cx), 0, img_w - 1);
        const int x1 = std::min(x0 + 1, img_w - 1);
        const float tx = cx - static_cast<float>(x0);
        const int y0 = std::clamp(static_cast<int>(cy), 0, img_h - 1);
        const int y1 = std::min(y0 + 1, img_h - 1);
        const float ty = cy - static_cast<float>(y0);
        auto f4 = [&](int px, int py) noexcept -> glm::vec3 {
            const std::size_t o = (static_cast<std::size_t>(py) * img_w + px) * 4;
            return {static_cast<float>(rgba[o + 0]), static_cast<float>(rgba[o + 1]), static_cast<float>(rgba[o + 2])};
        };
        return glm::mix(glm::mix(f4(x0, y0), f4(x1, y0), tx), glm::mix(f4(x0, y1), f4(x1, y1), tx), ty);
    };

    for (int y = 0; y < v.h; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * inv_sy - 0.5f;
        const float v_uv = (static_cast<float>(y) + 0.5f) / static_cast<float>(v.h);
        for (int x = 0; x < v.w; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * inv_sx - 0.5f;
            const std::size_t oi = static_cast<std::size_t>(y) * v.w + x;

            glm::vec3 col(0.0f);
            if (inv_sx > 1.35f || inv_sy > 1.35f) {
                const float hx = 0.25f * inv_sx;
                const float hy = 0.25f * inv_sy;
                col = 0.25f * (sample_src(fx - hx, fy - hy) + sample_src(fx + hx, fy - hy) +
                               sample_src(fx - hx, fy + hy) + sample_src(fx + hx, fy + hy));
            } else {
                col = sample_src(fx, fy);
            }
            v.rgb[oi * 3 + 0] = static_cast<std::uint8_t>(std::clamp(std::lround(col.r), 0L, 255L));
            v.rgb[oi * 3 + 1] = static_cast<std::uint8_t>(std::clamp(std::lround(col.g), 0L, 255L));
            v.rgb[oi * 3 + 2] = static_cast<std::uint8_t>(std::clamp(std::lround(col.b), 0L, 255L));

            bool tex_ok = cls_tex_ok[static_cast<std::size_t>(def_cls)];
            bool is_refl = (def_cls == SemanticClass::Reflective);
            if (has_mask) {
                const float u_uv = (static_cast<float>(x) + 0.5f) / static_cast<float>(v.w);
                if (!photo.bitmap_mask.empty()) {
                    const LayerBits lbits = photo.bitmap_mask.layer_bits_at_uv(u_uv, v_uv);
                    if (lbits != 0) {
                        const SemanticClassPolicy pol = project.effective_policy_for_bits(group_id, lbits);
                        tex_ok = pol.include_in_texture;
                        is_refl = pol.compensate_reflections;
                    }
                } else {
                    LayerBits rbits = 0;
                    for (const auto& reg : photo.regions) {
                        if (point_in_poly_uv(reg.polygon_uv, u_uv, v_uv)) {
                            if (is_modifier_class(reg.semantic_class)) rbits |= semantic_class_bit(reg.semantic_class);
                            else rbits = (rbits & ~kBaseClassBitMask) | semantic_class_bit(reg.semantic_class);
                        }
                    }
                    if (rbits != 0) {
                        const SemanticClassPolicy pol = project.effective_policy_for_bits(group_id, rbits);
                        tex_ok = pol.include_in_texture;
                        is_refl = pol.compensate_reflections;
                    }
                }
            }
            v.valid_mask[oi] = tex_ok ? 1 : 0;
            v.reflective[oi] = is_refl ? 1 : 0;
        }
    }

    // Z-buffer dimensions capped at 640px for fast exact software visibility
    const int zmax = 640;
    const float zsc = (std::max(v.w, v.h) > zmax) ? (static_cast<float>(zmax) / static_cast<float>(std::max(v.w, v.h))) : 1.0f;
    v.zw = std::max(32, static_cast<int>(std::round(static_cast<float>(v.w) * zsc)));
    v.zh = std::max(32, static_cast<int>(std::round(static_cast<float>(v.h) * zsc)));
    v.z_scale_x = static_cast<double>(v.zw) / static_cast<double>(v.w);
    v.z_scale_y = static_cast<double>(v.zh) / static_cast<double>(v.h);
    return v;
}

inline float edge_fn(float ax, float ay, float bx, float by, float cx, float cy) noexcept {
    return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

void rasterize_view_zbuffer(TexView& v, const MeshPreview& mesh) {
    v.zbuf.assign(static_cast<std::size_t>(v.zw) * v.zh, std::numeric_limits<float>::infinity());
    const std::size_t nv = mesh.vertices.size();
    const std::size_t nf = mesh.indices.size() / 3;

    // Project all vertices once for this view (strictly within monotonic forward FOV cone)
    std::vector<glm::vec3> proj(nv, glm::vec3(0.0f, 0.0f, -1.0f));
    for (std::size_t i = 0; i < nv; ++i) {
        const glm::dvec3 Xc = v.ext.world_to_cam(glm::dvec3(mesh.vertices[i]));
        if (!v.K.is_in_fov_cam(Xc, v.w, v.h, 1.35)) continue;
        const glm::dvec2 p = v.K.project_cam(Xc);
        proj[i] = {static_cast<float>(p.x * v.z_scale_x),
                   static_cast<float>(p.y * v.z_scale_y),
                   static_cast<float>(-Xc.z)};
    }

    for (std::size_t f = 0; f < nf; ++f) {
        const auto i0 = mesh.indices[f * 3 + 0];
        const auto i1 = mesh.indices[f * 3 + 1];
        const auto i2 = mesh.indices[f * 3 + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const glm::vec3& p0 = proj[i0];
        const glm::vec3& p1 = proj[i1];
        const glm::vec3& p2 = proj[i2];
        if (p0.z <= 0.0f || p1.z <= 0.0f || p2.z <= 0.0f) continue;

        const float min_x = std::min({p0.x, p1.x, p2.x});
        const float max_x = std::max({p0.x, p1.x, p2.x});
        const float min_y = std::min({p0.y, p1.y, p2.y});
        const float max_y = std::max({p0.y, p1.y, p2.y});
        if (max_x < 0.0f || min_x >= static_cast<float>(v.zw) || max_y < 0.0f || min_y >= static_cast<float>(v.zh)) continue;

        const float area = edge_fn(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y);
        if (std::abs(area) < 1e-5f) continue;
        const float inv_area = 1.0f / area;

        const int x0 = std::max(0, static_cast<int>(std::floor(min_x)));
        const int x1 = std::min(v.zw - 1, static_cast<int>(std::ceil(max_x)));
        const int y0 = std::max(0, static_cast<int>(std::floor(min_y)));
        const int y1 = std::min(v.zh - 1, static_cast<int>(std::ceil(max_y)));
        if ((x1 - x0) > v.zw / 2 || (y1 - y0) > v.zh / 2) continue; // Guard against degenerate giant wrap

        for (int py = y0; py <= y1; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            const std::size_t row = static_cast<std::size_t>(py) * v.zw;
            for (int px = x0; px <= x1; ++px) {
                const float fx = static_cast<float>(px) + 0.5f;
                const float w0 = edge_fn(p1.x, p1.y, p2.x, p2.y, fx, fy) * inv_area;
                const float w1 = edge_fn(p2.x, p2.y, p0.x, p0.y, fx, fy) * inv_area;
                const float w2 = 1.0f - w0 - w1;
                if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                    const float d = w0 * p0.z + w1 * p1.z + w2 * p2.z;
                    float& cur = v.zbuf[row + static_cast<std::size_t>(px)];
                    if (d < cur) cur = d;
                }
            }
        }
    }
}

bool point_visible_in_view(const TexView& v, const glm::dvec3& Xw, glm::dvec2& out_px, double& out_d) noexcept {
    const glm::dvec3 Xc = v.ext.world_to_cam(Xw);
    if (!v.K.is_in_fov_cam(Xc, v.w, v.h, 1.25)) return false;
    out_d = -Xc.z;
    out_px = v.K.project_cam(Xc);
    if (out_px.x < 1.5 || out_px.x >= static_cast<double>(v.w) - 1.5 ||
        out_px.y < 1.5 || out_px.y >= static_cast<double>(v.h) - 1.5) {
        return false;
    }
    const int ix = std::clamp(static_cast<int>(out_px.x), 0, v.w - 1);
    const int iy = std::clamp(static_cast<int>(out_px.y), 0, v.h - 1);
    if (!v.valid_mask[static_cast<std::size_t>(iy) * v.w + ix]) return false;

    // 3x3 neighborhood min Z-buffer check tolerates tiny discretization offset at triangle edges
    const int zx = std::clamp(static_cast<int>(out_px.x * v.z_scale_x), 0, v.zw - 1);
    const int zy = std::clamp(static_cast<int>(out_px.y * v.z_scale_y), 0, v.zh - 1);
    float z_near = v.zbuf[static_cast<std::size_t>(zy) * v.zw + zx];
    for (int dy = -1; dy <= 1; ++dy) {
        const int ny = std::clamp(zy + dy, 0, v.zh - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = std::clamp(zx + dx, 0, v.zw - 1);
            z_near = std::max(z_near, v.zbuf[static_cast<std::size_t>(ny) * v.zw + nx]);
        }
    }
    if (!std::isfinite(z_near)) return true;
    return out_d <= static_cast<double>(z_near) * 1.035 + 0.025;
}

TextureBakeResult bake_mesh_texture_core(const std::string& group_id,
                                         const MeshPreview& raw_input_mesh,
                                         std::vector<TexView>& views,
                                         const std::filesystem::path& out_atlas_png,
                                         const std::filesystem::path& project_root,
                                         const TextureBakeOptions& opts,
                                         const std::atomic<bool>* cancel_flag,
                                         const SfmProgressCallback& progress) {
    const auto t_start = std::chrono::steady_clock::now();
    TextureBakeResult res;
    res.group_id = group_id;

    if (raw_input_mesh.vertices.size() < 3 || raw_input_mesh.indices.size() < 3) {
        res.error = "La malla 3D está vacía; genera una malla antes de texturizar.";
        return res;
    }
    if (views.empty()) {
        res.error = "No hay fotos calibradas legibles para proyectar la textura.";
        return res;
    }

    // Re-weld coincident UV-seam vertices cleanly so re-texturing (e.g. 1024 -> 2048 -> 4096)
    // preserves full manifold adjacency and never accumulates duplicate vertices.
    MeshPreview welded_storage;
    const MeshPreview* mesh_ptr = &raw_input_mesh;
    if (!raw_input_mesh.uvs.empty()) {
        struct PosKey {
            std::int64_t x, y, z;
            bool operator==(const PosKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
        };
        struct PosKeyHash {
            std::size_t operator()(const PosKey& k) const noexcept {
                std::size_t h = static_cast<std::size_t>(k.x) * 73856093ull;
                h ^= static_cast<std::size_t>(k.y) * 19349663ull;
                h ^= static_cast<std::size_t>(k.z) * 83492791ull;
                return h;
            }
        };
        const std::size_t rnv = raw_input_mesh.vertices.size();
        const bool has_n = (raw_input_mesh.normals.size() == rnv);
        const bool has_c = (raw_input_mesh.colors.size() == rnv);
        std::unordered_map<PosKey, std::uint32_t, PosKeyHash> pmap;
        pmap.reserve(rnv);
        std::vector<std::uint32_t> remap(rnv, 0);
        welded_storage.vertices.reserve(rnv);
        if (has_n) welded_storage.normals.reserve(rnv);
        if (has_c) welded_storage.colors.reserve(rnv);
        for (std::size_t i = 0; i < rnv; ++i) {
            const glm::vec3& p = raw_input_mesh.vertices[i];
            const PosKey pk{
                static_cast<std::int64_t>(std::llround(static_cast<double>(p.x) * 100000.0)),
                static_cast<std::int64_t>(std::llround(static_cast<double>(p.y) * 100000.0)),
                static_cast<std::int64_t>(std::llround(static_cast<double>(p.z) * 100000.0))};
            auto [it, inserted] = pmap.emplace(pk, static_cast<std::uint32_t>(welded_storage.vertices.size()));
            if (inserted) {
                welded_storage.vertices.push_back(p);
                if (has_n) welded_storage.normals.push_back(raw_input_mesh.normals[i]);
                if (has_c) welded_storage.colors.push_back(raw_input_mesh.colors[i]);
            }
            remap[i] = it->second;
        }
        welded_storage.indices.reserve(raw_input_mesh.indices.size());
        for (std::uint32_t idx : raw_input_mesh.indices) {
            welded_storage.indices.push_back(idx < rnv ? remap[idx] : 0u);
        }
        mesh_ptr = &welded_storage;
    }
    const MeshPreview& input_mesh = *mesh_ptr;
    const std::size_t nv = input_mesh.vertices.size();
    const std::size_t nf = input_mesh.indices.size() / 3;
    res.total_triangles = nf;

    const int atlas_sz = std::clamp(opts.atlas_size, 512, 4096);
    const int gutter = std::clamp(opts.gutter_px, 1, 8);
    res.atlas_width = atlas_sz;
    res.atlas_height = atlas_sz;

    // 1. Parallel software Z-buffer rasterization per view
    report_prog(progress, 0.18f, "Textura UV (Visibilidad)", "Calculando Z-buffer en " + std::to_string(views.size()) + " vistas...");
    parallel_for_tex(views.size(), opts.max_threads, cancel_flag, [&](std::size_t vi) {
        rasterize_view_zbuffer(views[vi], input_mesh);
    });
    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "Texturizado UV cancelado.";
        return res;
    }

    // Precompute face normals & centroids
    std::vector<glm::dvec3> face_norm(nf, glm::dvec3(0.0, 1.0, 0.0));
    std::vector<glm::dvec3> face_center(nf, glm::dvec3(0.0));
    for (std::size_t f = 0; f < nf; ++f) {
        const auto i0 = input_mesh.indices[f * 3 + 0];
        const auto i1 = input_mesh.indices[f * 3 + 1];
        const auto i2 = input_mesh.indices[f * 3 + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const glm::dvec3 p0(input_mesh.vertices[i0]);
        const glm::dvec3 p1(input_mesh.vertices[i1]);
        const glm::dvec3 p2(input_mesh.vertices[i2]);
        face_center[f] = (p0 + p1 + p2) * (1.0 / 3.0);
        const glm::dvec3 cr = glm::cross(p1 - p0, p2 - p0);
        const double l = glm::length(cr);
        if (l > 1e-12) face_norm[f] = cr / l;
    }

    // Helper to score view vi on triangle f (returns <= 0 if invalid/occluded)
    auto score_tri_view = [&](std::size_t f, std::size_t vi, bool strict_verts) noexcept -> float {
        const TexView& v = views[vi];
        const glm::dvec3 to_cam = v.center - face_center[f];
        const double dist = glm::length(to_cam);
        if (dist < 1e-4) return -1.0f;
        const double cos_ang = glm::dot(face_norm[f], to_cam / dist);
        if (cos_ang <= 0.14) return -1.0f;

        glm::dvec2 pc;
        double dc = 0.0;
        if (!point_visible_in_view(v, face_center[f], pc, dc)) return -1.0f;

        const auto i0 = input_mesh.indices[f * 3 + 0];
        const auto i1 = input_mesh.indices[f * 3 + 1];
        const auto i2 = input_mesh.indices[f * 3 + 2];
        glm::dvec2 p0, p1, p2;
        double d0 = 0.0, d1 = 0.0, d2 = 0.0;
        const bool v0 = point_visible_in_view(v, glm::dvec3(input_mesh.vertices[i0]), p0, d0);
        const bool v1 = point_visible_in_view(v, glm::dvec3(input_mesh.vertices[i1]), p1, d1);
        const bool v2 = point_visible_in_view(v, glm::dvec3(input_mesh.vertices[i2]), p2, d2);
        const int vis_cnt = static_cast<int>(v0) + static_cast<int>(v1) + static_cast<int>(v2);
        if (strict_verts && vis_cnt < 2) return -1.0f;
        if (!strict_verts) {
            // Still ensure vertices project strictly inside monotonic forward FOV & image bounds
            const glm::dvec3 c0 = v.ext.world_to_cam(glm::dvec3(input_mesh.vertices[i0]));
            const glm::dvec3 c1 = v.ext.world_to_cam(glm::dvec3(input_mesh.vertices[i1]));
            const glm::dvec3 c2 = v.ext.world_to_cam(glm::dvec3(input_mesh.vertices[i2]));
            if (!v.K.is_in_fov_cam(c0, v.w, v.h, 1.25) ||
                !v.K.is_in_fov_cam(c1, v.w, v.h, 1.25) ||
                !v.K.is_in_fov_cam(c2, v.w, v.h, 1.25)) return -1.0f;
            p0 = v.K.project_cam(c0); p1 = v.K.project_cam(c1); p2 = v.K.project_cam(c2);
            if (p0.x < 0 || p0.x >= v.w || p0.y < 0 || p0.y >= v.h ||
                p1.x < 0 || p1.x >= v.w || p1.y < 0 || p1.y >= v.h ||
                p2.x < 0 || p2.x >= v.w || p2.y < 0 || p2.y >= v.h) return -1.0f;
        }

        const double area2 = std::abs((p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)) * 0.5;
        if (area2 < 0.02) return -1.0f;

        // Slight downweight on bright specular glare if pixel is marked Reflective
        float refl_mul = 1.0f;
        const int ix = std::clamp(static_cast<int>(pc.x), 0, v.w - 1);
        const int iy = std::clamp(static_cast<int>(pc.y), 0, v.h - 1);
        const std::size_t pidx = static_cast<std::size_t>(iy) * v.w + ix;
        if (v.reflective[pidx]) {
            const float lum = (0.299f * v.rgb[pidx * 3 + 0] + 0.587f * v.rgb[pidx * 3 + 1] + 0.114f * v.rgb[pidx * 3 + 2]) / 255.0f;
            if (lum > 0.85f) refl_mul = 0.35f;
        }

        return static_cast<float>(cos_ang * cos_ang * std::sqrt(area2)) * v.sharpness_weight * refl_mul;
    };

    // 2. Parallel best-view selection per triangle
    report_prog(progress, 0.34f, "Textura UV (Selección)", "Asignando la mejor foto frontal a " + std::to_string(nf) + " triángulos...");
    std::vector<int> tri_view(nf, -1);
    std::vector<float> tri_score(nf, 0.0f);

    parallel_for_tex(nf, opts.max_threads, cancel_flag, [&](std::size_t f) {
        int best_v = -1;
        float best_s = 0.0f;
        for (std::size_t vi = 0; vi < views.size(); ++vi) {
            const float sc = score_tri_view(f, vi, true);
            if (sc > best_s) {
                best_s = sc;
                best_v = static_cast<int>(vi);
            }
        }
        if (best_v < 0) {
            for (std::size_t vi = 0; vi < views.size(); ++vi) {
                const float sc = score_tri_view(f, vi, false);
                if (sc > best_s) {
                    best_s = sc;
                    best_v = static_cast<int>(vi);
                }
            }
        }
        tri_view[f] = best_v;
        tri_score[f] = best_s;
    });

    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "Texturizado UV cancelado.";
        return res;
    }

    // Build triangle adjacency map (undirected edge -> incident faces)
    auto pack_edge = [](std::uint32_t a, std::uint32_t b) noexcept -> std::uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
    };
    std::unordered_map<std::uint64_t, std::pair<int, int>> edge_tris;
    edge_tris.reserve(nf * 2);
    for (std::size_t f = 0; f < nf; ++f) {
        const std::uint32_t tri[3] = {input_mesh.indices[f * 3 + 0], input_mesh.indices[f * 3 + 1], input_mesh.indices[f * 3 + 2]};
        for (int e = 0; e < 3; ++e) {
            const std::uint64_t ek = pack_edge(tri[e], tri[(e + 1) % 3]);
            auto it = edge_tris.find(ek);
            if (it == edge_tris.end()) edge_tris.emplace(ek, std::make_pair(static_cast<int>(f), -1));
            else if (it->second.second < 0) it->second.second = static_cast<int>(f);
        }
    }
    std::vector<std::array<int, 3>> tri_adj(nf, {-1, -1, -1});
    for (std::size_t f = 0; f < nf; ++f) {
        const std::uint32_t tri[3] = {input_mesh.indices[f * 3 + 0], input_mesh.indices[f * 3 + 1], input_mesh.indices[f * 3 + 2]};
        for (int e = 0; e < 3; ++e) {
            auto it = edge_tris.find(pack_edge(tri[e], tri[(e + 1) % 3]));
            if (it != edge_tris.end()) {
                const int other = (it->second.first == static_cast<int>(f)) ? it->second.second : it->second.first;
                tri_adj[f][static_cast<std::size_t>(e)] = other;
            }
        }
    }
    edge_tris.clear();

    // 3. Potts-Model Gauss-Seidel MRF view-label smoothing (RealityCapture/OpenMVS style):
    // Stronger spatial smoothness consolidates 100-200 video frames into large, seamless single-photo charts!
    const std::vector<float> tri_max_score = tri_score;
    const int potts_iters = (opts.label_smooth_iters <= 0) ? 0 : std::clamp(opts.label_smooth_iters * 4, 6, 10);
    for (int it = 0; it < potts_iters; ++it) {
        const float smooth_w = 0.80f + 0.22f * static_cast<float>(it);
        const bool rev = (it & 1) != 0;
        for (std::size_t step = 0; step < nf; ++step) {
            const std::size_t f = rev ? (nf - 1 - step) : step;
            int nbs[3] = {-1, -1, -1};
            int ncnt = 0;
            for (int e = 0; e < 3; ++e) {
                const int nb = tri_adj[f][static_cast<std::size_t>(e)];
                if (nb >= 0 && tri_view[static_cast<std::size_t>(nb)] >= 0) {
                    nbs[ncnt++] = tri_view[static_cast<std::size_t>(nb)];
                }
            }
            if (ncnt == 0) continue;

            // Gather unique candidate views (current + edge neighbors, max 4)
            int cands[4];
            int n_cands = 0;
            if (tri_view[f] >= 0) cands[n_cands++] = tri_view[f];
            for (int j = 0; j < ncnt; ++j) {
                bool dup = false;
                for (int k = 0; k < n_cands; ++k) {
                    if (cands[k] == nbs[j]) { dup = true; break; }
                }
                if (!dup) cands[n_cands++] = nbs[j];
            }
            if (n_cands <= 1 && tri_view[f] >= 0) continue;

            const float ref_max = std::max(tri_max_score[f], 1e-6f);
            int best_v = tri_view[f];
            float best_E = -1.0f;
            float best_data = tri_score[f];

            for (int k = 0; k < n_cands; ++k) {
                const int cv = cands[k];
                int same_nb = 0;
                for (int j = 0; j < ncnt; ++j) {
                    if (nbs[j] == cv) ++same_nb;
                }
                const float data_sc = (cv == tri_view[f])
                    ? tri_score[f]
                    : score_tri_view(f, static_cast<std::size_t>(cv), false);
                if (data_sc <= 0.0f) continue;
                if (tri_view[f] >= 0 && cv != tri_view[f] && data_sc < ref_max * 0.22f) continue;

                const float E = data_sc + smooth_w * (static_cast<float>(same_nb) / 3.0f) * ref_max;
                if (E > best_E) {
                    best_E = E;
                    best_v = cv;
                    best_data = data_sc;
                }
            }
            if (best_v >= 0 && best_v != tri_view[f]) {
                tri_view[f] = best_v;
                tri_score[f] = best_data;
            }
        }
    }

    // Helper: relaxed projection check (FOV + bounds + front-facing + valid mask, immune to 2mm Z-buffer micro-bump self-occlusion)
    // Used ONLY to heal micro-holes & absorb tiny sliver charts into their exact neighboring real photo!
    auto tri_projects_in_neighbor_view = [&](std::size_t f, std::size_t vi) noexcept -> bool {
        const TexView& v = views[vi];
        const glm::dvec3 to_cam = v.center - face_center[f];
        const double dist = glm::length(to_cam);
        if (dist < 1e-4) return false;
        if (glm::dot(face_norm[f], to_cam / dist) <= 0.05) return false;

        const glm::dvec3 cc = v.ext.world_to_cam(face_center[f]);
        if (!v.K.is_in_fov_cam(cc, v.w, v.h, 1.25)) return false;
        const glm::dvec2 pc = v.K.project_cam(cc);
        if (pc.x < 1.0 || pc.x >= static_cast<double>(v.w) - 1.0 ||
            pc.y < 1.0 || pc.y >= static_cast<double>(v.h) - 1.0) return false;
        const int ix = std::clamp(static_cast<int>(pc.x), 0, v.w - 1);
        const int iy = std::clamp(static_cast<int>(pc.y), 0, v.h - 1);
        if (!v.valid_mask[static_cast<std::size_t>(iy) * v.w + ix]) return false;

        // Still verify centroid is not deeply behind another wall (generous 8% depth margin eliminates false 2mm self-occlusion)
        const int zx = std::clamp(static_cast<int>(pc.x * v.z_scale_x), 0, v.zw - 1);
        const int zy = std::clamp(static_cast<int>(pc.y * v.z_scale_y), 0, v.zh - 1);
        float z_near = v.zbuf[static_cast<std::size_t>(zy) * v.zw + zx];
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = std::clamp(zy + dy, 0, v.zh - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = std::clamp(zx + dx, 0, v.zw - 1);
                z_near = std::max(z_near, v.zbuf[static_cast<std::size_t>(ny) * v.zw + nx]);
            }
        }
        if (std::isfinite(z_near) && (-cc.z) > static_cast<double>(z_near) * 1.08 + 0.06) return false;

        for (int k = 0; k < 3; ++k) {
            const auto vid = input_mesh.indices[f * 3 + static_cast<std::size_t>(k)];
            const glm::dvec3 cv_cam = v.ext.world_to_cam(glm::dvec3(input_mesh.vertices[vid]));
            if (!v.K.is_in_fov_cam(cv_cam, v.w, v.h, 1.25)) return false;
            const glm::dvec2 pv = v.K.project_cam(cv_cam);
            if (pv.x < 0.0 || pv.x >= v.w || pv.y < 0.0 || pv.y >= v.h) return false;
        }
        return true;
    };

    // 3.3. Heal unseen micro-holes (tri_view < 0) seamlessly from adjacent photo-textured triangles (eliminates flat-color specks!)
    for (int hp = 0; hp < 4; ++hp) {
        std::size_t healed = 0;
        for (std::size_t f = 0; f < nf; ++f) {
            if (tri_view[f] >= 0) continue;
            int best_nb = -1;
            int best_cnt = 0;
            for (int e = 0; e < 3; ++e) {
                const int nb = tri_adj[f][static_cast<std::size_t>(e)];
                if (nb < 0) continue;
                const int nv_id = tri_view[static_cast<std::size_t>(nb)];
                if (nv_id < 0) continue;
                int c = 1;
                for (int e2 = e + 1; e2 < 3; ++e2) {
                    const int nb2 = tri_adj[f][static_cast<std::size_t>(e2)];
                    if (nb2 >= 0 && tri_view[static_cast<std::size_t>(nb2)] == nv_id) ++c;
                }
                if (c > best_cnt && tri_projects_in_neighbor_view(f, static_cast<std::size_t>(nv_id))) {
                    best_cnt = c;
                    best_nb = nv_id;
                }
            }
            if (best_nb >= 0) {
                tri_view[f] = best_nb;
                tri_score[f] = std::max(0.05f, score_tri_view(f, static_cast<std::size_t>(best_nb), false));
                ++healed;
            }
        }
        if (healed == 0) break;
    }

    // 3.5. Small-chart absorption: merge isolated small same-view islands (< 160 tris) into their
    // dominant visible neighbor view to eliminate narrow ribbons, patchwork seams & boost atlas sharpness!
    for (int ap = 0; ap < 6; ++ap) {
        std::vector<std::uint8_t> vis_a(nf, 0);
        std::vector<std::size_t> comp;
        std::queue<std::size_t> q;
        std::size_t absorbed_islands = 0;
        for (std::size_t f = 0; f < nf; ++f) {
            if (vis_a[f]) continue;
            const int vi = tri_view[f];
            if (vi < 0) { vis_a[f] = 1; continue; }
            comp.clear();
            vis_a[f] = 1;
            q.push(f);
            while (!q.empty()) {
                const std::size_t cur = q.front();
                q.pop();
                comp.push_back(cur);
                for (int e = 0; e < 3; ++e) {
                    const int nb = tri_adj[cur][static_cast<std::size_t>(e)];
                    if (nb >= 0 && !vis_a[static_cast<std::size_t>(nb)] && tri_view[static_cast<std::size_t>(nb)] == vi) {
                        vis_a[static_cast<std::size_t>(nb)] = 1;
                        q.push(static_cast<std::size_t>(nb));
                    }
                }
            }
            if (comp.size() >= 160) continue;
            std::unordered_map<int, int> nb_votes;
            for (std::size_t cf : comp) {
                for (int e = 0; e < 3; ++e) {
                    const int nb = tri_adj[cf][static_cast<std::size_t>(e)];
                    if (nb >= 0) {
                        const int nv_id = tri_view[static_cast<std::size_t>(nb)];
                        if (nv_id >= 0 && nv_id != vi) nb_votes[nv_id]++;
                    }
                }
            }
            if (nb_votes.empty()) continue;
            int best1 = -1, cnt1 = 0;
            for (const auto& [vid, cnt] : nb_votes) {
                if (cnt > cnt1) { best1 = vid; cnt1 = cnt; }
            }
            if (best1 < 0) continue;
            const bool tiny_island = (comp.size() <= 24u);
            std::vector<std::pair<std::size_t, float>> absorbable;
            absorbable.reserve(comp.size());
            for (std::size_t cf : comp) {
                const float min_req = tri_max_score[cf] * 0.10f;
                const float sc1 = score_tri_view(cf, static_cast<std::size_t>(best1), false);
                if (sc1 > 0.0f && sc1 >= min_req) {
                    absorbable.emplace_back(cf, sc1);
                } else if (tiny_island && tri_projects_in_neighbor_view(cf, static_cast<std::size_t>(best1))) {
                    absorbable.emplace_back(cf, std::max(0.05f, sc1));
                }
            }
            if (absorbable.size() * 2 >= comp.size()) {
                for (const auto& [cf, sc1] : absorbable) {
                    tri_view[cf] = best1;
                    tri_score[cf] = sc1;
                }
                ++absorbed_islands;
            }
        }
        if (absorbed_islands == 0) break;
    }

    // 3.7. Cross-seam per-view exposure & white-balance equalization:
    // Matches RGB brightness smoothly across chart boundaries where photos of differing exposure meet!
    std::vector<glm::vec3> view_gain(views.size(), glm::vec3(1.0f));
    if (opts.equalize_exposure && views.size() >= 2) {
        struct SeamAccum {
            glm::dvec3 log_sum{0.0};
            double weight = 0.0;
        };
        std::unordered_map<std::uint64_t, SeamAccum> pair_seams;
        pair_seams.reserve(views.size() * 8);
        for (std::size_t f = 0; f < nf; ++f) {
            const int va = tri_view[f];
            if (va < 0) continue;
            const std::uint32_t tri[3] = {
                input_mesh.indices[f * 3 + 0],
                input_mesh.indices[f * 3 + 1],
                input_mesh.indices[f * 3 + 2]};
            for (int e = 0; e < 3; ++e) {
                const int nb = tri_adj[f][static_cast<std::size_t>(e)];
                if (nb <= static_cast<int>(f)) continue;
                const int vb = tri_view[static_cast<std::size_t>(nb)];
                if (vb < 0 || vb == va) continue;

                const glm::dvec3 pm = 0.5 * (glm::dvec3(input_mesh.vertices[tri[e]]) +
                                             glm::dvec3(input_mesh.vertices[tri[(e + 1) % 3]]));
                const TexView& A = views[static_cast<std::size_t>(va)];
                const TexView& B = views[static_cast<std::size_t>(vb)];
                const glm::dvec3 Xca = A.ext.world_to_cam(pm);
                const glm::dvec3 Xcb = B.ext.world_to_cam(pm);
                if (!A.K.is_in_fov_cam(Xca, A.w, A.h, 1.2) || !B.K.is_in_fov_cam(Xcb, B.w, B.h, 1.2)) continue;
                const glm::dvec2 pa = A.K.project_cam(Xca);
                const glm::dvec2 pb = B.K.project_cam(Xcb);
                if (pa.x < 1.0 || pa.x >= A.w - 1.0 || pa.y < 1.0 || pa.y >= A.h - 1.0 ||
                    pb.x < 1.0 || pb.x >= B.w - 1.0 || pb.y < 1.0 || pb.y >= B.h - 1.0) continue;

                const glm::vec3 ca = sample_view_rgb_bilinear(A, static_cast<float>(pa.x), static_cast<float>(pa.y));
                const glm::vec3 cb = sample_view_rgb_bilinear(B, static_cast<float>(pb.x), static_cast<float>(pb.y));
                if (std::min({ca.r, ca.g, ca.b, cb.r, cb.g, cb.b}) < 0.05f ||
                    std::max({ca.r, ca.g, ca.b, cb.r, cb.g, cb.b}) > 0.96f) continue;

                const glm::dvec3 lr(
                    std::log(static_cast<double>(cb.r) / static_cast<double>(ca.r)),
                    std::log(static_cast<double>(cb.g) / static_cast<double>(ca.g)),
                    std::log(static_cast<double>(cb.b) / static_cast<double>(ca.b)));
                // Reject huge seam jumps (occlusion/shadow edges rather than global exposure difference)
                if (std::max({std::abs(lr.x), std::abs(lr.y), std::abs(lr.z)}) > 0.50) continue;

                int lo_v = va, hi_v = vb;
                glm::dvec3 signed_lr = lr; // log(B) - log(A) => target g[lo] - g[hi] = signed_lr
                if (lo_v > hi_v) { std::swap(lo_v, hi_v); signed_lr = -lr; }
                const std::uint64_t pk = (static_cast<std::uint64_t>(lo_v) << 32) | static_cast<std::uint64_t>(hi_v);
                auto& acc = pair_seams[pk];
                acc.log_sum += signed_lr;
                acc.weight += 1.0;
            }
        }
        if (!pair_seams.empty()) {
            const std::size_t nv_cams = views.size();
            struct NeighborTerm { int other; double w; glm::dvec3 target_diff; };
            std::vector<std::vector<NeighborTerm>> adj_seams(nv_cams);
            for (const auto& [pk, acc] : pair_seams) {
                if (acc.weight < 3.0) continue;
                const int lo_v = static_cast<int>(pk >> 32);
                const int hi_v = static_cast<int>(pk & 0xFFFFFFFFu);
                const glm::dvec3 mean_d = acc.log_sum / acc.weight;
                const double w = std::min(acc.weight, 120.0);
                // Want g[lo_v] - g[hi_v] ≈ mean_d  =>  g[lo_v] = g[hi_v] + mean_d, g[hi_v] = g[lo_v] - mean_d
                adj_seams[static_cast<std::size_t>(lo_v)].push_back({hi_v, w, mean_d});
                adj_seams[static_cast<std::size_t>(hi_v)].push_back({lo_v, w, -mean_d});
            }
            std::vector<glm::dvec3> log_g(nv_cams, glm::dvec3(0.0));
            constexpr double kPrior = 6.0;
            for (int iter = 0; iter < 20; ++iter) {
                for (std::size_t vi = 0; vi < nv_cams; ++vi) {
                    if (adj_seams[vi].empty()) continue;
                    glm::dvec3 num(0.0);
                    double den = kPrior;
                    for (const auto& nb : adj_seams[vi]) {
                        num += nb.w * (log_g[static_cast<std::size_t>(nb.other)] + nb.target_diff);
                        den += nb.w;
                    }
                    log_g[vi] = num / den;
                }
                // Zero-mean anchor keeps overall scene exposure neutral
                glm::dvec3 mean_g(0.0);
                int active_n = 0;
                for (std::size_t vi = 0; vi < nv_cams; ++vi) {
                    if (!adj_seams[vi].empty()) { mean_g += log_g[vi]; ++active_n; }
                }
                if (active_n > 0) {
                    mean_g /= static_cast<double>(active_n);
                    for (std::size_t vi = 0; vi < nv_cams; ++vi) {
                        if (!adj_seams[vi].empty()) log_g[vi] -= mean_g;
                    }
                }
            }
            for (std::size_t vi = 0; vi < nv_cams; ++vi) {
                view_gain[vi] = glm::vec3(
                    static_cast<float>(std::clamp(std::exp(log_g[vi].x), 0.78, 1.28)),
                    static_cast<float>(std::clamp(std::exp(log_g[vi].y), 0.78, 1.28)),
                    static_cast<float>(std::clamp(std::exp(log_g[vi].z), 0.78, 1.28)));
            }
        }
    }

    // 4. Connected same-view chart extraction (BFS) + tight 2D photo bounding boxes
    report_prog(progress, 0.50f, "Textura UV (Empaquetado)", "Agrupando charts y empaquetando atlas UV...");
    struct Chart {
        int view_idx = -1; // -1 = reserved 512-color fallback palette chart for unseen triangles
        std::vector<std::size_t> faces;
        float u_min = 0.0f, v_min = 0.0f, u_max = 0.0f, v_max = 0.0f;
        float raw_w = 0.0f, raw_h = 0.0f;
        int pack_x = 0, pack_y = 0, pack_w = 0, pack_h = 0;
    };

    std::vector<Chart> charts;
    std::vector<std::size_t> unseen_faces;
    std::vector<std::uint8_t> visited(nf, 0);
    std::queue<std::size_t> bfs;

    for (std::size_t f = 0; f < nf; ++f) {
        if (visited[f]) continue;
        const int vi = tri_view[f];
        if (vi < 0) {
            visited[f] = 1;
            unseen_faces.push_back(f);
            continue;
        }
        Chart ch;
        ch.view_idx = vi;
        ch.u_min = 1e30f; ch.v_min = 1e30f;
        ch.u_max = -1e30f; ch.v_max = -1e30f;

        visited[f] = 1;
        bfs.push(f);
        const TexView& v = views[static_cast<std::size_t>(vi)];

        while (!bfs.empty()) {
            const std::size_t cur = bfs.front();
            bfs.pop();
            ch.faces.push_back(cur);
            for (int k = 0; k < 3; ++k) {
                const auto idx = input_mesh.indices[cur * 3 + static_cast<std::size_t>(k)];
                const glm::dvec3 Xc = v.ext.world_to_cam(glm::dvec3(input_mesh.vertices[idx]));
                if (Xc.z < -1e-4) {
                    const glm::dvec2 p = v.K.project_cam(Xc);
                    const float pu = std::clamp(static_cast<float>(p.x), 0.0f, static_cast<float>(v.w - 1));
                    const float pv = std::clamp(static_cast<float>(p.y), 0.0f, static_cast<float>(v.h - 1));
                    ch.u_min = std::min(ch.u_min, pu);
                    ch.v_min = std::min(ch.v_min, pv);
                    ch.u_max = std::max(ch.u_max, pu);
                    ch.v_max = std::max(ch.v_max, pv);
                }
            }
            for (int e = 0; e < 3; ++e) {
                const int nb = tri_adj[cur][static_cast<std::size_t>(e)];
                if (nb >= 0 && !visited[static_cast<std::size_t>(nb)] && tri_view[static_cast<std::size_t>(nb)] == vi) {
                    visited[static_cast<std::size_t>(nb)] = 1;
                    bfs.push(static_cast<std::size_t>(nb));
                }
            }
        }
        ch.raw_w = std::max(2.0f, ch.u_max - ch.u_min);
        ch.raw_h = std::max(2.0f, ch.v_max - ch.v_min);
        charts.push_back(std::move(ch));
    }

    // Atlas Budget Protection: only route detached 1-2 triangle micro-shards when chart count is extreme (>3500),
    // never downgrading real visible surface patches into flat solid swatches!
    if (charts.size() > 3500) {
        std::vector<Chart> kept_charts;
        kept_charts.reserve(charts.size());
        for (auto& ch : charts) {
            const bool tiny_sliver = (ch.faces.size() <= 2u);
            if (tiny_sliver) {
                unseen_faces.insert(unseen_faces.end(), ch.faces.begin(), ch.faces.end());
            } else {
                kept_charts.push_back(std::move(ch));
            }
        }
        if (!kept_charts.empty()) {
            charts = std::move(kept_charts);
        }
    }

    res.textured_triangles = nf - unseen_faces.size();

    // Smooth 128x128 fallback RGB swatch palette (16x16x16 = 4096 solid 2x2 cells, zero bilinear bleed)
    // for completely occluded back-faces — 8x finer color steps than 3-bit 8x8x8!
    const bool need_palette = !unseen_faces.empty();
    constexpr int kPalW = 128;
    constexpr int kPalH = 128;
    if (need_palette) {
        Chart pal;
        pal.view_idx = -1;
        pal.faces = std::move(unseen_faces);
        pal.raw_w = static_cast<float>(kPalW);
        pal.raw_h = static_cast<float>(kPalH);
        charts.push_back(std::move(pal));
    }

    // Sort charts by raw height descending for tight shelf packing
    std::sort(charts.begin(), charts.end(), [](const Chart& a, const Chart& b) {
        return (a.raw_h != b.raw_h) ? (a.raw_h > b.raw_h) : (a.raw_w > b.raw_w);
    });

    // Binary search for the MAXIMUM uniform scale factor that packs 100% of charts into atlas_sz x atlas_sz!
    auto try_pack = [&](float scale, bool commit) -> bool {
        int cur_x = 0;
        int cur_y = 0;
        int shelf_h = 0;
        for (auto& ch : charts) {
            const int pw = (ch.view_idx < 0)
                ? (kPalW + 2 * gutter)
                : std::max(2 + 2 * gutter, static_cast<int>(std::ceil(ch.raw_w * scale)) + 2 * gutter);
            const int ph = (ch.view_idx < 0)
                ? (kPalH + 2 * gutter)
                : std::max(2 + 2 * gutter, static_cast<int>(std::ceil(ch.raw_h * scale)) + 2 * gutter);
            if (pw > atlas_sz || ph > atlas_sz) return false;
            if (cur_x + pw > atlas_sz) {
                cur_x = 0;
                cur_y += shelf_h;
                shelf_h = 0;
            }
            if (cur_y + ph > atlas_sz) return false;
            if (commit) {
                ch.pack_x = cur_x;
                ch.pack_y = cur_y;
                ch.pack_w = pw;
                ch.pack_h = ph;
            }
            cur_x += pw;
            shelf_h = std::max(shelf_h, ph);
        }
        return true;
    };

    float lo = 0.005f, hi = 1.5f;
    while (!try_pack(lo, false) && lo > 1e-4f) lo *= 0.5f;
    for (int iter = 0; iter < 14; ++iter) {
        const float mid = 0.5f * (lo + hi);
        if (try_pack(mid, false)) lo = mid;
        else hi = mid;
    }
    const float pack_scale = lo;
    if (!try_pack(pack_scale, true)) {
        // Fallback: force tiny scale
        (void)try_pack(0.001f, true);
    }
    res.charts_packed = charts.size();

    // 5. Seam-split MeshPreview generation + Parallel Barycentric Photographic Rasterization
    report_prog(progress, 0.65f, "Textura UV (Horneando Atlas)",
                "Proyectando fotos sobre " + std::to_string(charts.size()) + " charts (" +
                std::to_string(atlas_sz) + "x" + std::to_string(atlas_sz) + ")...");

    std::vector<std::uint8_t> atlas_rgb(static_cast<std::size_t>(atlas_sz) * atlas_sz * 3, 28);
    std::vector<std::uint8_t> atlas_mask(static_cast<std::size_t>(atlas_sz) * atlas_sz, 0);

    MeshPreview out_mesh;
    out_mesh.vertices.reserve(nv + nv / 3);
    if (input_mesh.normals.size() == nv) out_mesh.normals.reserve(nv + nv / 3);
    if (input_mesh.colors.size() == nv) out_mesh.colors.reserve(nv + nv / 3);
    out_mesh.uvs.reserve(nv + nv / 3);
    out_mesh.indices.reserve(nf * 3);

    const bool has_in_norm = (input_mesh.normals.size() == nv);
    const bool has_in_col = (input_mesh.colors.size() == nv);
    const float inv_atlas = 1.0f / static_cast<float>(atlas_sz);

    // Pre-build seam-split vertices & per-chart atlas triangle list for lock-free parallel rasterization
    struct AtlasTri {
        glm::vec2 a0, a1, a2;
        glm::dvec3 p0, p1, p2;
        glm::vec3 d0{0.0f}, d1{0.0f}, d2{0.0f}; // Per-vertex harmonic seam color levelling offsets (Observe 1.4)
        std::uint32_t lv0 = 0, lv1 = 0, lv2 = 0; // Local chart vertex indices for seam diffusion
    };
    std::vector<std::vector<AtlasTri>> chart_tris(charts.size());

    // Step 4.9: Gather per-vertex multi-chart RGB consensus for seamless harmonic seam color levelling (Observe 1.4)
    std::vector<glm::vec3> vert_seam_sum;
    std::vector<std::uint16_t> vert_seam_cnt;
    std::vector<std::vector<std::uint32_t>> chart_old_verts(charts.size());
    std::vector<std::vector<glm::vec3>> chart_vert_rgb(charts.size());
    if (opts.equalize_exposure && charts.size() >= 2) {
        vert_seam_sum.assign(nv, glm::vec3(0.0f));
        vert_seam_cnt.assign(nv, 0u);
    }

    for (std::size_t ci = 0; ci < charts.size(); ++ci) {
        const Chart& ch = charts[ci];
        if (ch.view_idx < 0) {
            // Paint the 16x16x16 (4096-color) smooth RGB swatch palette (64x64 cells of 2x2 px) into its 128x128 box
            const int ox = ch.pack_x + gutter;
            const int oy = ch.pack_y + gutter;
            for (int rb = 0; rb < 16; ++rb) {
                for (int gb = 0; gb < 16; ++gb) {
                    for (int bb = 0; bb < 16; ++bb) {
                        const int cell = (rb << 8) | (gb << 4) | bb;
                        const int cx_cell = (cell % 64) * 2;
                        const int cy_cell = (cell / 64) * 2;
                        const auto r8 = static_cast<std::uint8_t>((rb * 255 + 7) / 15);
                        const auto g8 = static_cast<std::uint8_t>((gb * 255 + 7) / 15);
                        const auto b8 = static_cast<std::uint8_t>((bb * 255 + 7) / 15);
                        for (int dy = 0; dy < 2; ++dy) {
                            for (int dx = 0; dx < 2; ++dx) {
                                const int px = std::clamp(ox + cx_cell + dx, 0, atlas_sz - 1);
                                const int py = std::clamp(oy + cy_cell + dy, 0, atlas_sz - 1);
                                const std::size_t o = static_cast<std::size_t>(py) * atlas_sz + px;
                                atlas_rgb[o * 3 + 0] = r8;
                                atlas_rgb[o * 3 + 1] = g8;
                                atlas_rgb[o * 3 + 2] = b8;
                                atlas_mask[o] = 1;
                            }
                        }
                    }
                }
            }
            for (std::size_t f : ch.faces) {
                const auto i0 = input_mesh.indices[f * 3 + 0];
                const auto i1 = input_mesh.indices[f * 3 + 1];
                const auto i2 = input_mesh.indices[f * 3 + 2];
                glm::vec3 avg_c(0.55f);
                if (has_in_col) avg_c = (input_mesh.colors[i0] + input_mesh.colors[i1] + input_mesh.colors[i2]) * (1.0f / 3.0f);
                const int rb = std::clamp(static_cast<int>(std::round(avg_c.r * 15.0f)), 0, 15);
                const int gb = std::clamp(static_cast<int>(std::round(avg_c.g * 15.0f)), 0, 15);
                const int bb = std::clamp(static_cast<int>(std::round(avg_c.b * 15.0f)), 0, 15);
                const int cell = (rb << 8) | (gb << 4) | bb;
                // Sample exact center (+1.0, +1.0) of the 2x2 cell so bilinear filtering has 0% neighbor bleed!
                const glm::vec2 uv(
                    (static_cast<float>(ox + (cell % 64) * 2) + 1.0f) * inv_atlas,
                    (static_cast<float>(oy + (cell / 64) * 2) + 1.0f) * inv_atlas);
                const std::uint32_t old_ids[3] = {i0, i1, i2};
                for (int k = 0; k < 3; ++k) {
                    const auto new_v = static_cast<std::uint32_t>(out_mesh.vertices.size());
                    out_mesh.vertices.push_back(input_mesh.vertices[old_ids[k]]);
                    if (has_in_norm) out_mesh.normals.push_back(input_mesh.normals[old_ids[k]]);
                    if (has_in_col) out_mesh.colors.push_back(input_mesh.colors[old_ids[k]]);
                    out_mesh.uvs.push_back(uv);
                    out_mesh.indices.push_back(new_v);
                }
            }
            continue;
        }

        const TexView& v = views[static_cast<std::size_t>(ch.view_idx)];
        const glm::vec3 v_gain = view_gain[static_cast<std::size_t>(ch.view_idx)];
        const float ox = static_cast<float>(ch.pack_x + gutter);
        const float oy = static_cast<float>(ch.pack_y + gutter);
        const float max_ax = static_cast<float>(ch.pack_x + ch.pack_w - gutter);
        const float max_ay = static_cast<float>(ch.pack_y + ch.pack_h - gutter);

        std::unordered_map<std::uint32_t, std::uint32_t> local_vmap;
        std::unordered_map<std::uint32_t, std::uint32_t> local_cidx;
        local_vmap.reserve(ch.faces.size() * 2);
        local_cidx.reserve(ch.faces.size() * 2);
        chart_tris[ci].reserve(ch.faces.size());

        auto map_chart_vert = [&](std::uint32_t old_v, glm::vec2& out_apx, std::uint32_t& out_lv) -> std::uint32_t {
            const glm::dvec3 Xc = v.ext.world_to_cam(glm::dvec3(input_mesh.vertices[old_v]));
            const glm::dvec2 p = (Xc.z < -1e-4) ? v.K.project_cam(Xc) : glm::dvec2(ch.u_min, ch.v_min);
            const float pu = std::clamp(static_cast<float>(p.x), ch.u_min, ch.u_max);
            const float pv = std::clamp(static_cast<float>(p.y), ch.v_min, ch.v_max);
            out_apx.x = std::clamp(ox + (pu - ch.u_min) * pack_scale, ox, max_ax);
            out_apx.y = std::clamp(oy + (pv - ch.v_min) * pack_scale, oy, max_ay);

            auto it = local_vmap.find(old_v);
            if (it != local_vmap.end()) {
                out_lv = local_cidx[old_v];
                return it->second;
            }
            const auto new_v = static_cast<std::uint32_t>(out_mesh.vertices.size());
            out_mesh.vertices.push_back(input_mesh.vertices[old_v]);
            if (has_in_norm) out_mesh.normals.push_back(input_mesh.normals[old_v]);
            if (has_in_col) out_mesh.colors.push_back(input_mesh.colors[old_v]);
            out_mesh.uvs.emplace_back(out_apx.x * inv_atlas, out_apx.y * inv_atlas);
            local_vmap.emplace(old_v, new_v);

            out_lv = static_cast<std::uint32_t>(chart_old_verts[ci].size());
            local_cidx.emplace(old_v, out_lv);
            if (!vert_seam_cnt.empty()) {
                chart_old_verts[ci].push_back(old_v);
                const glm::vec3 c_samp = glm::clamp(
                    sample_view_rgb_bilinear(v, static_cast<float>(p.x), static_cast<float>(p.y)) * v_gain,
                    glm::vec3(0.0f), glm::vec3(1.0f));
                chart_vert_rgb[ci].push_back(c_samp);
                vert_seam_sum[old_v] += c_samp;
                if (vert_seam_cnt[old_v] < 65535u) ++vert_seam_cnt[old_v];
            }
            return new_v;
        };

        for (std::size_t f : ch.faces) {
            const auto i0 = input_mesh.indices[f * 3 + 0];
            const auto i1 = input_mesh.indices[f * 3 + 1];
            const auto i2 = input_mesh.indices[f * 3 + 2];
            glm::vec2 a0, a1, a2;
            std::uint32_t lv0 = 0, lv1 = 0, lv2 = 0;
            const std::uint32_t n0 = map_chart_vert(i0, a0, lv0);
            const std::uint32_t n1 = map_chart_vert(i1, a1, lv1);
            const std::uint32_t n2 = map_chart_vert(i2, a2, lv2);
            out_mesh.indices.push_back(n0);
            out_mesh.indices.push_back(n1);
            out_mesh.indices.push_back(n2);
            AtlasTri at;
            at.a0 = a0; at.a1 = a1; at.a2 = a2;
            at.p0 = glm::dvec3(input_mesh.vertices[i0]);
            at.p1 = glm::dvec3(input_mesh.vertices[i1]);
            at.p2 = glm::dvec3(input_mesh.vertices[i2]);
            at.lv0 = lv0; at.lv1 = lv1; at.lv2 = lv2;
            chart_tris[ci].push_back(at);
        }
    }

    // Solve per-chart harmonic seam color levelling (eliminates brightness steps across chart borders while preserving 100% sharp photo detail!)
    if (!vert_seam_cnt.empty()) {
        parallel_for_tex(charts.size(), opts.max_threads, cancel_flag, [&](std::size_t ci) {
            if (charts[ci].view_idx < 0 || chart_old_verts[ci].empty()) return;
            const std::size_t nlv = chart_old_verts[ci].size();
            std::vector<glm::vec3> delta(nlv, glm::vec3(0.0f));
            std::vector<std::uint8_t> pinned(nlv, 0u);
            bool any_seam = false;

            for (std::size_t lv = 0; lv < nlv; ++lv) {
                const std::uint32_t old_v = chart_old_verts[ci][lv];
                if (vert_seam_cnt[old_v] < 2u) continue;
                const glm::vec3 c_mean = vert_seam_sum[old_v] / static_cast<float>(vert_seam_cnt[old_v]);
                const glm::vec3 diff = c_mean - chart_vert_rgb[ci][lv];
                const float max_d = std::max({std::abs(diff.r), std::abs(diff.g), std::abs(diff.b)});
                // Gate extreme shadow/occlusion mismatches (>0.38) softly so shadows never bleed across silhouettes
                if (max_d <= 0.38f) {
                    delta[lv] = glm::clamp(diff, glm::vec3(-0.20f), glm::vec3(0.20f));
                    pinned[lv] = 1u;
                    any_seam = true;
                }
            }

            if (any_seam) {
                std::vector<std::vector<std::uint32_t>> lv_adj(nlv);
                for (const auto& at : chart_tris[ci]) {
                    if (at.lv0 < nlv && at.lv1 < nlv && at.lv2 < nlv) {
                        lv_adj[at.lv0].push_back(at.lv1); lv_adj[at.lv0].push_back(at.lv2);
                        lv_adj[at.lv1].push_back(at.lv0); lv_adj[at.lv1].push_back(at.lv2);
                        lv_adj[at.lv2].push_back(at.lv0); lv_adj[at.lv2].push_back(at.lv1);
                    }
                }
                std::vector<glm::vec3> next_d = delta;
                for (int pass = 0; pass < 8; ++pass) {
                    for (std::size_t lv = 0; lv < nlv; ++lv) {
                        if (pinned[lv] || lv_adj[lv].empty()) continue;
                        glm::vec3 sum(0.0f);
                        for (std::uint32_t nb : lv_adj[lv]) sum += delta[nb];
                        next_d[lv] = (sum / static_cast<float>(lv_adj[lv].size())) * 0.84f;
                    }
                    delta.swap(next_d);
                }
            }

            for (auto& at : chart_tris[ci]) {
                at.d0 = (at.lv0 < nlv) ? delta[at.lv0] : glm::vec3(0.0f);
                at.d1 = (at.lv1 < nlv) ? delta[at.lv1] : glm::vec3(0.0f);
                at.d2 = (at.lv2 < nlv) ? delta[at.lv2] : glm::vec3(0.0f);
            }
            chart_old_verts[ci].clear();
            chart_vert_rgb[ci].clear();
        });
    }

    // Parallel lock-free rasterization per chart (each chart owns a strictly disjoint atlas rectangle!)
    parallel_for_tex(charts.size(), opts.max_threads, cancel_flag, [&](std::size_t ci) {
        const Chart& ch = charts[ci];
        if (ch.view_idx < 0 || chart_tris[ci].empty()) return;
        const TexView& v = views[static_cast<std::size_t>(ch.view_idx)];
        const int bx0 = ch.pack_x;
        const int by0 = ch.pack_y;
        const int bx1 = ch.pack_x + ch.pack_w - 1;
        const int by1 = ch.pack_y + ch.pack_h - 1;

        for (const auto& t : chart_tris[ci]) {
            const float min_x = std::min({t.a0.x, t.a1.x, t.a2.x});
            const float max_x = std::max({t.a0.x, t.a1.x, t.a2.x});
            const float min_y = std::min({t.a0.y, t.a1.y, t.a2.y});
            const float max_y = std::max({t.a0.y, t.a1.y, t.a2.y});
            const int x0 = std::max(bx0, static_cast<int>(std::floor(min_x)) - 1);
            const int x1 = std::min(bx1, static_cast<int>(std::ceil(max_x)) + 1);
            const int y0 = std::max(by0, static_cast<int>(std::floor(min_y)) - 1);
            const int y1 = std::min(by1, static_cast<int>(std::ceil(max_y)) + 1);

            const float area = edge_fn(t.a0.x, t.a0.y, t.a1.x, t.a1.y, t.a2.x, t.a2.y);
            const bool degen = (std::abs(area) < 1e-5f);
            const float inv_area = degen ? 0.0f : (1.0f / area);

            for (int py = y0; py <= y1; ++py) {
                const float fy = static_cast<float>(py) + 0.5f;
                const std::size_t row = static_cast<std::size_t>(py) * atlas_sz;
                for (int px = x0; px <= x1; ++px) {
                    const float fx = static_cast<float>(px) + 0.5f;
                    float w0 = 1.0f / 3.0f, w1 = 1.0f / 3.0f, w2 = 1.0f / 3.0f;
                    if (!degen) {
                        w0 = edge_fn(t.a1.x, t.a1.y, t.a2.x, t.a2.y, fx, fy) * inv_area;
                        w1 = edge_fn(t.a2.x, t.a2.y, t.a0.x, t.a0.y, fx, fy) * inv_area;
                        w2 = 1.0f - w0 - w1;
                        if (w0 < -0.04f || w1 < -0.04f || w2 < -0.04f) continue;
                        w0 = std::max(0.0f, w0);
                        w1 = std::max(0.0f, w1);
                        w2 = std::max(0.0f, w2);
                        const float ws = w0 + w1 + w2;
                        if (ws > 1e-6f) { w0 /= ws; w1 /= ws; w2 /= ws; }
                    } else if (fx < min_x - 0.5f || fx > max_x + 0.5f || fy < min_y - 0.5f || fy > max_y + 0.5f) {
                        continue;
                    }

                    const glm::dvec3 P = static_cast<double>(w0) * t.p0 +
                                         static_cast<double>(w1) * t.p1 +
                                         static_cast<double>(w2) * t.p2;
                    const glm::dvec3 Xc = v.ext.world_to_cam(P);
                    if (Xc.z >= -1e-4) continue;
                    const glm::dvec2 sp = v.K.project_cam(Xc);
                    const glm::vec3 seam_delta = w0 * t.d0 + w1 * t.d1 + w2 * t.d2;
                    const glm::vec3 rgb = glm::clamp(
                        sample_view_rgb_bilinear(v, static_cast<float>(sp.x), static_cast<float>(sp.y)) *
                            view_gain[static_cast<std::size_t>(ch.view_idx)] + seam_delta,
                        glm::vec3(0.0f), glm::vec3(1.0f));
                    const std::size_t o = row + static_cast<std::size_t>(px);
                    atlas_rgb[o * 3 + 0] = static_cast<std::uint8_t>(std::clamp(std::lround(rgb.r * 255.0f), 0L, 255L));
                    atlas_rgb[o * 3 + 1] = static_cast<std::uint8_t>(std::clamp(std::lround(rgb.g * 255.0f), 0L, 255L));
                    atlas_rgb[o * 3 + 2] = static_cast<std::uint8_t>(std::clamp(std::lround(rgb.b * 255.0f), 0L, 255L));
                    atlas_mask[o] = 1;
                }
            }
        }
    });

    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "Texturizado UV cancelado.";
        return res;
    }

    // 6. Gutter edge dilation (eliminates seam bleed under OpenGL bilinear / mipmap filtering!)
    report_prog(progress, 0.88f, "Textura UV (Bordes)", "Rellenando márgenes de atlas y guardando PNG...");
    const int dilate_passes = gutter + 2;
    std::vector<std::uint8_t> next_rgb = atlas_rgb;
    std::vector<std::uint8_t> next_mask = atlas_mask;
    for (int pass = 0; pass < dilate_passes; ++pass) {
        for (int y = 0; y < atlas_sz; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * atlas_sz;
            for (int x = 0; x < atlas_sz; ++x) {
                const std::size_t o = row + static_cast<std::size_t>(x);
                if (atlas_mask[o]) continue;
                int rsum = 0, gsum = 0, bsum = 0, cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= atlas_sz) continue;
                    const std::size_t nrow = static_cast<std::size_t>(ny) * atlas_sz;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nx = x + dx;
                        if (nx < 0 || nx >= atlas_sz) continue;
                        const std::size_t no = nrow + static_cast<std::size_t>(nx);
                        if (atlas_mask[no]) {
                            rsum += atlas_rgb[no * 3 + 0];
                            gsum += atlas_rgb[no * 3 + 1];
                            bsum += atlas_rgb[no * 3 + 2];
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) {
                    next_rgb[o * 3 + 0] = static_cast<std::uint8_t>(rsum / cnt);
                    next_rgb[o * 3 + 1] = static_cast<std::uint8_t>(gsum / cnt);
                    next_rgb[o * 3 + 2] = static_cast<std::uint8_t>(bsum / cnt);
                    next_mask[o] = 1;
                }
            }
        }
        atlas_rgb.swap(next_rgb);
        atlas_mask.swap(next_mask);
        next_rgb = atlas_rgb;
        next_mask = atlas_mask;
    }

    // 6.5. Optional Tangent-Space Detail Normal Map baking (*_normal.png, OpenGL/glTF +Y up convention, Observe 1.1)
    std::filesystem::path out_normal_png;
    std::string stored_normal_path;
    if (opts.bake_normal_map && !is_cancelled(cancel_flag)) {
        // Build companion filename: foo_albedo.png -> foo_normal.png (else foo_normal.png)
        std::string stem_u8 = path_to_utf8(out_atlas_png.stem());
        const std::string suffix = "_albedo";
        if (stem_u8.size() > suffix.size() &&
            stem_u8.compare(stem_u8.size() - suffix.size(), suffix.size(), suffix) == 0) {
            stem_u8.resize(stem_u8.size() - suffix.size());
        }
        out_normal_png = out_atlas_png.parent_path() / path_from_utf8(stem_u8 + "_normal.png");

        const std::size_t npix = static_cast<std::size_t>(atlas_sz) * atlas_sz;
        std::vector<float> lum(npix, 0.0f);
        for (std::size_t i = 0; i < npix; ++i) {
            lum[i] = (0.299f * atlas_rgb[i * 3 + 0] +
                      0.587f * atlas_rgb[i * 3 + 1] +
                      0.114f * atlas_rgb[i * 3 + 2]) * (1.0f / 255.0f);
        }
        // Default neutral OpenGL/glTF tangent-space normal = (0, 0, 1) -> RGB (128, 128, 255)
        std::vector<std::uint8_t> norm_rgb(npix * 3, 128);
        for (std::size_t i = 0; i < npix; ++i) norm_rgb[i * 3 + 2] = 255;

        const float strength = std::clamp(opts.normal_map_strength, 0.2f, 6.0f);
        for (int y = 1; y < atlas_sz - 1; ++y) {
            const std::size_t rm = static_cast<std::size_t>(y - 1) * atlas_sz;
            const std::size_t r0 = static_cast<std::size_t>(y) * atlas_sz;
            const std::size_t rp = static_cast<std::size_t>(y + 1) * atlas_sz;
            for (int x = 1; x < atlas_sz - 1; ++x) {
                const std::size_t o = r0 + static_cast<std::size_t>(x);
                if (!atlas_mask[o]) continue;
                // Keep neutral normal on 1px chart border so chart seams never get artificial normal bevels
                if (!atlas_mask[o - 1] || !atlas_mask[o + 1] || !atlas_mask[rm + x] || !atlas_mask[rp + x]) {
                    continue;
                }
                const float gx = (-lum[rm + x - 1] + lum[rm + x + 1]
                                  - 2.0f * lum[r0 + x - 1] + 2.0f * lum[r0 + x + 1]
                                  - lum[rp + x - 1] + lum[rp + x + 1]) * 0.25f;
                const float gy = (-lum[rm + x - 1] - 2.0f * lum[rm + x] - lum[rm + x + 1]
                                  + lum[rp + x - 1] + 2.0f * lum[rp + x] + lum[rp + x + 1]) * 0.25f;
                glm::vec3 n(-gx * strength, gy * strength, 1.0f);
                n = glm::normalize(n);
                norm_rgb[o * 3 + 0] = static_cast<std::uint8_t>(std::clamp(std::lround((n.x * 0.5f + 0.5f) * 255.0f), 0L, 255L));
                norm_rgb[o * 3 + 1] = static_cast<std::uint8_t>(std::clamp(std::lround((n.y * 0.5f + 0.5f) * 255.0f), 0L, 255L));
                norm_rgb[o * 3 + 2] = static_cast<std::uint8_t>(std::clamp(std::lround((n.z * 0.5f + 0.5f) * 255.0f), 128L, 255L));
            }
        }

        std::vector<std::uint8_t> npng;
        npng.reserve(npix);
        auto nwrite_cb = [](void* ctx, void* data, int size) {
            auto* v = static_cast<std::vector<std::uint8_t>*>(ctx);
            const auto* b = static_cast<const std::uint8_t*>(data);
            v->insert(v->end(), b, b + size);
        };
        if (stbi_write_png_to_func(nwrite_cb, &npng, atlas_sz, atlas_sz, 3, norm_rgb.data(), atlas_sz * 3) && !npng.empty()) {
            std::ofstream nofs(out_normal_png, std::ios::binary | std::ios::trunc);
            if (nofs.is_open()) {
                nofs.write(reinterpret_cast<const char*>(npng.data()), static_cast<std::streamsize>(npng.size()));
                if (nofs.good()) {
                    stored_normal_path = path_to_utf8(out_normal_png);
                    if (!project_root.empty()) {
                        std::error_code nec;
                        const auto rel_n = std::filesystem::relative(out_normal_png, project_root, nec);
                        if (!nec && !rel_n.empty() && rel_n.native()[0] != '.') {
                            stored_normal_path = path_to_utf8(rel_n);
                        }
                    }
                    res.normal_png_path = out_normal_png;
                }
            }
        }
    }

    // 7. Write PNG atlas file safely via UTF-8 wide-path ofstream using stbi_write_png_to_func
    std::error_code ec;
    if (out_atlas_png.has_parent_path()) {
        std::filesystem::create_directories(out_atlas_png.parent_path(), ec);
    }
    std::vector<std::uint8_t> png_bytes;
    png_bytes.reserve(static_cast<std::size_t>(atlas_sz) * atlas_sz);
    auto write_cb = [](void* ctx, void* data, int size) {
        auto* out_vec = static_cast<std::vector<std::uint8_t>*>(ctx);
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        out_vec->insert(out_vec->end(), bytes, bytes + size);
    };
    if (!stbi_write_png_to_func(write_cb, &png_bytes, atlas_sz, atlas_sz, 3, atlas_rgb.data(), atlas_sz * 3) ||
        png_bytes.empty()) {
        res.error = "No se pudo codificar el atlas de textura PNG.";
        return res;
    }
    {
        std::ofstream ofs(out_atlas_png, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            res.error = "No se pudo abrir el archivo de textura PNG para escritura.";
            return res;
        }
        ofs.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
        if (!ofs.good()) {
            res.error = "Error escribiendo el atlas de textura PNG.";
            return res;
        }
    }

    // Store clean relative path if inside project_root, else absolute UTF-8 path
    std::string stored_tex_path = path_to_utf8(out_atlas_png);
    if (!project_root.empty()) {
        const auto rel = std::filesystem::relative(out_atlas_png, project_root, ec);
        if (!ec && !rel.empty() && rel.native()[0] != '.') {
            stored_tex_path = path_to_utf8(rel);
        }
    }
    out_mesh.texture_path = stored_tex_path;
    out_mesh.normal_texture_path = stored_normal_path;

    res.textured_mesh = std::move(out_mesh);
    res.atlas_png_path = out_atlas_png;
    res.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    res.success = true;

    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "Textura UV lista: %dx%d PNG, %zu charts, %zu/%zu tris proyectados (%.1fs)",
                  atlas_sz, atlas_sz, res.charts_packed, res.textured_triangles, res.total_triangles, res.elapsed_seconds);
    res.summary = sbuf;
    res.logs.push_back(res.summary);
    report_prog(progress, 1.0f, "Textura UV completada", res.summary);
    return res;
}

} // namespace

TextureBakeResult MeshTextureBaker::bake_group_mesh_texture(const Project& project,
                                                            std::string_view group_id,
                                                            const std::filesystem::path& project_root,
                                                            const std::filesystem::path& out_atlas_png,
                                                            const TextureBakeOptions& opts,
                                                            const std::atomic<bool>* cancel_flag,
                                                            const SfmProgressCallback& progress) {
    TextureBakeResult res;
    res.group_id = std::string(group_id);
    const Group* grp = project.find_group(group_id);
    if (!grp || grp->kind != GroupKind::Atomic) {
        res.error = "Selecciona un grupo atómico con malla 3D reconstruida.";
        return res;
    }

    const ModelAsset* target_mdl = nullptr;
    for (const auto& m : grp->models) {
        if (m.id.rfind("mesh-reconstructed", 0) == 0 && !m.preview.vertices.empty() && !m.preview.indices.empty()) {
            target_mdl = &m;
            break;
        }
    }
    if (!target_mdl) {
        for (const auto& m : grp->models) {
            if (!m.preview.vertices.empty() && !m.preview.indices.empty()) {
                target_mdl = &m;
                break;
            }
        }
    }
    if (!target_mdl) {
        res.error = "Genera una Malla 3D primero antes de proyectar textura UV.";
        return res;
    }

    std::unordered_set<std::string> visible_photos;
    if (!grp->environment.islands.empty()) {
        for (const auto& isl : grp->environment.islands) {
            if (!isl.visible) continue;
            for (const auto& pid : isl.photo_ids) visible_photos.insert(pid);
        }
    }

    std::vector<const Photo*> reg_photos;
    for (const auto& pid : grp->photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (!ph || ph->excluded_blurry || !ph->computed_pose.has_value() || ph->file_path.empty()) continue;
        if (!visible_photos.empty() && !visible_photos.count(pid)) continue;
        reg_photos.push_back(ph);
    }
    if (reg_photos.empty()) {
        res.error = "No hay fotos calibradas visibles para proyectar la textura.";
        return res;
    }

    report_prog(progress, 0.03f, "Textura UV (Cargando fotos)", "0 / " + std::to_string(reg_photos.size()));
    std::vector<TexView> loaded(reg_photos.size());
    std::vector<bool> ok_flags(reg_photos.size(), false);
    std::atomic<std::size_t> done_cnt{0};
    std::mutex pmtx;

    parallel_for_tex(reg_photos.size(), opts.max_threads, cancel_flag, [&](std::size_t i) {
        const Photo& ph = *reg_photos[i];
        std::error_code ec;
        std::filesystem::path resolved = path_from_utf8(ph.file_path);
        if (resolved.is_relative() && !project_root.empty()) {
            const auto cand = project_root / resolved;
            if (std::filesystem::exists(cand, ec) && !ec) resolved = cand;
        }
        if (std::filesystem::exists(resolved, ec) && !ec) {
            std::ifstream ifs(resolved, std::ios::binary | std::ios::ate);
            if (ifs.is_open()) {
                const std::streamsize sz = ifs.tellg();
                if (sz > 0 && sz < 256 * 1024 * 1024) {
                    ifs.seekg(0, std::ios::beg);
                    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
                    if (ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
                        const ExifMetadata exif = parse_jpeg_exif_bytes(bytes.data(), bytes.size());
                        int sw = 0, sh = 0, comp = 0;
                        unsigned char* raw = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &sw, &sh, &comp, 4);
                        if (raw) {
                            int ow = sw, oh = sh;
                            auto oriented = orient_rgba_tex(raw, sw, sh, exif.orientation, ow, oh);
                            stbi_image_free(raw);
                            loaded[i] = build_tex_view_from_rgba(oriented.data(), ow, oh, project, ph, group_id, opts.max_photo_dim);
                            ok_flags[i] = (loaded[i].w >= 32 && loaded[i].h >= 32);
                        }
                    }
                }
            }
        }
        const std::size_t c = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
        if (progress && (c == reg_photos.size() || (c % 4 == 0))) {
            std::lock_guard<std::mutex> lk(pmtx);
            report_prog(progress, 0.03f + 0.14f * static_cast<float>(c) / static_cast<float>(reg_photos.size()),
                        "Textura UV (Cargando fotos)", std::to_string(c) + " / " + std::to_string(reg_photos.size()));
        }
    });

    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "Texturizado UV cancelado.";
        return res;
    }

    std::vector<TexView> views;
    views.reserve(reg_photos.size());
    for (std::size_t i = 0; i < reg_photos.size(); ++i) {
        if (ok_flags[i]) views.push_back(std::move(loaded[i]));
    }

    return bake_mesh_texture_core(std::string(group_id), target_mdl->preview, views,
                                  out_atlas_png, project_root, opts, cancel_flag, progress);
}

TextureBakeResult MeshTextureBaker::bake_mesh_texture_from_rgba(const Project& project,
                                                                std::string_view group_id,
                                                                const MeshPreview& input_mesh,
                                                                const std::vector<InMemoryImageView>& images,
                                                                const std::filesystem::path& out_atlas_png,
                                                                const TextureBakeOptions& opts,
                                                                const std::atomic<bool>* cancel_flag,
                                                                const SfmProgressCallback& progress) {
    std::vector<TexView> views;
    views.reserve(images.size());
    for (const auto& img : images) {
        const Photo* ph = project.find_photo(img.photo_id);
        if (!ph || ph->excluded_blurry || !ph->computed_pose.has_value() || !img.rgba) continue;
        TexView v = build_tex_view_from_rgba(img.rgba, img.width, img.height, project, *ph, group_id, opts.max_photo_dim);
        if (v.w >= 32 && v.h >= 32) views.push_back(std::move(v));
    }
    return bake_mesh_texture_core(std::string(group_id), input_mesh, views,
                                  out_atlas_png, {}, opts, cancel_flag, progress);
}

void apply_texture_bake_to_project(Project& project,
                                   std::string_view group_id,
                                   const TextureBakeResult& result) {
    Group* grp = project.find_group(group_id);
    if (!grp || !result.success) return;

    ModelAsset* target_mdl = nullptr;
    for (auto& m : grp->models) {
        if (m.id.rfind("mesh-reconstructed", 0) == 0) { target_mdl = &m; break; }
    }
    if (!target_mdl && !grp->models.empty()) target_mdl = &grp->models.back();
    if (!target_mdl) return;

    target_mdl->preview = result.textured_mesh;
    target_mdl->name = "Malla 3D Texturizada (UV)";

    // Upsert TextureSet asset in group
    bool updated = false;
    for (auto& tx : grp->textures) {
        if (tx.id == "tex-baked-uv") {
            tx.name = "Atlas Fotográfico UV (" + std::to_string(result.atlas_width) + "px)";
            tx.albedo_path = result.textured_mesh.texture_path;
            tx.normal_path = result.textured_mesh.normal_texture_path;
            updated = true;
            break;
        }
    }
    if (!updated) {
        TextureSet ts;
        ts.id = "tex-baked-uv";
        ts.name = "Atlas Fotográfico UV (" + std::to_string(result.atlas_width) + "px)";
        ts.albedo_path = result.textured_mesh.texture_path;
        ts.normal_path = result.textured_mesh.normal_texture_path;
        grp->textures.push_back(std::move(ts));
    }
    project.mark_dependents_dirty(group_id);
}

} // namespace observe::sfm
