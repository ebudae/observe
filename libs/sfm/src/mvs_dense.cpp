#include "observe/sfm/mvs_dense.hpp"
#include "observe/core/exif_reader.hpp"
#include "observe/core/path_utf8.hpp"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <numeric>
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
    int t = req > 0 ? req : std::clamp(hw, 1, 8);
    t = std::clamp(t, 1, 16);
    if (items < static_cast<std::size_t>(t)) t = std::max(1, static_cast<int>(items));
    return t;
}

template <typename Fn>
void parallel_for_mvs(std::size_t count, int max_threads, const std::atomic<bool>* cancel_flag, Fn&& fn) {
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
    for (auto& w : workers) if (w.joinable()) w.join();
}

struct MvsRng {
    std::uint32_t s = 0x12345678u;
    float next_f() noexcept {
        std::uint32_t x = s ? s : 2463534242u;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        s = x;
        return static_cast<float>(x & 0x00FFFFFFu) / 16777216.0f;
    }
    float range(float lo, float hi) noexcept { return lo + (hi - lo) * next_f(); }
};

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

std::vector<unsigned char> orient_rgba_mvs(const unsigned char* src, int sw, int sh, int orientation, int& ow, int& oh) {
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

struct MvsView {
    std::string photo_id;
    std::string island_id;
    int w = 0;
    int h = 0;
    Extrinsics ext;
    glm::dvec3 center{0.0};
    glm::dvec3 forward{0.0, 0.0, -1.0};
    IntrinsicsMatrix K;
    float sharpness_weight = 1.0f; // Higher weight for sharper photos during multi-view fusion
    float d_min = 0.2f;
    float d_max = 10.0f;
    float d_med = 2.0f;

    std::vector<float> gray;
    std::vector<glm::vec3> rgb;
    std::vector<std::uint8_t> valid_mask; // 1 = allowed in mesh (Rule R-05), 0 = excluded
    std::vector<SemanticClass> sem_map;
    std::vector<std::string> inst_palette;
    std::vector<std::uint16_t> inst_map;

    std::vector<std::size_t> src_views;

    // Estimated per-pixel depth, front-facing camera-space normal (nz > 0), and ZNCC score [-1..1]
    std::vector<float> depth;
    std::vector<glm::vec3> normal;
    std::vector<float> score;
};

inline float sample_gray_bilinear(const MvsView& v, float x, float y) noexcept {
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);
    const std::size_t r0 = static_cast<std::size_t>(y0) * v.w;
    const std::size_t r1 = r0 + static_cast<std::size_t>(v.w);
    const float top = v.gray[r0 + x0] + (v.gray[r0 + x0 + 1] - v.gray[r0 + x0]) * tx;
    const float bot = v.gray[r1 + x0] + (v.gray[r1 + x0 + 1] - v.gray[r1 + x0]) * tx;
    return top + (bot - top) * ty;
}

MvsView build_mvs_view_from_rgba(const unsigned char* rgba,
                                 int img_w,
                                 int img_h,
                                 const Project& project,
                                 const Photo& photo,
                                 std::string_view group_id,
                                 const std::string& island_id,
                                 int max_dim) {
    MvsView view;
    view.photo_id = photo.id;
    view.island_id = island_id;
    if (!rgba || img_w < 16 || img_h < 16 || !photo.computed_pose.has_value()) return view;

    const int max_side = std::max(img_w, img_h);
    const float sc = (max_side > max_dim && max_dim >= 64) ? (static_cast<float>(max_dim) / static_cast<float>(max_side)) : 1.0f;
    view.w = std::max(32, static_cast<int>(std::round(static_cast<float>(img_w) * sc)));
    view.h = std::max(32, static_cast<int>(std::round(static_cast<float>(img_h) * sc)));

    view.ext = camera_pose_to_extrinsics(*photo.computed_pose);
    view.center = view.ext.camera_center();
    view.forward = glm::normalize(glm::transpose(view.ext.R) * glm::dvec3(0.0, 0.0, -1.0));

    const IntrinsicsMatrix K_orig = resolve_photo_intrinsics(project, photo, img_w, img_h);
    const double sx = static_cast<double>(view.w) / static_cast<double>(img_w);
    const double sy = static_cast<double>(view.h) / static_cast<double>(img_h);
    // Output view is 100% distortion-free rectilinear pinhole (k1=0, k2=0) for exact epipolar PatchMatch!
    view.K = {K_orig.fx * sx, K_orig.fy * sy, K_orig.cx * sx, K_orig.cy * sy, 0.0, 0.0};
    view.sharpness_weight = (photo.sharpness_score >= 0.0)
        ? static_cast<float>(std::clamp(photo.sharpness_score / 120.0, 0.45, 1.85))
        : 1.0f;
    const bool has_dist = (std::abs(K_orig.k1) > 1e-7 || std::abs(K_orig.k2) > 1e-7);

    const std::size_t npix = static_cast<std::size_t>(view.w) * view.h;
    view.gray.resize(npix);
    view.rgb.resize(npix);
    view.valid_mask.assign(npix, 1);
    view.sem_map.assign(npix, project.effective_default_class(group_id));
    view.inst_palette.push_back("");
    view.inst_map.assign(npix, 0);

    std::unordered_map<std::string, std::uint16_t> inst_lookup;
    auto intern_inst = [&](const std::string& s) -> std::uint16_t {
        if (s.empty()) return 0;
        auto it = inst_lookup.find(s);
        if (it != inst_lookup.end()) return it->second;
        const auto id = static_cast<std::uint16_t>(view.inst_palette.size());
        view.inst_palette.push_back(s);
        inst_lookup[s] = id;
        return id;
    };

    const SemanticClass def_cls = project.effective_default_class(group_id);
    std::array<bool, static_cast<std::size_t>(SemanticClass::Count)> cls_allowed{};
    for (std::size_t c = 0; c < cls_allowed.size(); ++c) {
        const auto pol = project.effective_policy(group_id, static_cast<SemanticClass>(c));
        cls_allowed[c] = pol.include_in_mesh;
    }

    const float inv_sx = static_cast<float>(img_w) / static_cast<float>(view.w);
    const float inv_sy = static_cast<float>(img_h) / static_cast<float>(view.h);

    for (int y = 0; y < view.h; ++y) {
        const float fy_lin = std::clamp((static_cast<float>(y) + 0.5f) * inv_sy - 0.5f, 0.0f, static_cast<float>(img_h - 1));
        const float v_lin = (static_cast<float>(y) + 0.5f) / static_cast<float>(view.h);

        for (int x = 0; x < view.w; ++x) {
            const std::size_t oi = static_cast<std::size_t>(y) * view.w + x;
            float fx = 0.0f;
            float fy = fy_lin;
            float u_uv = 0.0f;
            float v_uv = v_lin;

            if (has_dist) {
                const double xn = (static_cast<double>(x) + 0.5 - view.K.cx) / view.K.fx;
                const double yn = (view.K.cy - (static_cast<double>(y) + 0.5)) / view.K.fy;
                const double r2 = std::min(xn * xn + yn * yn, 4.0);
                const double rad = 1.0 + K_orig.k1 * r2 + K_orig.k2 * r2 * r2;
                const double sx_src = K_orig.cx + K_orig.fx * (xn * rad) - 0.5;
                const double sy_src = K_orig.cy - K_orig.fy * (yn * rad) - 0.5;
                if (sx_src < 0.0 || sy_src < 0.0 ||
                    sx_src >= static_cast<double>(img_w - 1) || sy_src >= static_cast<double>(img_h - 1)) {
                    view.rgb[oi] = {0.0f, 0.0f, 0.0f};
                    view.gray[oi] = 0.0f;
                    view.valid_mask[oi] = 0;
                    continue;
                }
                fx = static_cast<float>(sx_src);
                fy = static_cast<float>(sy_src);
                u_uv = static_cast<float>((sx_src + 0.5) / static_cast<double>(img_w));
                v_uv = static_cast<float>((sy_src + 0.5) / static_cast<double>(img_h));
            } else {
                fx = std::clamp((static_cast<float>(x) + 0.5f) * inv_sx - 0.5f, 0.0f, static_cast<float>(img_w - 1));
                u_uv = (static_cast<float>(x) + 0.5f) / static_cast<float>(view.w);
            }

            const int x0 = std::clamp(static_cast<int>(fx), 0, img_w - 1);
            const int x1 = std::min(x0 + 1, img_w - 1);
            const float tx = fx - static_cast<float>(x0);
            const int y0 = std::clamp(static_cast<int>(fy), 0, img_h - 1);
            const int y1 = std::min(y0 + 1, img_h - 1);
            const float ty = fy - static_cast<float>(y0);

            auto fetch = [&](int px, int py) -> glm::vec3 {
                const std::size_t idx = (static_cast<std::size_t>(py) * img_w + px) * 4;
                return {rgba[idx + 0] / 255.0f, rgba[idx + 1] / 255.0f, rgba[idx + 2] / 255.0f};
            };
            const glm::vec3 c00 = fetch(x0, y0), c10 = fetch(x1, y0);
            const glm::vec3 c01 = fetch(x0, y1), c11 = fetch(x1, y1);
            const glm::vec3 col = glm::mix(glm::mix(c00, c10, tx), glm::mix(c01, c11, tx), ty);

            view.rgb[oi] = col;
            view.gray[oi] = (0.299f * col.r + 0.587f * col.g + 0.114f * col.b) * 255.0f;

            SemanticClass cls = def_cls;
            std::string iid;
            if (!photo.bitmap_mask.empty()) {
                if (auto co = photo.bitmap_mask.class_at_uv(u_uv, v_uv)) cls = *co;
                iid = std::string(photo.bitmap_mask.instance_id_at_uv(u_uv, v_uv));
            } else if (!photo.regions.empty()) {
                for (const auto& reg : photo.regions) {
                    if (point_in_poly_uv(reg.polygon_uv, u_uv, v_uv)) {
                        cls = reg.semantic_class;
                        iid = reg.instance_id;
                    }
                }
            }
            view.sem_map[oi] = cls;
            view.valid_mask[oi] = cls_allowed[static_cast<std::size_t>(cls)] ? 1 : 0;
            if (!iid.empty()) view.inst_map[oi] = intern_inst(iid);
        }
    }

    return view;
}

struct RelCamTransform {
    glm::mat3 R_rel{1.0f};
    glm::vec3 t_rel{0.0f};
    float fx = 1.0f, fy = 1.0f, cx = 0.0f, cy = 0.0f;
    int w = 0, h = 0;
};

// Evaluates multi-view ZNCC score (average of best 2 source views for occlusion robustness) for plane (d, n_cam) at (x, y).
float eval_plane_zncc(const MvsView& ref,
                      const std::vector<const MvsView*>& srcs,
                      const std::vector<RelCamTransform>& rels,
                      int x,
                      int y,
                      float depth,
                      const glm::vec3& n_cam,
                      int patch_rad) noexcept {
    if (depth < ref.d_min || depth > ref.d_max || n_cam.z <= 0.15f) return -1.0f;

    const float inv_fx = 1.0f / static_cast<float>(ref.K.fx);
    const float inv_fy = 1.0f / static_cast<float>(ref.K.fy);
    const float cx = static_cast<float>(ref.K.cx);
    const float cy = static_cast<float>(ref.K.cy);

    const float xn0 = (static_cast<float>(x) - cx) * inv_fx;
    const float yn0 = (cy - static_cast<float>(y)) * inv_fy;
    const float denom0 = n_cam.x * xn0 + n_cam.y * yn0 - n_cam.z;
    if (denom0 >= -1e-4f) return -1.0f;
    const float plane_d = depth * denom0; // negative

    // Extract reference patch intensities & check texture variance (skip blank flat untextured patches)
    float ref_vals[49];
    glm::vec3 Xc_patch[49];
    int n_pix = 0;
    float sum_r = 0.0f, sum_r2 = 0.0f;

    for (int dy = -patch_rad; dy <= patch_rad; ++dy) {
        const int py = y + dy;
        const float yn = (cy - static_cast<float>(py)) * inv_fy;
        const std::size_t row = static_cast<std::size_t>(py) * ref.w;
        for (int dx = -patch_rad; dx <= patch_rad; ++dx) {
            const int px = x + dx;
            const float xn = (static_cast<float>(px) - cx) * inv_fx;
            const float dn = n_cam.x * xn + n_cam.y * yn - n_cam.z;
            if (dn >= -1e-4f) return -1.0f;
            const float dp = plane_d / dn;
            if (dp <= 1e-3f) return -1.0f;

            const float val = ref.gray[row + static_cast<std::size_t>(px)];
            ref_vals[n_pix] = val;
            Xc_patch[n_pix] = {dp * xn, dp * yn, -dp};
            sum_r += val;
            sum_r2 += val * val;
            ++n_pix;
        }
    }

    const float fn = static_cast<float>(n_pix);
    const float mean_r = sum_r / fn;
    const float var_r = sum_r2 - fn * mean_r * mean_r;
    if (var_r < 25.0f) return -1.0f; // Reject featureless blank wall patches

    float best1 = -1.0f, best2 = -1.0f;
    for (std::size_t si = 0; si < srcs.size(); ++si) {
        const MvsView& sv = *srcs[si];
        const RelCamTransform& rt = rels[si];

        float sum_s = 0.0f, sum_s2 = 0.0f, sum_rs = 0.0f;
        bool ok = true;
        for (int k = 0; k < n_pix; ++k) {
            const glm::vec3 Xs = rt.R_rel * Xc_patch[k] + rt.t_rel;
            if (Xs.z >= -1e-3f) { ok = false; break; }
            const float inv_d = 1.0f / (-Xs.z);
            const float u = rt.cx + rt.fx * Xs.x * inv_d;
            const float v = rt.cy - rt.fy * Xs.y * inv_d;
            if (u < 1.0f || u >= static_cast<float>(rt.w - 2) || v < 1.0f || v >= static_cast<float>(rt.h - 2)) {
                ok = false;
                break;
            }
            const float sval = sample_gray_bilinear(sv, u, v);
            sum_s += sval;
            sum_s2 += sval * sval;
            sum_rs += ref_vals[k] * sval;
        }
        if (!ok) continue;

        const float mean_s = sum_s / fn;
        const float var_s = sum_s2 - fn * mean_s * mean_s;
        if (var_s < 16.0f) continue;
        const float cov = sum_rs - fn * mean_r * mean_s;
        const float zncc = cov / std::sqrt(var_r * var_s);
        if (zncc > best1) {
            best2 = best1;
            best1 = zncc;
        } else if (zncc > best2) {
            best2 = zncc;
        }
    }

    if (srcs.size() >= 2 && best2 > -0.9f) {
        return 0.5f * (best1 + best2);
    }
    return best1;
}

glm::vec3 perturb_normal(const glm::vec3& n, float max_delta, MvsRng& rng) noexcept {
    glm::vec3 cand(
        n.x + rng.range(-max_delta, max_delta),
        n.y + rng.range(-max_delta, max_delta),
        std::max(0.20f, n.z + rng.range(-max_delta, max_delta)));
    const float l = glm::length(cand);
    return (l > 1e-6f) ? (cand / l) : glm::vec3(0.0f, 0.0f, 1.0f);
}

// Propagates neighbor pixel's plane hypothesis onto (x, y) by intersecting (x, y)'s viewing ray with neighbor's 3D plane!
float propagate_depth_along_plane(const MvsView& ref, int x_nbr, int y_nbr, float d_nbr, const glm::vec3& n_nbr, int x_dst, int y_dst) noexcept {
    const float inv_fx = 1.0f / static_cast<float>(ref.K.fx);
    const float inv_fy = 1.0f / static_cast<float>(ref.K.fy);
    const float cx = static_cast<float>(ref.K.cx);
    const float cy = static_cast<float>(ref.K.cy);

    const float xn_n = (static_cast<float>(x_nbr) - cx) * inv_fx;
    const float yn_n = (cy - static_cast<float>(y_nbr)) * inv_fy;
    const float xn_d = (static_cast<float>(x_dst) - cx) * inv_fx;
    const float yn_d = (cy - static_cast<float>(y_dst)) * inv_fy;

    const float plane_d = d_nbr * (n_nbr.x * xn_n + n_nbr.y * yn_n - n_nbr.z);
    const float denom = n_nbr.x * xn_d + n_nbr.y * yn_d - n_nbr.z;
    if (denom >= -1e-4f) return d_nbr;
    return std::clamp(plane_d / denom, ref.d_min, ref.d_max);
}

MvsDenseResult run_patchmatch_mvs_core(const Project& /*project*/,
                                       const Group& group,
                                       std::vector<MvsView>& views,
                                       const MvsDenseOptions& opts,
                                       const std::atomic<bool>* cancel_flag,
                                       const SfmProgressCallback& progress) {
    const auto t_start = std::chrono::steady_clock::now();
    MvsDenseResult res;
    res.group_id = group.id;

    if (views.size() < 2) {
        res.error = "Se necesitan al menos 2 camaras calculadas (SfM) con imagenes legibles para MVS denso.";
        return res;
    }

    // 1. Estimate per-view depth ranges [d_min, d_max] & sparse SfM depth seeds from sparse Environment points
    std::vector<std::vector<std::pair<int, float>>> sparse_seeds(views.size());
    for (std::size_t vi = 0; vi < views.size(); ++vi) {
        auto& v = views[vi];
        std::vector<float> depths;
        depths.reserve(group.environment.points.size() / 2);

        for (const auto& pt : group.environment.points) {
            if (!v.island_id.empty() && !pt.island_id.empty() && pt.island_id != v.island_id) continue;
            const glm::dvec3 Xc = v.ext.world_to_cam(pt.position);
            if (Xc.z >= -1e-3) continue;
            const glm::dvec2 px = v.K.project_cam(Xc);
            if (px.x < 2.0 || px.x >= v.w - 2.0 || px.y < 2.0 || px.y >= v.h - 2.0) continue;
            const float d = static_cast<float>(-Xc.z);
            if (std::isfinite(d) && d > 0.02f && d < 200.0f) {
                depths.push_back(d);
                const int ix = std::clamp(static_cast<int>(std::round(px.x)), 0, v.w - 1);
                const int iy = std::clamp(static_cast<int>(std::round(px.y)), 0, v.h - 1);
                sparse_seeds[vi].emplace_back(iy * v.w + ix, d);
            }
        }

        if (depths.size() >= 8) {
            std::sort(depths.begin(), depths.end());
            const float d02 = depths[depths.size() / 50];
            const float d50 = depths[depths.size() / 2];
            const float d98 = depths[(depths.size() * 98) / 100];
            v.d_min = std::max(0.05f, d02 * 0.65f);
            v.d_max = std::max(v.d_min + 0.5f, d98 * 1.35f);
            v.d_med = std::clamp(d50, v.d_min, v.d_max);
        } else {
            v.d_min = 0.25f;
            v.d_max = 12.0f;
            v.d_med = 2.5f;
        }
    }

    // 2. Select best neighboring source views inside the same island
    for (std::size_t r = 0; r < views.size(); ++r) {
        std::vector<std::pair<double, std::size_t>> scored;
        for (std::size_t s = 0; s < views.size(); ++s) {
            if (r == s) continue;
            if (!views[r].island_id.empty() && !views[s].island_id.empty() &&
                views[r].island_id != views[s].island_id) {
                continue;
            }
            const double cos_a = glm::dot(views[r].forward, views[s].forward);
            if (cos_a < 0.35) continue;
            const double base = glm::length(views[r].center - views[s].center);
            const double tri_deg = glm::degrees(std::atan2(base, static_cast<double>(views[r].d_med)));
            if (tri_deg < 1.2 || tri_deg > 52.0) continue;
            const double w_ang = std::exp(-std::pow((tri_deg - 14.0) / 13.0, 2.0));
            const double score = w_ang * (0.4 + 0.6 * cos_a);
            scored.emplace_back(score, s);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const std::size_t keep = std::min(scored.size(), static_cast<std::size_t>(std::max(1, opts.max_source_views)));
        views[r].src_views.reserve(keep);
        for (std::size_t k = 0; k < keep; ++k) views[r].src_views.push_back(scored[k].second);
    }

    // 3. Parallel PatchMatch Stereo depth + normal estimation per view
    report_prog(progress, 0.12f, "MVS PatchMatch", "Estimando mapas de profundidad (" + std::to_string(views.size()) + " vistas)");
    const int patch_rad = std::clamp(opts.patch_radius, 1, 3);
    const int pm_iters = std::clamp(opts.iterations, 1, 5);
    std::atomic<std::size_t> views_done{0};
    std::mutex prog_mtx;

    parallel_for_mvs(views.size(), opts.max_threads, cancel_flag, [&](std::size_t vi) {
        MvsView& ref = views[vi];
        const std::size_t npix = static_cast<std::size_t>(ref.w) * ref.h;
        ref.depth.assign(npix, 0.0f);
        ref.normal.assign(npix, glm::vec3(0.0f, 0.0f, 1.0f));
        ref.score.assign(npix, -1.0f);

        if (ref.src_views.empty()) return;

        std::vector<const MvsView*> srcs;
        std::vector<RelCamTransform> rels;
        srcs.reserve(ref.src_views.size());
        rels.reserve(ref.src_views.size());
        const glm::dmat3 R_ref_T = glm::transpose(ref.ext.R);
        for (std::size_t si : ref.src_views) {
            const MvsView& sv = views[si];
            srcs.push_back(&sv);
            RelCamTransform rt;
            const glm::dmat3 R_rel = sv.ext.R * R_ref_T;
            const glm::dvec3 t_rel = sv.ext.t - R_rel * ref.ext.t;
            rt.R_rel = glm::mat3(R_rel);
            rt.t_rel = glm::vec3(t_rel);
            rt.fx = static_cast<float>(sv.K.fx);
            rt.fy = static_cast<float>(sv.K.fy);
            rt.cx = static_cast<float>(sv.K.cx);
            rt.cy = static_cast<float>(sv.K.cy);
            rt.w = sv.w;
            rt.h = sv.h;
            rels.push_back(rt);
        }

        // Seed depth map with sparse SfM projections first (fast local convergence!)
        for (const auto& [pidx, sd] : sparse_seeds[vi]) {
            const int sx = pidx % ref.w;
            const int sy = pidx / ref.w;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const int nx = sx + dx, ny = sy + dy;
                    if (nx < patch_rad || nx >= ref.w - patch_rad || ny < patch_rad || ny >= ref.h - patch_rad) continue;
                    const std::size_t idx = static_cast<std::size_t>(ny) * ref.w + nx;
                    if (!ref.valid_mask[idx]) continue;
                    ref.depth[idx] = sd;
                }
            }
        }

        MvsRng rng{0x9E3779B9u ^ static_cast<std::uint32_t>(vi * 2654435761u)};
        const int border = patch_rad + 1;

        // Random initialization (testing 3 random depths + seeded depth)
        for (int y = border; y < ref.h - border; ++y) {
            for (int x = border; x < ref.w - border; ++x) {
                const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                if (!ref.valid_mask[idx]) continue;

                float best_d = ref.depth[idx] > 0.0f ? ref.depth[idx] : rng.range(ref.d_min, ref.d_max);
                glm::vec3 best_n(0.0f, 0.0f, 1.0f);
                float best_s = eval_plane_zncc(ref, srcs, rels, x, y, best_d, best_n, patch_rad);

                for (int t = 0; t < 3; ++t) {
                    const float cd = rng.range(ref.d_min, ref.d_max);
                    const glm::vec3 cn = perturb_normal({0.0f, 0.0f, 1.0f}, 0.45f, rng);
                    const float cs = eval_plane_zncc(ref, srcs, rels, x, y, cd, cn, patch_rad);
                    if (cs > best_s) {
                        best_s = cs;
                        best_d = cd;
                        best_n = cn;
                    }
                }
                ref.depth[idx] = best_d;
                ref.normal[idx] = best_n;
                ref.score[idx] = best_s;
            }
        }

        // Alternating PatchMatch spatial propagation + shrinking random refinement
        const float d_span = ref.d_max - ref.d_min;
        for (int iter = 0; iter < pm_iters; ++iter) {
            if (is_cancelled(cancel_flag)) return;
            const bool fwd = (iter % 2 == 0);
            const int y_beg = fwd ? border : (ref.h - border - 1);
            const int y_end = fwd ? (ref.h - border) : (border - 1);
            const int y_step = fwd ? 1 : -1;
            const int x_beg = fwd ? border : (ref.w - border - 1);
            const int x_end = fwd ? (ref.w - border) : (border - 1);
            const int x_step = fwd ? 1 : -1;

            const float ref_d_win = d_span * std::pow(0.30f, static_cast<float>(iter + 1));
            const float ref_n_win = 0.35f * std::pow(0.45f, static_cast<float>(iter));

            for (int y = y_beg; y != y_end; y += y_step) {
                for (int x = x_beg; x != x_end; x += x_step) {
                    const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                    if (!ref.valid_mask[idx]) continue;

                    float best_d = ref.depth[idx];
                    glm::vec3 best_n = ref.normal[idx];
                    float best_s = ref.score[idx];

                    auto try_neighbor = [&](int nx, int ny) {
                        if (nx < border || nx >= ref.w - border || ny < border || ny >= ref.h - border) return;
                        const std::size_t nidx = static_cast<std::size_t>(ny) * ref.w + nx;
                        if (ref.score[nidx] <= -0.5f) return;
                        const float cd = propagate_depth_along_plane(ref, nx, ny, ref.depth[nidx], ref.normal[nidx], x, y);
                        const glm::vec3 cn = ref.normal[nidx];
                        const float cs = eval_plane_zncc(ref, srcs, rels, x, y, cd, cn, patch_rad);
                        if (cs > best_s) {
                            best_s = cs;
                            best_d = cd;
                            best_n = cn;
                        }
                    };

                    try_neighbor(x - x_step, y);
                    try_neighbor(x, y - y_step);
                    try_neighbor(x - 2 * x_step, y);
                    try_neighbor(x, y - 2 * y_step);

                    // Shrinking random refinement
                    for (int r = 0; r < 2; ++r) {
                        const float cd = std::clamp(best_d + rng.range(-ref_d_win, ref_d_win), ref.d_min, ref.d_max);
                        const glm::vec3 cn = perturb_normal(best_n, ref_n_win, rng);
                        const float cs = eval_plane_zncc(ref, srcs, rels, x, y, cd, cn, patch_rad);
                        if (cs > best_s) {
                            best_s = cs;
                            best_d = cd;
                            best_n = cn;
                        }
                    }

                    ref.depth[idx] = best_d;
                    ref.normal[idx] = best_n;
                    ref.score[idx] = best_s;
                }
            }
        }

        // Edge-preserving 3x3 depth median & normal smoothing filter (cleans JPEG compression depth speckles!)
        {
            std::vector<float> filt_d = ref.depth;
            std::vector<glm::vec3> filt_n = ref.normal;
            const float min_sc_f = static_cast<float>(opts.min_zncc * 0.80);
            std::array<float, 9> nd_buf{};
            for (int y = border + 1; y < ref.h - border - 1; ++y) {
                for (int x = border + 1; x < ref.w - border - 1; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                    if (!ref.valid_mask[idx] || ref.score[idx] < min_sc_f) continue;
                    const float d0 = ref.depth[idx];
                    const float tol = d0 * 0.085f;
                    int cnt = 0;
                    glm::vec3 nsum(0.0f);
                    for (int dy = -1; dy <= 1; ++dy) {
                        const std::size_t rr = static_cast<std::size_t>(y + dy) * ref.w;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const std::size_t ni = rr + static_cast<std::size_t>(x + dx);
                            if (!ref.valid_mask[ni] || ref.score[ni] < min_sc_f) continue;
                            const float nd = ref.depth[ni];
                            if (std::abs(nd - d0) <= tol) {
                                nd_buf[static_cast<std::size_t>(cnt++)] = nd;
                                nsum += ref.normal[ni];
                            }
                        }
                    }
                    if (cnt >= 4) {
                        std::nth_element(nd_buf.begin(), nd_buf.begin() + cnt / 2, nd_buf.begin() + cnt);
                        filt_d[idx] = nd_buf[static_cast<std::size_t>(cnt / 2)];
                        const float nl = glm::length(nsum);
                        if (nl > 1e-5f) filt_n[idx] = nsum / nl;
                    }
                }
            }
            ref.depth.swap(filt_d);
            ref.normal.swap(filt_n);
        }

        const std::size_t c = views_done.fetch_add(1, std::memory_order_relaxed) + 1;
        if (progress && (c == views.size() || (c % 2 == 0))) {
            std::lock_guard<std::mutex> lk(prog_mtx);
            report_prog(progress, 0.12f + 0.68f * (static_cast<float>(c) / static_cast<float>(views.size())),
                        "MVS PatchMatch",
                        std::to_string(c) + " / " + std::to_string(views.size()) + " mapas de profundidad");
        }
    });

    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "MVS denso cancelado.";
        return res;
    }

    // 4. Multi-View Geometric Consistency Filtering & Oriented Voxel Fusion
    report_prog(progress, 0.82f, "Fusionando nube densa", "Filtrado geometrico multivista y voxeles");

    // Determine auto voxel size from median physical pixel footprint (invariant to outliers & multi-island gaps!)
    double voxel_size = opts.voxel_size;
    if (voxel_size <= 1e-6) {
        std::vector<double> footprints;
        footprints.reserve(views.size());
        for (const auto& v : views) {
            if (v.d_min > 1e-4f && v.d_max > v.d_min && v.K.fx > 20.0) {
                const double d_med = std::sqrt(static_cast<double>(v.d_min) * static_cast<double>(v.d_max));
                footprints.push_back(d_med / v.K.fx);
            }
        }
        if (!footprints.empty()) {
            const std::size_t mid = footprints.size() / 2;
            std::nth_element(footprints.begin(), footprints.begin() + static_cast<std::ptrdiff_t>(mid), footprints.end());
            voxel_size = std::clamp(footprints[mid] * 1.85, 0.004, 0.035);
        } else {
            voxel_size = 0.015;
        }
    }
    const double inv_voxel = 1.0 / voxel_size;

    struct VoxelKey {
        std::int64_t x, y, z;
        std::string island_id;
        bool operator==(const VoxelKey& o) const noexcept {
            return x == o.x && y == o.y && z == o.z && island_id == o.island_id;
        }
    };
    struct VoxelKeyHash {
        std::size_t operator()(const VoxelKey& k) const noexcept {
            std::size_t h = static_cast<std::size_t>(k.x * 73856093LL) ^
                            static_cast<std::size_t>(k.y * 19349663LL) ^
                            static_cast<std::size_t>(k.z * 83492791LL);
            h ^= std::hash<std::string>{}(k.island_id) + 0x9e3779b9u + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct VoxelAccum {
        glm::dvec3 pos_sum{0.0};
        glm::dvec3 norm_sum{0.0};
        glm::vec3 col_sum{0.0f};
        float weight_sum = 0.0f;
        int count = 0;
        SemanticClass sem_cls = SemanticClass::Static;
        std::string instance_id;
    };

    std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash> voxels;
    voxels.reserve(std::min<std::size_t>(opts.max_output_points * 2, 300000));

    const int border = patch_rad + 1;
    for (std::size_t vi = 0; vi < views.size(); ++vi) {
        if (is_cancelled(cancel_flag)) {
            res.cancelled = true;
            res.summary = "MVS denso cancelado durante la fusion.";
            return res;
        }
        const MvsView& ref = views[vi];
        if (ref.src_views.empty()) continue;
        const int req_views = std::min(std::max(1, opts.min_consistent_views), static_cast<int>(ref.src_views.size()));
        const glm::dmat3 R_ref_T = glm::transpose(ref.ext.R);

        for (int y = border; y < ref.h - border; ++y) {
            for (int x = border; x < ref.w - border; ++x) {
                const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                if (!ref.valid_mask[idx]) continue;

                const SemanticClass cls = ref.sem_map[idx];
                const double min_sc = (cls == SemanticClass::Reflective) ? std::max(0.62, opts.min_zncc) : opts.min_zncc;
                const float sc = ref.score[idx];
                if (sc < static_cast<float>(min_sc)) continue;

                const float d = ref.depth[idx];
                if (d < ref.d_min || d > ref.d_max) continue;

                const glm::dvec2 nrm = ref.K.pixel_to_norm({static_cast<double>(x), static_cast<double>(y)});
                const glm::dvec3 Xc(static_cast<double>(d) * nrm.x, static_cast<double>(d) * nrm.y, -static_cast<double>(d));
                const glm::dvec3 Xw = ref.ext.cam_to_world(Xc);
                const glm::dvec3 Nw = glm::normalize(R_ref_T * glm::dvec3(ref.normal[idx]));

                int consistent = 0;
                for (std::size_t si : ref.src_views) {
                    const MvsView& sv = views[si];
                    const glm::dvec3 Xs = sv.ext.world_to_cam(Xw);
                    if (Xs.z >= -1e-4) continue;
                    const glm::dvec2 ps = sv.K.project_cam(Xs);
                    const int sx = static_cast<int>(std::round(ps.x));
                    const int sy = static_cast<int>(std::round(ps.y));
                    if (sx < border || sx >= sv.w - border || sy < border || sy >= sv.h - border) continue;
                    const std::size_t sidx = static_cast<std::size_t>(sy) * sv.w + sx;
                    if (!sv.valid_mask[sidx] || sv.score[sidx] < static_cast<float>(opts.min_zncc * 0.85)) continue;

                    const double d_exp = -Xs.z;
                    const double d_src = static_cast<double>(sv.depth[sidx]);
                    if (std::abs(d_src - d_exp) > opts.depth_consistency_rel * d_exp) continue;

                    // Forward-backward reprojection check from source depth back into ref
                    const glm::dvec2 snrm = sv.K.pixel_to_norm({static_cast<double>(sx), static_cast<double>(sy)});
                    const glm::dvec3 Xw_s = sv.ext.cam_to_world({d_src * snrm.x, d_src * snrm.y, -d_src});
                    const double back_err = reprojection_error_px(ref.ext, ref.K, Xw_s, {static_cast<double>(x), static_cast<double>(y)});
                    if (back_err <= opts.reproj_consistency_px) {
                        ++consistent;
                    }
                }

                if (consistent < req_views) continue;

                const VoxelKey key{
                    static_cast<std::int64_t>(std::floor(Xw.x * inv_voxel)),
                    static_cast<std::int64_t>(std::floor(Xw.y * inv_voxel)),
                    static_cast<std::int64_t>(std::floor(Xw.z * inv_voxel)),
                    ref.island_id
                };
                auto& acc = voxels[key];
                const glm::dvec3 to_cam = glm::normalize(ref.center - Xw);
                const float view_cos = static_cast<float>(std::clamp(glm::dot(Nw, to_cam), 0.25, 1.0));
                float w = sc * (1.0f + 0.25f * static_cast<float>(consistent)) * ref.sharpness_weight * view_cos;
                // Reflection compensation: suppress bright specular glare outliers on Reflective pixels
                if (cls == SemanticClass::Reflective && acc.weight_sum > 1e-4f) {
                    const glm::vec3 cur_rgb = acc.col_sum / acc.weight_sum;
                    const float cur_lum = 0.299f * cur_rgb.r + 0.587f * cur_rgb.g + 0.114f * cur_rgb.b;
                    const float new_lum = 0.299f * ref.rgb[idx].r + 0.587f * ref.rgb[idx].g + 0.114f * ref.rgb[idx].b;
                    if (new_lum > cur_lum + 0.15f) w *= 0.30f;
                }
                acc.pos_sum += Xw * static_cast<double>(w);
                acc.norm_sum += Nw * static_cast<double>(w);
                acc.col_sum += ref.rgb[idx] * w;
                acc.weight_sum += w;
                acc.count += 1;
                if (acc.count == 1 || !ref.inst_palette[ref.inst_map[idx]].empty()) {
                    acc.sem_cls = cls;
                    if (ref.inst_map[idx] != 0) {
                        acc.instance_id = ref.inst_palette[ref.inst_map[idx]];
                        acc.sem_cls = SemanticClass::Identified;
                    }
                }
            }
        }
    }

    // Collect fused dense points (require count >= 2 when many views exist to kill isolated stray specks)
    const int min_voxel_hits = (views.size() >= 6) ? 2 : 1;
    std::vector<EnvironmentPoint> out_pts;
    out_pts.reserve(std::min(voxels.size(), opts.max_output_points));
    for (const auto& [k, acc] : voxels) {
        if (acc.count < min_voxel_hits || acc.weight_sum <= 1e-6f) continue;
        EnvironmentPoint ep;
        ep.position = acc.pos_sum / static_cast<double>(acc.weight_sum);
        const double nlen = glm::length(acc.norm_sum);
        ep.normal = (nlen > 1e-6) ? glm::vec3(acc.norm_sum / nlen) : glm::vec3(0.0f, 1.0f, 0.0f);
        ep.has_normal = true;
        ep.color = glm::clamp(acc.col_sum / acc.weight_sum, glm::vec3(0.0f), glm::vec3(1.0f));
        ep.semantic_class = acc.sem_cls;
        ep.instance_id = acc.instance_id;
        ep.confidence = std::clamp(static_cast<float>(acc.count) / 6.0f, 0.35f, 1.0f);
        ep.source_group_id = group.id;
        ep.island_id = k.island_id;
        out_pts.push_back(std::move(ep));
    }

    // If too few points passed count >= 2, retry with count >= 1
    if (out_pts.size() < 200 && min_voxel_hits > 1) {
        out_pts.clear();
        for (const auto& [k, acc] : voxels) {
            if (acc.weight_sum <= 1e-6f) continue;
            EnvironmentPoint ep;
            ep.position = acc.pos_sum / static_cast<double>(acc.weight_sum);
            const double nlen = glm::length(acc.norm_sum);
            ep.normal = (nlen > 1e-6) ? glm::vec3(acc.norm_sum / nlen) : glm::vec3(0.0f, 1.0f, 0.0f);
            ep.has_normal = true;
            ep.color = glm::clamp(acc.col_sum / acc.weight_sum, glm::vec3(0.0f), glm::vec3(1.0f));
            ep.semantic_class = acc.sem_cls;
            ep.instance_id = acc.instance_id;
            ep.confidence = std::clamp(static_cast<float>(acc.count) / 4.0f, 0.30f, 1.0f);
            ep.source_group_id = group.id;
            ep.island_id = k.island_id;
            out_pts.push_back(std::move(ep));
        }
    }

    if (out_pts.size() > opts.max_output_points) {
        std::nth_element(out_pts.begin(), out_pts.begin() + static_cast<std::ptrdiff_t>(opts.max_output_points), out_pts.end(),
                         [](const EnvironmentPoint& a, const EnvironmentPoint& b) { return a.confidence > b.confidence; });
        out_pts.resize(opts.max_output_points);
    }

    res.dense_points = std::move(out_pts);
    res.views_processed = views.size();
    res.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    res.success = !res.dense_points.empty();
    if (!res.success) {
        res.error = "MVS denso no pudo fusionar puntos consistentes. Verifica que las camaras SfM tengan solapamiento.";
    } else {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "MVS denso completado: %zu puntos 3D orientados con color desde %zu vistas (voxel %.3fm, %.1fs)",
                      res.dense_points.size(), res.views_processed, voxel_size, res.elapsed_seconds);
        res.summary = buf;
        res.logs.push_back(res.summary);
    }

    report_prog(progress, 1.0f, "MVS completado", res.summary);
    return res;
}

} // namespace

MvsDenseResult MvsDenseEngine::reconstruct_dense_group(const Project& project,
                                                       std::string_view group_id,
                                                       const std::filesystem::path& project_root,
                                                       const MvsDenseOptions& opts,
                                                       const std::atomic<bool>* cancel_flag,
                                                       const SfmProgressCallback& progress) {
    MvsDenseResult res;
    res.group_id = std::string(group_id);

    const Group* grp = project.find_group(group_id);
    if (!grp || grp->kind != GroupKind::Atomic) {
        res.error = "Selecciona un grupo atomico con poses SfM calculadas.";
        return res;
    }

    // Build photo_id -> island_id lookup respecting island visibility & target_island_id filter
    std::unordered_map<std::string, std::string> photo_island;
    std::unordered_set<std::string> allowed_islands;
    for (const auto& isl : grp->environment.islands) {
        if (!isl.visible) continue;
        if (!opts.target_island_id.empty() && isl.id != opts.target_island_id) continue;
        allowed_islands.insert(isl.id);
        for (const auto& pid : isl.photo_ids) photo_island[pid] = isl.id;
    }

    std::vector<const Photo*> reg_photos;
    std::vector<std::string> reg_islands;
    for (const auto& pid : grp->photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (!ph || ph->excluded_blurry || !ph->computed_pose.has_value() || ph->file_path.empty()) continue;
        std::string iid;
        if (!grp->environment.islands.empty()) {
            auto it = photo_island.find(pid);
            if (it == photo_island.end()) continue;
            iid = it->second;
        }
        reg_photos.push_back(ph);
        reg_islands.push_back(iid);
    }

    if (reg_photos.size() < 2) {
        res.error = "Ejecuta 'Calcular SfM' primero (se necesitan al menos 2 camaras calculadas visibles).";
        return res;
    }

    report_prog(progress, 0.02f, "Cargando vistas MVS", "0 / " + std::to_string(reg_photos.size()));
    std::vector<MvsView> loaded_views(reg_photos.size());
    std::vector<bool> ok_flags(reg_photos.size(), false);
    std::atomic<std::size_t> done_cnt{0};
    std::mutex pmtx;

    parallel_for_mvs(reg_photos.size(), opts.max_threads, cancel_flag, [&](std::size_t i) {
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
                            auto oriented = orient_rgba_mvs(raw, sw, sh, exif.orientation, ow, oh);
                            stbi_image_free(raw);
                            loaded_views[i] = build_mvs_view_from_rgba(
                                oriented.data(), ow, oh, project, ph, group_id, reg_islands[i], opts.max_image_dim);
                            ok_flags[i] = (loaded_views[i].w >= 32 && loaded_views[i].h >= 32);
                        }
                    }
                }
            }
        }
        const std::size_t c = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
        if (progress && (c == reg_photos.size() || c % 4 == 0)) {
            std::lock_guard<std::mutex> lk(pmtx);
            report_prog(progress, 0.02f + 0.10f * static_cast<float>(c) / static_cast<float>(reg_photos.size()),
                        "Cargando vistas MVS", std::to_string(c) + " / " + std::to_string(reg_photos.size()));
        }
    });

    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "MVS denso cancelado.";
        return res;
    }

    std::vector<MvsView> views;
    views.reserve(reg_photos.size());
    for (std::size_t i = 0; i < reg_photos.size(); ++i) {
        if (ok_flags[i]) views.push_back(std::move(loaded_views[i]));
    }

    return run_patchmatch_mvs_core(project, *grp, views, opts, cancel_flag, progress);
}

MvsDenseResult MvsDenseEngine::reconstruct_dense_from_rgba(const Project& project,
                                                           std::string_view group_id,
                                                           const std::vector<InMemoryImageView>& images,
                                                           const MvsDenseOptions& opts,
                                                           const std::atomic<bool>* cancel_flag,
                                                           const SfmProgressCallback& progress) {
    MvsDenseResult res;
    res.group_id = std::string(group_id);
    const Group* grp = project.find_group(group_id);
    if (!grp) {
        res.error = "Grupo no encontrado.";
        return res;
    }

    std::unordered_map<std::string, std::string> photo_island;
    for (const auto& isl : grp->environment.islands) {
        for (const auto& pid : isl.photo_ids) photo_island[pid] = isl.id;
    }

    std::vector<MvsView> views;
    for (const auto& img : images) {
        const Photo* ph = project.find_photo(img.photo_id);
        if (!ph || ph->excluded_blurry || !ph->computed_pose.has_value() || !img.rgba) continue;
        const std::string iid = photo_island.count(ph->id) ? photo_island[ph->id] : std::string{};
        if (!opts.target_island_id.empty() && iid != opts.target_island_id) continue;
        MvsView v = build_mvs_view_from_rgba(img.rgba, img.width, img.height, project, *ph, group_id, iid, opts.max_image_dim);
        if (v.w >= 32 && v.h >= 32) views.push_back(std::move(v));
    }

    return run_patchmatch_mvs_core(project, *grp, views, opts, cancel_flag, progress);
}

void apply_mvs_dense_to_project(Project& project,
                                std::string_view group_id,
                                const MvsDenseResult& result) {
    Group* grp = project.find_group(group_id);
    if (!grp || !result.success) return;
    grp->environment.points = result.dense_points;
    for (const auto& isl : grp->environment.islands) {
        recompute_island_bounds(project, group_id, isl.id);
    }
    project.mark_dependents_dirty(group_id);
}

} // namespace observe::sfm
