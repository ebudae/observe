#include "observe/sfm/feature_extractor.hpp"
#include "observe/core/exif_reader.hpp"
#include "observe/core/path_utf8.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <numeric>

namespace observe::sfm {

namespace {

using namespace observe::core;

struct BriefPair {
    float x1, y1, x2, y2;
};

// Deterministic 256-bit rotated rBRIEF sampling pattern inside a circular patch of radius 12.
const std::array<BriefPair, 256>& brief_pattern() {
    static const std::array<BriefPair, 256> kPattern = []() {
        std::array<BriefPair, 256> pat{};
        std::uint32_t rng = 0x5EED2026u;
        auto next_u = [&]() -> double {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return static_cast<double>(rng) / 4294967296.0;
        };
        auto next_gauss = [&]() -> float {
            const double u1 = std::max(1e-7, next_u());
            const double u2 = next_u();
            const double g = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
            return static_cast<float>(std::clamp(g * 4.2, -11.5, 11.5));
        };
        for (std::size_t i = 0; i < 256; ++i) {
            float x1 = next_gauss(), y1 = next_gauss();
            float x2 = next_gauss(), y2 = next_gauss();
            // Ensure minimum separation for discriminative gradient comparisons
            if ((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) < 4.0f) {
                x2 = std::clamp(-x1, -11.5f, 11.5f);
                y2 = std::clamp(-y1, -11.5f, 11.5f);
            }
            pat[i] = {x1, y1, x2, y2};
        }
        return pat;
    }();
    return kPattern;
}

std::vector<float> gaussian_blur_5(const std::vector<float>& src, int w, int h) {
    static constexpr float k[5] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
    std::vector<float> tmp(static_cast<std::size_t>(w) * h, 0.0f);
    std::vector<float> dst(static_cast<std::size_t>(w) * h, 0.0f);

    for (int y = 0; y < h; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float s = 0.0f;
            for (int d = -2; d <= 2; ++d) {
                const int sx = std::clamp(x + d, 0, w - 1);
                s += src[row + static_cast<std::size_t>(sx)] * k[d + 2];
            }
            tmp[row + static_cast<std::size_t>(x)] = s;
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float s = 0.0f;
            for (int d = -2; d <= 2; ++d) {
                const int sy = std::clamp(y + d, 0, h - 1);
                s += tmp[static_cast<std::size_t>(sy) * w + static_cast<std::size_t>(x)] * k[d + 2];
            }
            dst[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] = s;
        }
    }
    return dst;
}

std::vector<float> downsample_bilinear_gray(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
    std::vector<float> dst(static_cast<std::size_t>(dw) * dh, 0.0f);
    const float sx_ratio = static_cast<float>(sw) / static_cast<float>(dw);
    const float sy_ratio = static_cast<float>(sh) / static_cast<float>(dh);

    for (int y = 0; y < dh; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * sy_ratio - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        const int y1 = std::min(y0 + 1, sh - 1);
        const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

        for (int x = 0; x < dw; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * sx_ratio - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            const int x1 = std::min(x0 + 1, sw - 1);
            const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);

            const float v00 = src[static_cast<std::size_t>(y0) * sw + x0];
            const float v10 = src[static_cast<std::size_t>(y0) * sw + x1];
            const float v01 = src[static_cast<std::size_t>(y1) * sw + x0];
            const float v11 = src[static_cast<std::size_t>(y1) * sw + x1];
            const float top = v00 + (v10 - v00) * tx;
            const float bot = v01 + (v11 - v01) * tx;
            dst[static_cast<std::size_t>(y) * dw + x] = top + (bot - top) * ty;
        }
    }
    return dst;
}

inline float sample_bilinear(const std::vector<float>& img, int w, int h, float x, float y) noexcept {
    const float cx = std::clamp(x, 0.0f, static_cast<float>(w - 1));
    const float cy = std::clamp(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = std::min(x0 + 1, w - 1);
    const int y1 = std::min(y0 + 1, h - 1);
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);
    const float v00 = img[static_cast<std::size_t>(y0) * w + x0];
    const float v10 = img[static_cast<std::size_t>(y0) * w + x1];
    const float v01 = img[static_cast<std::size_t>(y1) * w + x0];
    const float v11 = img[static_cast<std::size_t>(y1) * w + x1];
    const float top = v00 + (v10 - v00) * tx;
    const float bot = v01 + (v11 - v01) * tx;
    return top + (bot - top) * ty;
}

bool point_in_polygon_uv(const std::vector<glm::vec2>& poly, float u, float v) noexcept {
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

void query_photo_semantics_at_uv(const Project& project,
                                 const Photo& photo,
                                 std::string_view group_id,
                                 float u,
                                 float v,
                                 SemanticClass& out_cls,
                                 std::string& out_inst) {
    out_cls = project.effective_default_class(group_id);
    out_inst.clear();

    if (!photo.bitmap_mask.empty()) {
        if (const auto cls_opt = photo.bitmap_mask.class_at_uv(u, v)) {
            out_cls = *cls_opt;
        }
        out_inst = std::string(photo.bitmap_mask.instance_id_at_uv(u, v));
        return;
    }

    // Fallback: evaluate vector regions (last matching region wins)
    for (const auto& reg : photo.regions) {
        if (point_in_polygon_uv(reg.polygon_uv, u, v)) {
            out_cls = reg.semantic_class;
            out_inst = reg.instance_id;
        }
    }
}

std::vector<unsigned char> orient_rgba_buffer(const unsigned char* src, int sw, int sh, int orientation, int& ow, int& oh) {
    if (orientation == 6) {
        ow = sh; oh = sw;
        std::vector<unsigned char> rot(static_cast<std::size_t>(ow) * oh * 4);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const int rx = sh - 1 - y;
                const int ry = x;
                const std::size_t si = (static_cast<std::size_t>(y) * sw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(ry) * ow + rx) * 4;
                rot[di + 0] = src[si + 0]; rot[di + 1] = src[si + 1]; rot[di + 2] = src[si + 2]; rot[di + 3] = src[si + 3];
            }
        }
        return rot;
    }
    if (orientation == 8) {
        ow = sh; oh = sw;
        std::vector<unsigned char> rot(static_cast<std::size_t>(ow) * oh * 4);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const int rx = y;
                const int ry = sw - 1 - x;
                const std::size_t si = (static_cast<std::size_t>(y) * sw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(ry) * ow + rx) * 4;
                rot[di + 0] = src[si + 0]; rot[di + 1] = src[si + 1]; rot[di + 2] = src[si + 2]; rot[di + 3] = src[si + 3];
            }
        }
        return rot;
    }
    if (orientation == 3) {
        ow = sw; oh = sh;
        std::vector<unsigned char> rot(static_cast<std::size_t>(ow) * oh * 4);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const int rx = sw - 1 - x;
                const int ry = sh - 1 - y;
                const std::size_t si = (static_cast<std::size_t>(y) * sw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(ry) * ow + rx) * 4;
                rot[di + 0] = src[si + 0]; rot[di + 1] = src[si + 1]; rot[di + 2] = src[si + 2]; rot[di + 3] = src[si + 3];
            }
        }
        return rot;
    }
    ow = sw; oh = sh;
    return std::vector<unsigned char>(src, src + static_cast<std::size_t>(sw) * sh * 4);
}

} // namespace

ImageFeatures extract_features_from_rgba(const unsigned char* rgba,
                                         int img_w,
                                         int img_h,
                                         const Project& project,
                                         const Photo& photo,
                                         std::string_view group_id,
                                         const FeatureExtractOptions& opts) {
    ImageFeatures out;
    out.photo_id = photo.id;
    // Always use the actual oriented RGBA pixel dimensions so keypoints & intrinsics have exact 1:1 square pixels
    // even if saved project metadata had pre-EXIF-rotation width/height!
    out.orig_width = img_w;
    out.orig_height = img_h;
    if (!rgba || img_w < 32 || img_h < 32) return out;

    // Convert RGBA to float grayscale [0..255] and cap working resolution for fast, clean extraction
    std::vector<float> full_gray(static_cast<std::size_t>(img_w) * img_h);
    for (int y = 0; y < img_h; ++y) {
        for (int x = 0; x < img_w; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * img_w + x;
            full_gray[i] = 0.299f * rgba[i * 4 + 0] + 0.587f * rgba[i * 4 + 1] + 0.114f * rgba[i * 4 + 2];
        }
    }

    int base_w = img_w;
    int base_h = img_h;
    std::vector<float> base_gray;
    if (std::max(img_w, img_h) > opts.max_image_dim && opts.max_image_dim >= 128) {
        const float sc = static_cast<float>(opts.max_image_dim) / static_cast<float>(std::max(img_w, img_h));
        base_w = std::max(32, static_cast<int>(std::round(img_w * sc)));
        base_h = std::max(32, static_cast<int>(std::round(img_h * sc)));
        base_gray = downsample_bilinear_gray(full_gray, img_w, img_h, base_w, base_h);
    } else {
        base_gray = std::move(full_gray);
    }

    const int levels = std::clamp(opts.pyramid_levels, 1, 5);
    const int kBorder = 16;
    const auto& pattern = brief_pattern();
    static constexpr float kLevelWeights[5] = {0.38f, 0.25f, 0.17f, 0.12f, 0.08f};

    std::vector<float> level_gray = base_gray;
    int lw = base_w;
    int lh = base_h;
    float cur_scale = 1.0f;

    std::vector<FeatureKeypoint> all_kps;
    all_kps.reserve(static_cast<std::size_t>(opts.max_keypoints) + 64);

    for (int lvl = 0; lvl < levels; ++lvl) {
        if (lvl > 0) {
            cur_scale *= opts.pyramid_scale;
            const int nw = static_cast<int>(std::round(static_cast<float>(base_w) / cur_scale));
            const int nh = static_cast<int>(std::round(static_cast<float>(base_h) / cur_scale));
            if (nw < 48 || nh < 48) break;
            level_gray = downsample_bilinear_gray(base_gray, base_w, base_h, nw, nh);
            lw = nw;
            lh = nh;
        }

        const std::vector<float> smooth = gaussian_blur_5(level_gray, lw, lh);
        // Second Gaussian pass for ORB-style sigma ~2.0 descriptor invariance against JPEG compression & mild blur
        const std::vector<float> desc_img = gaussian_blur_5(smooth, lw, lh);

        // Compute Harris response (det(M) - 0.04 * trace(M)^2) over 3x3 structure tensor
        std::vector<float> ixx(static_cast<std::size_t>(lw) * lh, 0.0f);
        std::vector<float> iyy(static_cast<std::size_t>(lw) * lh, 0.0f);
        std::vector<float> ixy(static_cast<std::size_t>(lw) * lh, 0.0f);

        for (int y = 1; y < lh - 1; ++y) {
            const std::size_t r = static_cast<std::size_t>(y) * lw;
            for (int x = 1; x < lw - 1; ++x) {
                const float gx = 0.5f * (smooth[r + x + 1] - smooth[r + x - 1]);
                const float gy = 0.5f * (smooth[r + lw + x] - smooth[r - lw + x]);
                ixx[r + x] = gx * gx;
                iyy[r + x] = gy * gy;
                ixy[r + x] = gx * gy;
            }
        }

        const float min_harris = 220.0f / (cur_scale * cur_scale);
        std::vector<float> resp(static_cast<std::size_t>(lw) * lh, 0.0f);
        for (int y = 2; y < lh - 2; ++y) {
            for (int x = 2; x < lw - 2; ++x) {
                float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    const std::size_t rr = static_cast<std::size_t>(y + dy) * lw;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const std::size_t idx = rr + static_cast<std::size_t>(x + dx);
                        sxx += ixx[idx];
                        syy += iyy[idx];
                        sxy += ixy[idx];
                    }
                }
                const float det = sxx * syy - sxy * sxy;
                const float tr = sxx + syy;
                const float h_val = det - 0.04f * tr * tr;
                if (h_val > min_harris) {
                    resp[static_cast<std::size_t>(y) * lw + x] = h_val;
                }
            }
        }

        // Grid-distributed non-maximum suppression (16x12 tiles for wide geometric coverage)
        constexpr int kGridX = 16;
        constexpr int kGridY = 12;
        struct RawCorner {
            float x, y, r;
        };
        std::array<std::vector<RawCorner>, kGridX * kGridY> cells;

        for (int y = kBorder; y < lh - kBorder; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * lw;
            for (int x = kBorder; x < lw - kBorder; ++x) {
                const float val = resp[row + x];
                if (val <= 0.0f) continue;

                // 3x3 local maximum check
                if (val < resp[row + x - 1] || val < resp[row + x + 1] ||
                    val < resp[row - lw + x] || val < resp[row + lw + x] ||
                    val < resp[row - lw + x - 1] || val < resp[row - lw + x + 1] ||
                    val < resp[row + lw + x - 1] || val < resp[row + lw + x + 1]) {
                    continue;
                }

                // Subpixel parabolic refinement in X and Y
                float sub_x = static_cast<float>(x);
                float sub_y = static_cast<float>(y);
                const float dl = resp[row + x - 1], dr = resp[row + x + 1];
                const float du = resp[row - lw + x], dd = resp[row + lw + x];
                const float denom_x = (dl - 2.0f * val + dr);
                const float denom_y = (du - 2.0f * val + dd);
                if (std::abs(denom_x) > 1e-4f) sub_x += std::clamp(0.5f * (dl - dr) / denom_x, -0.5f, 0.5f);
                if (std::abs(denom_y) > 1e-4f) sub_y += std::clamp(0.5f * (du - dd) / denom_y, -0.5f, 0.5f);

                const int gx = std::clamp((x * kGridX) / lw, 0, kGridX - 1);
                const int gy = std::clamp((y * kGridY) / lh, 0, kGridY - 1);
                cells[static_cast<std::size_t>(gy * kGridX + gx)].push_back({sub_x, sub_y, val});
            }
        }

        // Strict per-level quota preserves coarse pyramid scales (1.0x..2.2x) for true scale invariance!
        const int lvl_budget = std::max(60, static_cast<int>(std::round(static_cast<float>(opts.max_keypoints) * kLevelWeights[lvl])));
        const int per_cell = std::max(2, (lvl_budget + kGridX * kGridY - 1) / (kGridX * kGridY));
        std::vector<FeatureKeypoint> lvl_kps;
        lvl_kps.reserve(static_cast<std::size_t>(lvl_budget) + 64);

        for (auto& cell : cells) {
            if (cell.empty()) continue;
            if (static_cast<int>(cell.size()) > per_cell) {
                std::partial_sort(cell.begin(), cell.begin() + per_cell, cell.end(),
                                  [](const RawCorner& a, const RawCorner& b) { return a.r > b.r; });
                cell.resize(static_cast<std::size_t>(per_cell));
            }

            for (const auto& c : cell) {
                const float u = c.x / static_cast<float>(lw);
                const float v = c.y / static_cast<float>(lh);

                // Rule R-05: Query semantic mask & discard excluded classes right at extraction!
                SemanticClass cls = SemanticClass::Static;
                std::string inst_id;
                query_photo_semantics_at_uv(project, photo, group_id, u, v, cls, inst_id);
                const auto pol = project.effective_policy(group_id, cls);
                if (pol.sfm_intra_group == SfmUsage::Exclude) {
                    continue;
                }

                // Compute intensity centroid orientation inside circular patch (radius 10)
                float m10 = 0.0f, m01 = 0.0f;
                const int cx = static_cast<int>(std::round(c.x));
                const int cy = static_cast<int>(std::round(c.y));
                for (int dy = -10; dy <= 10; ++dy) {
                    const int max_dx = static_cast<int>(std::sqrt(std::max(0.0f, 100.0f - static_cast<float>(dy * dy))));
                    const std::size_t rr = static_cast<std::size_t>(cy + dy) * lw;
                    for (int dx = -max_dx; dx <= max_dx; ++dx) {
                        const float intensity = desc_img[rr + static_cast<std::size_t>(cx + dx)];
                        m10 += static_cast<float>(dx) * intensity;
                        m01 += static_cast<float>(dy) * intensity;
                    }
                }
                const float angle = std::atan2(m01, m10);
                const float ca = std::cos(angle);
                const float sa = std::sin(angle);

                // Compute 256-bit rotated rBRIEF descriptor on double-smoothed pyramid level (sigma ~2.0)
                std::array<std::uint64_t, 4> desc{0, 0, 0, 0};
                for (std::size_t b = 0; b < 256; ++b) {
                    const auto& bp = pattern[b];
                    const float rx1 = c.x + (bp.x1 * ca - bp.y1 * sa);
                    const float ry1 = c.y + (bp.x1 * sa + bp.y1 * ca);
                    const float rx2 = c.x + (bp.x2 * ca - bp.y2 * sa);
                    const float ry2 = c.y + (bp.x2 * sa + bp.y2 * ca);
                    if (sample_bilinear(desc_img, lw, lh, rx1, ry1) < sample_bilinear(desc_img, lw, lh, rx2, ry2)) {
                        desc[b >> 6] |= (1ull << (b & 63u));
                    }
                }

                // Sample RGB color from original image
                const int ox = std::clamp(static_cast<int>(std::round(u * static_cast<float>(img_w - 1))), 0, img_w - 1);
                const int oy = std::clamp(static_cast<int>(std::round(v * static_cast<float>(img_h - 1))), 0, img_h - 1);
                const std::size_t ci = (static_cast<std::size_t>(oy) * img_w + ox) * 4;

                FeatureKeypoint kp;
                kp.px = {static_cast<double>(u) * static_cast<double>(out.orig_width),
                         static_cast<double>(v) * static_cast<double>(out.orig_height)};
                kp.scale = cur_scale;
                kp.angle_rad = angle;
                kp.response = c.r;
                kp.color_rgb = {rgba[ci + 0] / 255.0f, rgba[ci + 1] / 255.0f, rgba[ci + 2] / 255.0f};
                kp.semantic_class = cls;
                kp.instance_id = std::move(inst_id);
                kp.descriptor = desc;
                lvl_kps.push_back(std::move(kp));
            }
        }

        if (static_cast<int>(lvl_kps.size()) > lvl_budget) {
            std::partial_sort(lvl_kps.begin(), lvl_kps.begin() + lvl_budget, lvl_kps.end(),
                              [](const FeatureKeypoint& a, const FeatureKeypoint& b) { return a.response > b.response; });
            lvl_kps.resize(static_cast<std::size_t>(lvl_budget));
        }
        all_kps.insert(all_kps.end(),
                       std::make_move_iterator(lvl_kps.begin()),
                       std::make_move_iterator(lvl_kps.end()));
    }

    out.keypoints = std::move(all_kps);
    return out;
}

ImageFeatures extract_features_from_file(const Project& project,
                                         const Photo& photo,
                                         std::string_view group_id,
                                         const std::filesystem::path& project_root,
                                         const FeatureExtractOptions& opts) {
    ImageFeatures empty;
    empty.photo_id = photo.id;
    empty.orig_width = photo.width;
    empty.orig_height = photo.height;
    if (photo.file_path.empty()) return empty;

    std::error_code ec;
    std::filesystem::path resolved = path_from_utf8(photo.file_path);
    if (resolved.is_relative() && !project_root.empty()) {
        const auto cand = project_root / resolved;
        if (std::filesystem::exists(cand, ec) && !ec) resolved = cand;
    }
    if (!std::filesystem::exists(resolved, ec) || ec) return empty;

    std::ifstream ifs(resolved, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return empty;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 256 * 1024 * 1024) return empty;
    ifs.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) return empty;

    const ExifMetadata exif = parse_jpeg_exif_bytes(bytes.data(), bytes.size());
    int sw = 0, sh = 0, comp = 0;
    unsigned char* raw = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &sw, &sh, &comp, 4);
    if (!raw) return empty;

    int ow = sw, oh = sh;
    std::vector<unsigned char> oriented = orient_rgba_buffer(raw, sw, sh, exif.orientation, ow, oh);
    stbi_image_free(raw);

    return extract_features_from_rgba(oriented.data(), ow, oh, project, photo, group_id, opts);
}

int hamming_distance_256(const std::array<std::uint64_t, 4>& a,
                         const std::array<std::uint64_t, 4>& b) noexcept {
    return std::popcount(a[0] ^ b[0]) +
           std::popcount(a[1] ^ b[1]) +
           std::popcount(a[2] ^ b[2]) +
           std::popcount(a[3] ^ b[3]);
}

std::vector<FeatureMatch> match_image_features(const ImageFeatures& fa,
                                               const ImageFeatures& fb,
                                               const Project& project,
                                               const Photo& photo_a,
                                               const Photo& photo_b,
                                               std::string_view group_id,
                                               bool prior_consistent,
                                               double ratio_thresh,
                                               int max_hamming) {
    std::vector<FeatureMatch> matches;
    const std::size_t na = fa.keypoints.size();
    const std::size_t nb = fb.keypoints.size();
    if (na < 8 || nb < 8) return matches;

    // Build effective policy matrix for this group
    SemanticPolicyMatrix group_matrix = project.policy_matrix;
    if (const Group* g = project.find_group(group_id)) {
        for (const auto& [cls, pol] : g->policy_overrides) {
            group_matrix.set_policy(cls, pol);
        }
    }

    // Forward pass A -> B with Lowe's ratio test
    std::vector<int> best_b_for_a(na, -1);
    std::vector<int> best_dist_for_a(na, 257);
    std::vector<double> best_weight_for_a(na, 1.0);

    for (std::size_t i = 0; i < na; ++i) {
        const auto& ka = fa.keypoints[i];
        int d1 = 257, d2 = 257;
        int idx1 = -1;
        double w1 = 1.0;

        for (std::size_t j = 0; j < nb; ++j) {
            const auto& kb = fb.keypoints[j];
            // Fast InstanceId conflict pre-check before Hamming
            if (!ka.instance_id.empty() && !kb.instance_id.empty() && ka.instance_id != kb.instance_id) {
                continue;
            }
            const int d = hamming_distance_256(ka.descriptor, kb.descriptor);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                idx1 = static_cast<int>(j);
            } else if (d < d2) {
                d2 = d;
            }
        }

        if (idx1 >= 0 && d1 <= max_hamming && static_cast<double>(d1) <= ratio_thresh * static_cast<double>(d2)) {
            const auto& kb = fb.keypoints[static_cast<std::size_t>(idx1)];
            FeatureCorrespondenceCandidate cand;
            cand.photo_a_id = photo_a.id;
            cand.photo_b_id = photo_b.id;
            cand.session_a = photo_a.capture_session_id;
            cand.session_b = photo_b.capture_session_id;
            cand.class_a = ka.semantic_class;
            cand.class_b = kb.semantic_class;
            cand.instance_id_a = ka.instance_id;
            cand.instance_id_b = kb.instance_id;
            cand.prior_consistent = prior_consistent;

            const MatchDecision dec = evaluate_correspondence(group_matrix, cand, MatchContext::IntraGroup);
            if (dec.allowed && dec.weight > 0.0) {
                best_b_for_a[i] = idx1;
                best_dist_for_a[i] = d1;
                best_weight_for_a[i] = dec.weight;
                w1 = dec.weight;
                (void)w1;
            }
        }
    }

    // Mutual cross-check B -> A (keeps only symmetric best matches -> huge outlier reduction!)
    std::vector<int> best_a_for_b(nb, -1);
    std::vector<int> best_dist_for_b(nb, 257);
    for (std::size_t i = 0; i < na; ++i) {
        const int j = best_b_for_a[i];
        if (j < 0) continue;
        if (best_dist_for_a[i] < best_dist_for_b[static_cast<std::size_t>(j)]) {
            best_dist_for_b[static_cast<std::size_t>(j)] = best_dist_for_a[i];
            best_a_for_b[static_cast<std::size_t>(j)] = static_cast<int>(i);
        }
    }

    matches.reserve(std::min(na, nb) / 2);
    for (std::size_t j = 0; j < nb; ++j) {
        const int i = best_a_for_b[j];
        if (i < 0) continue;
        // Verify reciprocal nearest neighbor in B -> A
        const auto& kb = fb.keypoints[j];
        const int target_d = best_dist_for_b[j];
        bool is_best_reverse = true;
        for (std::size_t ii = 0; ii < na; ++ii) {
            if (static_cast<int>(ii) == i) continue;
            if (hamming_distance_256(fa.keypoints[ii].descriptor, kb.descriptor) < target_d) {
                is_best_reverse = false;
                break;
            }
        }
        if (is_best_reverse) {
            matches.push_back({
                static_cast<std::uint32_t>(i),
                static_cast<std::uint32_t>(j),
                target_d,
                best_weight_for_a[static_cast<std::size_t>(i)]
            });
        }
    }

    return matches;
}

} // namespace observe::sfm
