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
    int t = req > 0 ? req : std::clamp(hw, 1, 16);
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
    bool has_roi_depth = false;
    float roi_dmin = 0.05f;
    float roi_dmax = 10.0f;

    std::vector<float> gray;
    std::vector<glm::vec3> rgb;
    std::vector<std::uint8_t> valid_mask; // 1 = allowed in mesh (Rule R-05), 0 = excluded
    std::vector<SemanticClass> sem_map;
    std::vector<std::string> inst_palette;
    std::vector<std::uint16_t> inst_map;

    std::vector<std::size_t> src_views;
    std::vector<std::size_t> fusion_views;

    // Estimated per-pixel depth, front-facing camera-space normal (nz > 0), ZNCC score [-1..1]
    std::vector<float> depth;
    std::vector<glm::vec3> normal;
    std::vector<float> score;
    std::vector<float> tex_std; // Local bilateral patch luminance std-dev (gray levels 0..255)
    // Separate calibrated monocular AI depth hole-fill buffers (keeps classical MVS 100% untouched — Rule R-03!)
    std::vector<float> ai_depth;
    std::vector<glm::vec3> ai_normal;
    std::vector<float> ai_score;
};

inline float sample_gray_bilinear_unchecked(const float* __restrict gray, int w, float x, float y) noexcept {
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);
    const std::size_t r0 = static_cast<std::size_t>(y0) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x0);
    const std::size_t r1 = r0 + static_cast<std::size_t>(w);
    const float g00 = gray[r0];
    const float g10 = gray[r0 + 1];
    const float g01 = gray[r1];
    const float g11 = gray[r1 + 1];
    const float top = g00 + (g10 - g00) * tx;
    const float bot = g01 + (g11 - g01) * tx;
    return top + (bot - top) * ty;
}

inline float sample_gray_bilinear(const MvsView& v, float x, float y) noexcept {
    const float cx = std::clamp(x, 0.0f, static_cast<float>(v.w - 2) + 0.999f);
    const float cy = std::clamp(y, 0.0f, static_cast<float>(v.h - 2) + 0.999f);
    return sample_gray_bilinear_unchecked(v.gray.data(), v.w, cx, cy);
}

inline glm::vec3 sample_rgba_bilinear(const unsigned char* rgba, int img_w, int img_h, float fx, float fy) noexcept {
    const float cx = std::clamp(fx, 0.0f, static_cast<float>(img_w - 1));
    const float cy = std::clamp(fy, 0.0f, static_cast<float>(img_h - 1));
    const int x0 = std::clamp(static_cast<int>(cx), 0, img_w - 1);
    const int x1 = std::min(x0 + 1, img_w - 1);
    const float tx = cx - static_cast<float>(x0);
    const int y0 = std::clamp(static_cast<int>(cy), 0, img_h - 1);
    const int y1 = std::min(y0 + 1, img_h - 1);
    const float ty = cy - static_cast<float>(y0);

    auto fetch = [&](int px, int py) -> glm::vec3 {
        const std::size_t idx = (static_cast<std::size_t>(py) * img_w + px) * 4;
        return {rgba[idx + 0] / 255.0f, rgba[idx + 1] / 255.0f, rgba[idx + 2] / 255.0f};
    };
    const glm::vec3 c00 = fetch(x0, y0), c10 = fetch(x1, y0);
    const glm::vec3 c01 = fetch(x0, y1), c11 = fetch(x1, y1);
    return glm::mix(glm::mix(c00, c10, tx), glm::mix(c01, c11, tx), ty);
}

// Adaptive Low-Light Shadow Lift + 8x8 Tile CLAHE applied ONLY to MVS matching luminance (`view.gray`),
// never touching original RGB color (`view.rgb`). Auto-skips well-lit daylight frames.
void enhance_mvs_low_light_gray(std::vector<float>& gray, int w, int h) {
    const std::size_t n = gray.size();
    if (w < 32 || h < 32 || n != static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) return;

    std::array<std::uint32_t, 256> hist{};
    double sum = 0.0;
    for (float v : gray) {
        const int b = std::clamp(static_cast<int>(v + 0.5f), 0, 255);
        ++hist[static_cast<std::size_t>(b)];
        sum += static_cast<double>(b);
    }
    const float mean = static_cast<float>(sum / static_cast<double>(n));
    std::uint32_t acc = 0;
    int p25 = 0;
    const std::uint32_t q25 = static_cast<std::uint32_t>(n / 4u);
    for (int b = 0; b < 256; ++b) {
        acc += hist[static_cast<std::size_t>(b)];
        if (acc >= q25) {
            p25 = b;
            break;
        }
    }
    if (mean >= 95.0f && p25 >= 35) return;

    const float dark_factor = std::clamp((95.0f - mean) / 60.0f, 0.0f, 1.0f);
    const float shadow_factor = std::clamp((35.0f - static_cast<float>(p25)) / 30.0f, 0.0f, 1.0f);
    const float strength = std::clamp(std::max(dark_factor, 0.75f * shadow_factor), 0.25f, 0.90f);
    const float gamma = 1.0f - 0.34f * strength;

    std::vector<std::uint8_t> lifted(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = std::clamp(gray[i], 0.0f, 255.0f);
        if (v <= 5.0f) {
            lifted[i] = static_cast<std::uint8_t>(v);
        } else {
            const float norm = (v - 5.0f) / 250.0f;
            const float lv = 5.0f + 250.0f * std::pow(norm, gamma);
            lifted[i] = static_cast<std::uint8_t>(std::clamp(lv + 0.5f, 0.0f, 255.0f));
        }
    }

    constexpr int kTiles = 8;
    constexpr int kBins = 64;
    std::array<std::array<float, kBins>, kTiles * kTiles> tile_cdf{};
    for (int ty = 0; ty < kTiles; ++ty) {
        const int y0 = (ty * h) / kTiles;
        const int y1 = ((ty + 1) * h) / kTiles;
        for (int tx = 0; tx < kTiles; ++tx) {
            const int x0 = (tx * w) / kTiles;
            const int x1 = ((tx + 1) * w) / kTiles;
            std::array<int, kBins> th{};
            int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
                for (int x = x0; x < x1; ++x) {
                    ++th[static_cast<std::size_t>(lifted[row + static_cast<std::size_t>(x)] >> 2)];
                    ++cnt;
                }
            }
            if (cnt <= 0) continue;
            const int clip = std::max(1, static_cast<int>(std::round(2.0 * static_cast<double>(cnt) / static_cast<double>(kBins))));
            int excess = 0;
            for (int b = 0; b < kBins; ++b) {
                if (th[static_cast<std::size_t>(b)] > clip) {
                    excess += th[static_cast<std::size_t>(b)] - clip;
                    th[static_cast<std::size_t>(b)] = clip;
                }
            }
            const int add_all = excess / kBins;
            const int rem = excess - add_all * kBins;
            for (int b = 0; b < kBins; ++b) th[static_cast<std::size_t>(b)] += add_all + (b < rem ? 1 : 0);
            auto& cdf = tile_cdf[static_cast<std::size_t>(ty * kTiles + tx)];
            int run = 0;
            const float scale = 255.0f / static_cast<float>(cnt);
            for (int b = 0; b < kBins; ++b) {
                run += th[static_cast<std::size_t>(b)];
                cdf[static_cast<std::size_t>(b)] = static_cast<float>(run) * scale;
            }
        }
    }

    const float tile_w = static_cast<float>(w) / static_cast<float>(kTiles);
    const float tile_h = static_cast<float>(h) / static_cast<float>(kTiles);
    for (int y = 0; y < h; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) / tile_h - 0.5f;
        const int ty0 = std::clamp(static_cast<int>(std::floor(fy)), 0, kTiles - 1);
        const int ty1 = std::min(kTiles - 1, ty0 + 1);
        const float wy = std::clamp(fy - static_cast<float>(ty0), 0.0f, 1.0f);
        const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        for (int x = 0; x < w; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) / tile_w - 0.5f;
            const int tx0 = std::clamp(static_cast<int>(std::floor(fx)), 0, kTiles - 1);
            const int tx1 = std::min(kTiles - 1, tx0 + 1);
            const float wx = std::clamp(fx - static_cast<float>(tx0), 0.0f, 1.0f);
            const std::size_t idx = row + static_cast<std::size_t>(x);
            const std::size_t bin = static_cast<std::size_t>(lifted[idx] >> 2);
            const float c00 = tile_cdf[static_cast<std::size_t>(ty0 * kTiles + tx0)][bin];
            const float c10 = tile_cdf[static_cast<std::size_t>(ty0 * kTiles + tx1)][bin];
            const float c01 = tile_cdf[static_cast<std::size_t>(ty1 * kTiles + tx0)][bin];
            const float c11 = tile_cdf[static_cast<std::size_t>(ty1 * kTiles + tx1)][bin];
            const float eq = (c00 * (1.0f - wx) + c10 * wx) * (1.0f - wy) +
                             (c01 * (1.0f - wx) + c11 * wx) * wy;
            const float raw_l = static_cast<float>(lifted[idx]);
            const float noise_gate = std::clamp((gray[idx] - 6.0f) / 16.0f, 0.0f, 1.0f);
            const float blend = strength * 0.65f * noise_gate;
            gray[idx] = std::clamp(raw_l * (1.0f - blend) + eq * blend, 0.0f, 255.0f);
        }
    }
}

struct RoiScreenCrop {
    bool visible = false;
    int x0 = 0;
    int y0 = 0;
    int w = 0;
    int h = 0;
    float d_min = 0.05f;
    float d_max = 10.0f;
};

RoiScreenCrop compute_roi_screen_crop(const Extrinsics& ext,
                                      const IntrinsicsMatrix& K_rect,
                                      int full_w,
                                      int full_h,
                                      const glm::dvec3& roi_min_in,
                                      const glm::dvec3& roi_max_in,
                                      int pad_px) noexcept {
    RoiScreenCrop out;
    const glm::dvec3 rmin = glm::min(roi_min_in, roi_max_in);
    const glm::dvec3 rmax = glm::max(roi_min_in, roi_max_in);
    const glm::dvec3 span = glm::max(rmax - rmin, glm::dvec3(0.05));
    const glm::dvec3 pad = span * 0.06;
    const glm::dvec3 bmin = rmin - pad;
    const glm::dvec3 bmax = rmax + pad;

    glm::dvec3 c[8];
    for (int i = 0; i < 8; ++i) {
        const glm::dvec3 p(
            (i & 1) ? bmax.x : bmin.x,
            (i & 2) ? bmax.y : bmin.y,
            (i & 4) ? bmax.z : bmin.z);
        c[i] = ext.world_to_cam(p);
    }

    const glm::dvec3 cam_c = ext.camera_center();
    const bool cam_inside = (cam_c.x >= bmin.x && cam_c.x <= bmax.x &&
                             cam_c.y >= bmin.y && cam_c.y <= bmax.y &&
                             cam_c.z >= bmin.z && cam_c.z <= bmax.z);

    constexpr double kNearZ = -0.05;
    double u_min = 1e30, v_min = 1e30, u_max = -1e30, v_max = -1e30;
    double z_min = 1e30, z_max = 0.0;
    int vis_pts = 0;

    auto accum_cam_pt = [&](const glm::dvec3& pc) noexcept {
        if (pc.z > kNearZ) return;
        const double z = -pc.z;
        const glm::dvec2 px = K_rect.project_cam(pc);
        if (!std::isfinite(px.x) || !std::isfinite(px.y)) return;
        u_min = std::min(u_min, px.x);
        u_max = std::max(u_max, px.x);
        v_min = std::min(v_min, px.y);
        v_max = std::max(v_max, px.y);
        z_min = std::min(z_min, z);
        z_max = std::max(z_max, z);
        ++vis_pts;
    };

    static constexpr int kEdges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},
        {0, 2}, {1, 3}, {4, 6}, {5, 7},
        {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };
    for (int i = 0; i < 8; ++i) accum_cam_pt(c[i]);
    for (int e = 0; e < 12; ++e) {
        const glm::dvec3& a = c[kEdges[e][0]];
        const glm::dvec3& b = c[kEdges[e][1]];
        const bool a_in = (a.z <= kNearZ);
        const bool b_in = (b.z <= kNearZ);
        if (a_in != b_in) {
            const double t = (kNearZ - a.z) / (b.z - a.z);
            accum_cam_pt(a + t * (b - a));
        }
    }

    if (vis_pts == 0) return out;
    if (cam_inside) {
        out.visible = true;
        out.x0 = 0;
        out.y0 = 0;
        out.w = full_w;
        out.h = full_h;
        out.d_min = 0.05f;
        out.d_max = static_cast<float>(std::max(0.25, z_max));
        return out;
    }

    const int x0 = std::clamp(static_cast<int>(std::floor(u_min)) - pad_px, 0, full_w);
    const int y0 = std::clamp(static_cast<int>(std::floor(v_min)) - pad_px, 0, full_h);
    const int x1 = std::clamp(static_cast<int>(std::ceil(u_max)) + pad_px, 0, full_w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(v_max)) + pad_px, 0, full_h);
    const int cw = x1 - x0;
    const int ch = y1 - y0;
    if (cw < 32 || ch < 32) return out;

    out.visible = true;
    out.x0 = x0;
    out.y0 = y0;
    out.w = cw;
    out.h = ch;
    out.d_min = static_cast<float>(std::max(0.05, z_min));
    out.d_max = static_cast<float>(std::max(static_cast<double>(out.d_min) + 0.08, z_max));
    return out;
}

MvsView build_mvs_view_from_rgba(const unsigned char* rgba,
                                 int img_w,
                                 int img_h,
                                 const Project& project,
                                 const Photo& photo,
                                 std::string_view group_id,
                                 const std::string& island_id,
                                 int max_dim,
                                 const MvsDenseOptions* roi_opts = nullptr) {
    MvsView view;
    view.photo_id = photo.id;
    view.island_id = island_id;
    if (!rgba || img_w < 16 || img_h < 16 || !photo.computed_pose.has_value()) return view;

    const int max_side = std::max(img_w, img_h);
    const float sc = (max_side > max_dim && max_dim >= 64) ? (static_cast<float>(max_dim) / static_cast<float>(max_side)) : 1.0f;
    const int full_w = std::max(32, static_cast<int>(std::round(static_cast<float>(img_w) * sc)));
    const int full_h = std::max(32, static_cast<int>(std::round(static_cast<float>(img_h) * sc)));

    view.ext = camera_pose_to_extrinsics(*photo.computed_pose);
    view.center = view.ext.camera_center();
    view.forward = glm::normalize(glm::transpose(view.ext.R) * glm::dvec3(0.0, 0.0, -1.0));

    const IntrinsicsMatrix K_orig = resolve_photo_intrinsics(project, photo, img_w, img_h);
    const double sx = static_cast<double>(full_w) / static_cast<double>(img_w);
    const double sy = static_cast<double>(full_h) / static_cast<double>(img_h);
    // Output view is 100% distortion-free rectilinear pinhole (k1=0, k2=0) for exact epipolar PatchMatch!
    const IntrinsicsMatrix K_full = {K_orig.fx * sx, K_orig.fy * sy, K_orig.cx * sx, K_orig.cy * sy, 0.0, 0.0};

    // Observe 1.4 Optical Virtual Crop (shifted principal point cx/cy):
    // Focuses 100% of full native working resolution onto the 3D ROI Focus Box with exact pinhole geometry!
    int crop_x0 = 0;
    int crop_y0 = 0;
    view.w = full_w;
    view.h = full_h;
    view.K = K_full;
    if (roi_opts && roi_opts->use_roi_box) {
        const RoiScreenCrop rc = compute_roi_screen_crop(
            view.ext, K_full, full_w, full_h, roi_opts->roi_min, roi_opts->roi_max, 18);
        if (!rc.visible) {
            view.w = 0;
            view.h = 0;
            return view;
        }
        crop_x0 = rc.x0;
        crop_y0 = rc.y0;
        view.w = rc.w;
        view.h = rc.h;
        view.K.cx = K_full.cx - static_cast<double>(crop_x0);
        view.K.cy = K_full.cy - static_cast<double>(crop_y0);
        view.has_roi_depth = true;
        view.roi_dmin = rc.d_min;
        view.roi_dmax = rc.d_max;
    }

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

    const float inv_sx = static_cast<float>(img_w) / static_cast<float>(full_w);
    const float inv_sy = static_cast<float>(img_h) / static_cast<float>(full_h);

    for (int y = 0; y < view.h; ++y) {
        const int fy_full = y + crop_y0;
        const float fy_lin = std::clamp((static_cast<float>(fy_full) + 0.5f) * inv_sy - 0.5f, 0.0f, static_cast<float>(img_h - 1));
        const float v_lin = (static_cast<float>(fy_full) + 0.5f) / static_cast<float>(full_h);

        for (int x = 0; x < view.w; ++x) {
            const int fx_full = x + crop_x0;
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
                fx = std::clamp((static_cast<float>(fx_full) + 0.5f) * inv_sx - 0.5f, 0.0f, static_cast<float>(img_w - 1));
                u_uv = (static_cast<float>(fx_full) + 0.5f) / static_cast<float>(full_w);
            }

            glm::vec3 col(0.0f);
            if (inv_sx > 1.25f || inv_sy > 1.25f) {
                // Anti-aliased box/area pre-filtered sampling eliminates Moire noise when shrinking 12MP+ phone photos!
                const int taps = (std::max(inv_sx, inv_sy) > 3.2f) ? 3 : 2;
                const float hx = 0.36f * inv_sx;
                const float hy = 0.36f * inv_sy;
                if (taps == 2) {
                    col = 0.25f * (sample_rgba_bilinear(rgba, img_w, img_h, fx - hx * 0.65f, fy - hy * 0.65f) +
                                   sample_rgba_bilinear(rgba, img_w, img_h, fx + hx * 0.65f, fy - hy * 0.65f) +
                                   sample_rgba_bilinear(rgba, img_w, img_h, fx - hx * 0.65f, fy + hy * 0.65f) +
                                   sample_rgba_bilinear(rgba, img_w, img_h, fx + hx * 0.65f, fy + hy * 0.65f));
                } else {
                    static constexpr float kOff[3] = {-0.85f, 0.0f, 0.85f};
                    for (int ty_i = 0; ty_i < 3; ++ty_i) {
                        for (int tx_i = 0; tx_i < 3; ++tx_i) {
                            col += sample_rgba_bilinear(rgba, img_w, img_h, fx + kOff[tx_i] * hx, fy + kOff[ty_i] * hy);
                        }
                    }
                    col *= (1.0f / 9.0f);
                }
            } else {
                col = sample_rgba_bilinear(rgba, img_w, img_h, fx, fy);
            }

            view.rgb[oi] = col;
            view.gray[oi] = (0.299f * col.r + 0.587f * col.g + 0.114f * col.b) * 255.0f;

            SemanticClass cls = def_cls;
            std::string iid;
            bool allow_mesh = cls_allowed[static_cast<std::size_t>(def_cls)];
            if (!photo.bitmap_mask.empty()) {
                const LayerBits lbits = photo.bitmap_mask.layer_bits_at_uv(u_uv, v_uv);
                if (lbits != 0) {
                    const SemanticClassPolicy pol = project.effective_policy_for_bits(group_id, lbits);
                    allow_mesh = pol.include_in_mesh;
                    if (pol.environment_role == EnvironmentRole::GroundPlane) {
                        cls = SemanticClass::Ground;
                    } else if (auto co = photo.bitmap_mask.class_at_uv(u_uv, v_uv)) {
                        cls = *co;
                    }
                }
                iid = std::string(photo.bitmap_mask.instance_id_at_uv(u_uv, v_uv));
            } else if (!photo.regions.empty()) {
                LayerBits rbits = 0;
                for (const auto& reg : photo.regions) {
                    if (point_in_poly_uv(reg.polygon_uv, u_uv, v_uv)) {
                        cls = reg.semantic_class;
                        if (is_modifier_class(reg.semantic_class)) rbits |= semantic_class_bit(reg.semantic_class);
                        else rbits = (rbits & ~kBaseClassBitMask) | semantic_class_bit(reg.semantic_class);
                        if (!reg.instance_id.empty()) iid = reg.instance_id;
                    }
                }
                if (rbits != 0) {
                    const SemanticClassPolicy pol = project.effective_policy_for_bits(group_id, rbits);
                    allow_mesh = pol.include_in_mesh;
                    if (pol.environment_role == EnvironmentRole::GroundPlane) cls = SemanticClass::Ground;
                }
            }
            view.sem_map[oi] = cls;
            view.valid_mask[oi] = allow_mesh ? 1 : 0;
            if (!iid.empty()) view.inst_map[oi] = intern_inst(iid);
        }
    }

    // Automatic top-border sky-region rejection (honors Rule R-03 & R-05):
    // When Sky policy excludes sky from mesh and the user did not manually paint Sky on this photo,
    // flood-fill smooth bright overcast / clear blue sky strictly connected to y == 0 in the upper 62%
    // and dilate by 2 working pixels to eliminate bright sky-bleed halos along rooflines & spires.
    const bool sky_excluded_policy = !cls_allowed[static_cast<std::size_t>(SemanticClass::Sky)];
    const bool user_painted_sky = (photo.mask_class_bitmask & (1u << static_cast<std::uint32_t>(SemanticClass::Sky))) != 0u;
    if (sky_excluded_policy && !user_painted_sky && crop_y0 == 0 && view.w >= 64 && view.h >= 64) {
        const int vw = view.w;
        const int vh = view.h;
        const int y_lim = static_cast<int>(static_cast<float>(vh) * 0.50f);

        auto is_sky_pixel = [&](int x, int y, bool seed) noexcept -> bool {
            const std::size_t idx = static_cast<std::size_t>(y) * vw + x;
            const glm::vec3& c = view.rgb[idx];
            const float mx = std::max({c.r, c.g, c.b});
            const float mn = std::min({c.r, c.g, c.b});
            const float lum = 0.299f * c.r + 0.587f * c.g + 0.114f * c.b;
            // Strictly classify unmistakable outdoor sky (never indoor white walls, ceilings, or white objects!):
            // Overcast outdoor sky must be near-clipped bright neutral white (>=0.96 seed, >=0.93 flood).
            const bool overcast = seed ? (mn >= 0.96f && mx >= 0.98f && (mx - mn) <= 0.05f)
                                       : (mn >= 0.93f && (mx - mn) <= 0.08f);
            const bool clear_blue = seed ? (c.b >= 0.62f && (c.b - c.r) >= 0.10f && lum >= 0.55f)
                                         : (c.b >= 0.54f && (c.b - c.r) >= 0.07f && lum >= 0.48f);
            if (!overcast && !clear_blue) return false;
            // Local smoothness check (real sky has very low local intensity gradient vs bright textured walls)
            if (x > 0 && x + 1 < vw && y > 0 && y + 1 < vh) {
                const float gx = std::abs(view.gray[idx + 1] - view.gray[idx - 1]);
                const float gy = std::abs(view.gray[idx + vw] - view.gray[idx - vw]);
                if (gx + gy > (seed ? 12.0f : 20.0f)) return false;
            }
            return true;
        };

        std::vector<std::uint8_t> sky_vis(static_cast<std::size_t>(vw) * vh, 0);
        std::vector<int> q;
        q.reserve(static_cast<std::size_t>(vw) * y_lim / 2);
        for (int x = 0; x < vw; ++x) {
            if (is_sky_pixel(x, 0, true)) {
                sky_vis[static_cast<std::size_t>(x)] = 1;
                q.push_back(x);
            }
        }
        std::size_t head = 0;
        while (head < q.size()) {
            const int cur = q[head++];
            const int cx_p = cur % vw;
            const int cy_p = cur / vw;
            const glm::vec3& c0 = view.rgb[static_cast<std::size_t>(cur)];
            static constexpr int kDx[4] = {-1, 1, 0, 0};
            static constexpr int kDy[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                const int nx = cx_p + kDx[d];
                const int ny = cy_p + kDy[d];
                if (nx < 0 || nx >= vw || ny < 0 || ny >= y_lim) continue;
                const std::size_t ni = static_cast<std::size_t>(ny) * vw + nx;
                if (sky_vis[ni]) continue;
                if (!is_sky_pixel(nx, ny, false)) continue;
                const glm::vec3& c1 = view.rgb[ni];
                const float dc = std::abs(c1.r - c0.r) + std::abs(c1.g - c0.g) + std::abs(c1.b - c0.b);
                if (dc > 0.22f) continue;
                sky_vis[ni] = 1;
                q.push_back(static_cast<int>(ni));
            }
        }

        // Only apply when detected top-connected sky covers >= 3% of the frame (avoids small indoor ceiling lights)
        const std::size_t min_sky_pixels = static_cast<std::size_t>(vw) * vh * 3u / 100u;
        if (q.size() >= min_sky_pixels) {
            // Dilate sky mask by 2 working pixels to trim bright silhouette fringes right at rooflines
            std::vector<std::uint8_t> sky_dil = sky_vis;
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<std::uint8_t> nxt = sky_dil;
                for (int y = 0; y < std::min(vh, y_lim + 3); ++y) {
                    const std::size_t row = static_cast<std::size_t>(y) * vw;
                    for (int x = 0; x < vw; ++x) {
                        if (sky_dil[row + x]) continue;
                        if ((x > 0 && sky_dil[row + x - 1]) || (x + 1 < vw && sky_dil[row + x + 1]) ||
                            (y > 0 && sky_dil[row - vw + x]) || (y + 1 < vh && sky_dil[row + vw + x])) {
                            nxt[row + x] = 1;
                        }
                    }
                }
                sky_dil.swap(nxt);
            }
            for (std::size_t i = 0; i < sky_dil.size(); ++i) {
                if (sky_dil[i]) {
                    view.sem_map[i] = SemanticClass::Sky;
                    view.valid_mask[i] = 0;
                }
            }
        }
    }

    // Rescue PatchMatch ZNCC matching in low-light / dark interiors (original `view.rgb` stays untouched!)
    enhance_mvs_low_light_gray(view.gray, view.w, view.h);

    return view;
}

struct RelCamTransform {
    glm::mat3 R_rel{1.0f};
    glm::vec3 t_rel{0.0f};
    float fx = 1.0f, fy = 1.0f, cx = 0.0f, cy = 0.0f;
    int w = 0, h = 0;
};

// Precomputed bilateral-weighted, mean-centered reference patch (zero float cancellation, ignores masked pixels).
struct RefPatch {
    static constexpr int kMaxPix = 49;
    float rw[kMaxPix]{};
    float rw_dr[kMaxPix]{};
    float dx[kMaxPix]{};
    float dy[kMaxPix]{};
    int n_pix = 0;
    float half_span = 2.0f;
    float std_dev = 0.0f;
    bool valid = false;
};

void build_ref_patch(const MvsView& ref, int x, int y, int patch_rad, int stride, RefPatch& rp) noexcept {
    rp.valid = false;
    rp.n_pix = 0;
    rp.std_dev = 0.0f;
    rp.half_span = static_cast<float>(patch_rad * stride);

    const float center_val = ref.gray[static_cast<std::size_t>(y) * ref.w + x];
    float vals[RefPatch::kMaxPix];
    float wsum = 0.0f;
    const int total_taps = (2 * patch_rad + 1) * (2 * patch_rad + 1);

    for (int iy = -patch_rad; iy <= patch_rad; ++iy) {
        const int dy = iy * stride;
        const int py = y + dy;
        const std::size_t row = static_cast<std::size_t>(py) * ref.w;
        for (int ix = -patch_rad; ix <= patch_rad; ++ix) {
            const int dx = ix * stride;
            const int px = x + dx;
            const std::size_t pidx = row + static_cast<std::size_t>(px);
            if (!ref.valid_mask[pidx]) continue;

            const float val = ref.gray[pidx];
            const float diff = std::abs(val - center_val);
            // Bilateral intensity + spatial weight preserves sharp silhouettes & ignores masked regions
            const float w = std::exp(-diff * 0.045f - 0.07f * static_cast<float>(ix * ix + iy * iy));
            const int k = rp.n_pix++;
            vals[k] = val;
            rp.rw[k] = w;
            rp.dx[k] = static_cast<float>(dx);
            rp.dy[k] = static_cast<float>(dy);
            wsum += w;
        }
    }

    if (rp.n_pix < std::max(7, (total_taps * 6) / 10) || wsum <= 1e-6f) return;

    const float inv_wsum = 1.0f / wsum;
    float mean_r = 0.0f;
    for (int k = 0; k < rp.n_pix; ++k) {
        rp.rw[k] *= inv_wsum;
        mean_r += rp.rw[k] * vals[k];
    }

    // Mean-centered variance completely eliminates catastrophic float cancellation on bright walls!
    float var_r = 0.0f;
    for (int k = 0; k < rp.n_pix; ++k) {
        const float dr = vals[k] - mean_r;
        var_r += rp.rw[k] * dr * dr;
    }
    rp.std_dev = (var_r > 0.0f) ? std::sqrt(var_r) : 0.0f;
    // Reject pure sensor/JPEG noise on blank flat white walls & paper (sigma < 0.90 gray levels);
    // ACMP Planar Prior + Depth V2 reconstruct flat blank interiors cleanly without ZNCC craters!
    if (var_r < 0.81f) return;

    const float inv_std_r = 1.0f / rp.std_dev;
    for (int k = 0; k < rp.n_pix; ++k) {
        rp.rw_dr[k] = rp.rw[k] * (vals[k] - mean_r) * inv_std_r;
    }
    rp.valid = true;
}

// Fast exact 3x3 planar homography multi-view bilateral ZNCC with 4-corner frustum early-out,
// exact +0.5 pixel-center convention, and single-view OOB penalty.
float eval_plane_zncc(const MvsView& ref,
                      const RefPatch& rp,
                      const std::vector<const MvsView*>& srcs,
                      const std::vector<RelCamTransform>& rels,
                      int x,
                      int y,
                      float depth,
                      const glm::vec3& n_cam) noexcept {
    if (!rp.valid || depth < ref.d_min || depth > ref.d_max) return -1.0f;

    const float inv_fx = 1.0f / static_cast<float>(ref.K.fx);
    const float inv_fy = 1.0f / static_cast<float>(ref.K.fy);
    const float cx = static_cast<float>(ref.K.cx);
    const float cy = static_cast<float>(ref.K.cy);

    const float xn0 = (static_cast<float>(x) + 0.5f - cx) * inv_fx;
    const float yn0 = (cy - (static_cast<float>(y) + 0.5f)) * inv_fy;
    const float denom0 = n_cam.x * xn0 + n_cam.y * yn0 - n_cam.z;
    // Ray-relative facing angle check (handles oblique surfaces even at wide-angle FOV edges!)
    const float ray_len = std::sqrt(xn0 * xn0 + yn0 * yn0 + 1.0f);
    if (-denom0 <= 0.17f * ray_len) return -1.0f;

    // Verify all 4 corners of the patch have strictly positive depth along ref rays
    const float d_dx = rp.half_span * std::abs(n_cam.x * inv_fx);
    const float d_dy = rp.half_span * std::abs(n_cam.y * inv_fy);
    if (denom0 + d_dx + d_dy >= -1e-4f) return -1.0f;

    const float inv_plane_d = 1.0f / (depth * denom0); // negative
    const glm::vec3 r0(xn0, yn0, -1.0f);

    float s_buf[RefPatch::kMaxPix];
    float best1 = -1.0f, best2 = -1.0f;
    const float span = rp.half_span;

    for (std::size_t si = 0; si < srcs.size(); ++si) {
        const MvsView& sv = *srcs[si];
        const RelCamTransform& rt = rels[si];

        // Exact 3x3 homography M = R_rel + (1 / plane_d) * (t_rel * n_cam^T) in Observe -Z convention
        const glm::vec3 td = rt.t_rel * inv_plane_d;
        const glm::vec3 m_col0 = rt.R_rel[0] + td * n_cam.x;
        const glm::vec3 m_col1 = rt.R_rel[1] + td * n_cam.y;
        const glm::vec3 m_col2 = rt.R_rel[2] + td * n_cam.z;

        const glm::vec3 x0 = m_col0 * r0.x + m_col1 * r0.y + m_col2 * r0.z;
        const glm::vec3 mx = m_col0 * inv_fx;
        const glm::vec3 my = -m_col1 * inv_fy;

        auto to_ph = [&](const glm::vec3& v) noexcept -> glm::vec3 {
            return {rt.fx * v.x - rt.cx * v.z, -rt.fy * v.y - rt.cy * v.z, -v.z};
        };
        const glm::vec3 h0 = to_ph(x0);
        const glm::vec3 hx = to_ph(mx);
        const glm::vec3 hy = to_ph(my);

        // 4-corner frustum early-out rejects out-of-bounds views before touching any pixels
        const float u_max = static_cast<float>(rt.w) - 1.5f;
        const float v_max = static_cast<float>(rt.h) - 1.5f;
        bool corners_ok = true;
        for (int c = 0; c < 4; ++c) {
            const float sx_c = (c & 1) ? span : -span;
            const float sy_c = (c & 2) ? span : -span;
            const glm::vec3 ph = h0 + sx_c * hx + sy_c * hy;
            if (ph.z <= 1e-4f) { corners_ok = false; break; }
            const float inv_w = 1.0f / ph.z;
            const float u = ph.x * inv_w;
            const float v = ph.y * inv_w;
            if (u < 1.5f || u >= u_max || v < 1.5f || v >= v_max) { corners_ok = false; break; }
        }
        if (!corners_ok) continue;

        float mean_s = 0.0f;
        const float* __restrict sv_gray = sv.gray.data();
        const int sv_w = sv.w;
        const float* __restrict dx_ptr = rp.dx;
        const float* __restrict dy_ptr = rp.dy;
        const float* __restrict rw_ptr = rp.rw;
        const int n_pix = rp.n_pix;
        for (int k = 0; k < n_pix; ++k) {
            const float dxk = dx_ptr[k];
            const float dyk = dy_ptr[k];
            const float pz = h0.z + dxk * hx.z + dyk * hy.z;
            const float inv_w = 1.0f / pz;
            const float u = (h0.x + dxk * hx.x + dyk * hy.x) * inv_w - 0.5f;
            const float v = (h0.y + dxk * hx.y + dyk * hy.y) * inv_w - 0.5f;
            const float sval = sample_gray_bilinear_unchecked(sv_gray, sv_w, u, v);
            s_buf[k] = sval;
            mean_s += rw_ptr[k] * sval;
        }

        float var_s = 0.0f;
        float cov = 0.0f;
        const float* __restrict rw_dr_ptr = rp.rw_dr;
        for (int k = 0; k < n_pix; ++k) {
            const float ds = s_buf[k] - mean_s;
            var_s += rw_ptr[k] * ds * ds;
            cov += rw_dr_ptr[k] * ds;
        }
        if (var_s < 0.25f) continue;

        const float zncc = cov / std::sqrt(var_s);
        if (zncc > best1) {
            best2 = best1;
            best1 = zncc;
        } else if (zncc > best2) {
            best2 = zncc;
        }
    }

    if (srcs.size() >= 2) {
        if (best2 > -0.9f) return 0.5f * (best1 + best2);
        // Penalize single-view OOB fallback so PatchMatch never prefers bogus depths outside other frustums!
        if (best1 > -0.9f) return best1 * 0.65f - 0.15f;
        return -1.0f;
    }
    return best1;
}

glm::vec3 perturb_normal(const glm::vec3& n, float max_delta, MvsRng& rng) noexcept {
    glm::vec3 cand(
        n.x + rng.range(-max_delta, max_delta),
        n.y + rng.range(-max_delta, max_delta),
        n.z + rng.range(-max_delta, max_delta));
    if (cand.z < 0.05f) cand.z = 0.05f;
    const float l = glm::length(cand);
    return (l > 1e-6f) ? (cand / l) : glm::vec3(0.0f, 0.0f, 1.0f);
}

// Propagates neighbor pixel's plane hypothesis onto (x, y) by intersecting (x, y)'s viewing ray with neighbor's 3D plane!
float propagate_depth_along_plane(const MvsView& ref, int x_nbr, int y_nbr, float d_nbr, const glm::vec3& n_nbr, int x_dst, int y_dst) noexcept {
    const float inv_fx = 1.0f / static_cast<float>(ref.K.fx);
    const float inv_fy = 1.0f / static_cast<float>(ref.K.fy);
    const float cx = static_cast<float>(ref.K.cx);
    const float cy = static_cast<float>(ref.K.cy);

    const float xn_n = (static_cast<float>(x_nbr) + 0.5f - cx) * inv_fx;
    const float yn_n = (cy - (static_cast<float>(y_nbr) + 0.5f)) * inv_fy;
    const float xn_d = (static_cast<float>(x_dst) + 0.5f - cx) * inv_fx;
    const float yn_d = (cy - (static_cast<float>(y_dst) + 0.5f)) * inv_fy;

    const float plane_d = d_nbr * (n_nbr.x * xn_n + n_nbr.y * yn_n - n_nbr.z);
    const float denom = n_nbr.x * xn_d + n_nbr.y * yn_d - n_nbr.z;
    if (denom >= -1e-4f) return d_nbr;
    return std::clamp(plane_d / denom, ref.d_min, ref.d_max);
}

// 3D Morton code (21 bits per axis) for spatially coherent uniform tie-breaking when capping dense clouds.
inline std::uint64_t split_by_3_21(std::uint32_t v) noexcept {
    std::uint64_t x = v & 0x1FFFFFu;
    x = (x | (x << 32)) & 0x001F00000000FFFFULL;
    x = (x | (x << 16)) & 0x001F0000FF0000FFULL;
    x = (x | (x << 8))  & 0x100F00F00F00F00FULL;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

inline std::uint64_t morton3d(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
    return split_by_3_21(x) | (split_by_3_21(y) << 1) | (split_by_3_21(z) << 2);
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

    // 1. Estimate per-view depth ranges [d_min, d_max], z-buffered sparse depth seeds, & pair co-visibility!
    // Stride huge existing dense clouds down to <= 20k points so re-running MVS stays millisecond-fast.
    const std::size_t n_env = group.environment.points.size();
    const std::size_t env_stride = std::max<std::size_t>(1, n_env / 20000);
    std::vector<std::unordered_map<int, float>> sparse_seed_zbuf(views.size());
    std::vector<std::vector<float>> view_depths(views.size());
    std::vector<std::vector<std::uint32_t>> covis_counts(views.size(), std::vector<std::uint32_t>(views.size(), 0));
    std::vector<std::vector<float>> covis_ang_sum(views.size(), std::vector<float>(views.size(), 0.0f));
    std::vector<std::uint32_t> obs_views;
    obs_views.reserve(32);

    const glm::dvec3 roi_min_w = glm::min(opts.roi_min, opts.roi_max);
    const glm::dvec3 roi_max_w = glm::max(opts.roi_min, opts.roi_max);
    const glm::dvec3 roi_pad_w = glm::max(roi_max_w - roi_min_w, glm::dvec3(0.05)) * 0.14;
    const glm::dvec3 roi_seed_min = roi_min_w - roi_pad_w;
    const glm::dvec3 roi_seed_max = roi_max_w + roi_pad_w;

    for (std::size_t pi = 0; pi < n_env; pi += env_stride) {
        const auto& pt = group.environment.points[pi];
        if (opts.use_roi_box) {
            if (pt.position.x < roi_seed_min.x || pt.position.x > roi_seed_max.x ||
                pt.position.y < roi_seed_min.y || pt.position.y > roi_seed_max.y ||
                pt.position.z < roi_seed_min.z || pt.position.z > roi_seed_max.z) {
                continue;
            }
        }
        obs_views.clear();
        for (std::size_t vi = 0; vi < views.size(); ++vi) {
            const auto& v = views[vi];
            if (!v.island_id.empty() && !pt.island_id.empty() && pt.island_id != v.island_id) continue;
            if (pt.has_normal) {
                const glm::dvec3 to_c = v.center - pt.position;
                if (glm::dot(glm::dvec3(pt.normal), to_c) <= 0.0) continue;
            }
            const glm::dvec3 Xc = v.ext.world_to_cam(pt.position);
            if (Xc.z >= -1e-3) continue;
            const glm::dvec2 px = v.K.project_cam(Xc);
            if (px.x < 2.0 || px.x >= v.w - 2.0 || px.y < 2.0 || px.y >= v.h - 2.0) continue;
            const float d = static_cast<float>(-Xc.z);
            if (!std::isfinite(d) || d <= 0.02f || d >= 200.0f) continue;

            view_depths[vi].push_back(d);
            const int ix = std::clamp(static_cast<int>(std::floor(px.x)), 0, v.w - 1);
            const int iy = std::clamp(static_cast<int>(std::floor(px.y)), 0, v.h - 1);
            const int pkey = iy * v.w + ix;
            auto it = sparse_seed_zbuf[vi].find(pkey);
            if (it == sparse_seed_zbuf[vi].end() || d < it->second) {
                sparse_seed_zbuf[vi][pkey] = d;
            }
            obs_views.push_back(static_cast<std::uint32_t>(vi));
        }

        // Accumulate pairwise co-visibility & true triangulation angles on shared sparse landmarks
        const std::size_t m = std::min<std::size_t>(obs_views.size(), 24);
        for (std::size_t a = 0; a < m; ++a) {
            const std::size_t va = obs_views[a];
            const glm::dvec3 ra = glm::normalize(views[va].center - pt.position);
            for (std::size_t b = a + 1; b < m; ++b) {
                const std::size_t vb = obs_views[b];
                const glm::dvec3 rb = glm::normalize(views[vb].center - pt.position);
                const float ang = static_cast<float>(glm::degrees(std::acos(std::clamp(glm::dot(ra, rb), -1.0, 1.0))));
                covis_counts[va][vb] += 1;
                covis_counts[vb][va] += 1;
                covis_ang_sum[va][vb] += ang;
                covis_ang_sum[vb][va] += ang;
            }
        }
    }

    for (std::size_t vi = 0; vi < views.size(); ++vi) {
        auto& v = views[vi];
        auto& depths = view_depths[vi];
        if (v.has_roi_depth) {
            // Focus Box (ROI): tighten depth search tightly onto the 3D box interval for millimeter precision!
            v.d_min = std::max(0.05f, v.roi_dmin * 0.88f);
            v.d_max = std::max(v.d_min + 0.08f, v.roi_dmax * 1.12f);
            if (!depths.empty()) {
                std::sort(depths.begin(), depths.end());
                v.d_med = std::clamp(depths[depths.size() / 2], v.d_min, v.d_max);
            } else {
                v.d_med = 0.5f * (v.d_min + v.d_max);
            }
        } else if (depths.size() >= 8) {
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

    // 2. Select co-visible, directionally diverse PatchMatch source views + wider fusion verification views
    for (std::size_t r = 0; r < views.size(); ++r) {
        std::vector<std::pair<double, std::size_t>> scored;
        for (std::size_t s = 0; s < views.size(); ++s) {
            if (r == s) continue;
            if (!views[r].island_id.empty() && !views[s].island_id.empty() &&
                views[r].island_id != views[s].island_id) {
                continue;
            }
            const double cos_a = glm::dot(views[r].forward, views[s].forward);
            if (cos_a < 0.25) continue;

            const std::uint32_t shared = covis_counts[r][s];
            double score = 0.0;
            if (shared >= 6) {
                const double mean_tri_deg = static_cast<double>(covis_ang_sum[r][s]) / static_cast<double>(shared);
                if (mean_tri_deg < 1.2 || mean_tri_deg > 58.0) continue;
                const double w_ang = std::exp(-std::pow((mean_tri_deg - 15.0) / 14.0, 2.0));
                const double w_cov = std::log1p(static_cast<double>(shared));
                score = w_cov * w_ang * (0.45 + 0.55 * cos_a);
            } else if (view_depths[r].size() < 8) {
                // Fallback heuristic when sparse cloud is empty/minimal (e.g. unit test without sparse points)
                const double base = glm::length(views[r].center - views[s].center);
                const double tri_deg = glm::degrees(std::atan2(base, static_cast<double>(views[r].d_med)));
                if (tri_deg < 1.2 || tri_deg > 52.0) continue;
                const double w_ang = std::exp(-std::pow((tri_deg - 14.0) / 13.0, 2.0));
                score = 0.25 * w_ang * (0.4 + 0.6 * cos_a);
            }
            if (score > 0.0) scored.emplace_back(score, s);
        }
        // Fallback if strict co-visibility yielded 0 candidates
        if (scored.empty()) {
            for (std::size_t s = 0; s < views.size(); ++s) {
                if (r == s) continue;
                if (!views[r].island_id.empty() && !views[s].island_id.empty() &&
                    views[r].island_id != views[s].island_id) continue;
                const double cos_a = glm::dot(views[r].forward, views[s].forward);
                if (cos_a < 0.30) continue;
                const double base = glm::length(views[r].center - views[s].center);
                const double tri_deg = glm::degrees(std::atan2(base, static_cast<double>(views[r].d_med)));
                if (tri_deg < 1.0 || tri_deg > 55.0) continue;
                const double w_ang = std::exp(-std::pow((tri_deg - 14.0) / 14.0, 2.0));
                scored.emplace_back(w_ang * (0.4 + 0.6 * cos_a), s);
            }
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        // Keep wider co-visible set (up to 12 views) for multi-view geometric fusion verification!
        const std::size_t keep_fusion = std::min(scored.size(), std::max<std::size_t>(12, static_cast<std::size_t>(opts.max_source_views) * 2));
        views[r].fusion_views.reserve(keep_fusion);
        for (std::size_t k = 0; k < keep_fusion; ++k) views[r].fusion_views.push_back(scored[k].second);

        // Select PatchMatch source views with directional baseline diversity (avoids 5 burst frames on 1 side)
        const std::size_t keep_pm = std::min(scored.size(), static_cast<std::size_t>(std::max(1, opts.max_source_views)));
        views[r].src_views.reserve(keep_pm);
        std::vector<glm::dvec3> chosen_dirs;
        std::vector<bool> used(scored.size(), false);
        for (std::size_t k = 0; k < scored.size() && views[r].src_views.size() < keep_pm; ++k) {
            const std::size_t s = scored[k].second;
            const glm::dvec3 bvec = views[s].center - views[r].center;
            const double bl = glm::length(bvec);
            const glm::dvec3 bdir = (bl > 1e-6) ? (bvec / bl) : glm::dvec3(1.0, 0.0, 0.0);
            bool redundant = false;
            for (const auto& cd : chosen_dirs) {
                if (glm::dot(bdir, cd) > 0.90) { redundant = true; break; }
            }
            if (!redundant) {
                views[r].src_views.push_back(s);
                chosen_dirs.push_back(bdir);
                used[k] = true;
            }
        }
        for (std::size_t k = 0; k < scored.size() && views[r].src_views.size() < keep_pm; ++k) {
            if (!used[k]) views[r].src_views.push_back(scored[k].second);
        }
    }

    // 3. Parallel PatchMatch Stereo depth + normal estimation per view (Observe 1.1: 2-level Coarse-to-Fine Pyramid!)
    const int patch_rad = std::clamp(opts.patch_radius, 1, 3);
    const int pm_iters = std::clamp(opts.iterations, 1, 5);

    // 3A. Build 0.5x coarse pyramid for wide-support depth propagation across low-texture walls & tabletops
    std::vector<MvsView> coarse_views;
    const bool use_pyramid = opts.enable_coarse_to_fine && views.size() >= 2;
    if (use_pyramid) {
        report_prog(progress, 0.08f, "MVS Piramidal (0.5x)",
                    "Propagando planos en baja resolución para superficies lisas...");
        coarse_views.resize(views.size());
        for (std::size_t vi = 0; vi < views.size(); ++vi) {
            const MvsView& fv = views[vi];
            MvsView& cv = coarse_views[vi];
            cv.photo_id = fv.photo_id;
            cv.island_id = fv.island_id;
            cv.w = std::max(16, fv.w / 2);
            cv.h = std::max(16, fv.h / 2);
            cv.ext = fv.ext;
            cv.center = fv.center;
            cv.forward = fv.forward;
            const double sx = static_cast<double>(cv.w) / static_cast<double>(std::max(1, fv.w));
            const double sy = static_cast<double>(cv.h) / static_cast<double>(std::max(1, fv.h));
            cv.K = fv.K;
            cv.K.fx *= sx; cv.K.fy *= sy;
            cv.K.cx *= sx; cv.K.cy *= sy;
            cv.d_min = fv.d_min; cv.d_max = fv.d_max; cv.d_med = fv.d_med;
            cv.src_views = fv.src_views;

            const std::size_t cnp = static_cast<std::size_t>(cv.w) * cv.h;
            cv.gray.assign(cnp, 0.0f);
            cv.valid_mask.assign(cnp, 0);
            for (int y = 0; y < cv.h; ++y) {
                const int fy0 = std::min(fv.h - 1, y * 2);
                const int fy1 = std::min(fv.h - 1, fy0 + 1);
                for (int x = 0; x < cv.w; ++x) {
                    const int fx0 = std::min(fv.w - 1, x * 2);
                    const int fx1 = std::min(fv.w - 1, fx0 + 1);
                    const std::size_t i00 = static_cast<std::size_t>(fy0) * fv.w + fx0;
                    const std::size_t i10 = static_cast<std::size_t>(fy0) * fv.w + fx1;
                    const std::size_t i01 = static_cast<std::size_t>(fy1) * fv.w + fx0;
                    const std::size_t i11 = static_cast<std::size_t>(fy1) * fv.w + fx1;
                    const std::size_t ci = static_cast<std::size_t>(y) * cv.w + x;
                    cv.gray[ci] = 0.25f * (fv.gray[i00] + fv.gray[i10] + fv.gray[i01] + fv.gray[i11]);
                    cv.valid_mask[ci] = (fv.valid_mask[i00] && fv.valid_mask[i10] &&
                                         fv.valid_mask[i01] && fv.valid_mask[i11]) ? 1u : 0u;
                }
            }
        }

        // Fast 2-sweep coarse PatchMatch + edge-preserving planar infill on smooth regions
        parallel_for_mvs(coarse_views.size(), opts.max_threads, cancel_flag, [&](std::size_t vi) {
            MvsView& ref = coarse_views[vi];
            const std::size_t npix = static_cast<std::size_t>(ref.w) * ref.h;
            ref.depth.assign(npix, 0.0f);
            ref.normal.assign(npix, glm::vec3(0.0f, 0.0f, 1.0f));
            ref.score.assign(npix, -1.0f);
            if (ref.src_views.empty() || ref.w < 24 || ref.h < 24) return;

            const int c_rad = std::clamp(patch_rad, 1, 2);
            const int c_stride = (std::max(ref.w, ref.h) >= 200) ? 2 : 1;
            const int c_border = c_rad * c_stride + 1;

            std::vector<const MvsView*> srcs;
            std::vector<RelCamTransform> rels;
            srcs.reserve(ref.src_views.size());
            rels.reserve(ref.src_views.size());
            const glm::dmat3 R_ref_T = glm::transpose(ref.ext.R);
            for (std::size_t si : ref.src_views) {
                const MvsView& sv = coarse_views[si];
                srcs.push_back(&sv);
                RelCamTransform rt;
                const glm::dmat3 R_rel = sv.ext.R * R_ref_T;
                const glm::dvec3 t_rel = sv.ext.t - R_rel * ref.ext.t;
                rt.R_rel = glm::mat3(R_rel); rt.t_rel = glm::vec3(t_rel);
                rt.fx = static_cast<float>(sv.K.fx); rt.fy = static_cast<float>(sv.K.fy);
                rt.cx = static_cast<float>(sv.K.cx); rt.cy = static_cast<float>(sv.K.cy);
                rt.w = sv.w; rt.h = sv.h;
                rels.push_back(rt);
            }

            // Seed from sparse SfM projections
            for (const auto& [pidx, sd] : sparse_seed_zbuf[vi]) {
                const int sx = (pidx % views[vi].w) / 2;
                const int sy = (pidx / views[vi].w) / 2;
                if (sx >= c_border && sx < ref.w - c_border && sy >= c_border && sy < ref.h - c_border) {
                    const std::size_t ci = static_cast<std::size_t>(sy) * ref.w + sx;
                    if (ref.valid_mask[ci] && (ref.depth[ci] <= 0.0f || sd < ref.depth[ci])) ref.depth[ci] = sd;
                }
            }

            std::vector<std::uint8_t> has_tex(npix, 0);
            MvsRng rng{0xC0A5E11Fu ^ static_cast<std::uint32_t>(vi * 2246822519u)};
            const float inv_d_max = 1.0f / ref.d_max;
            const float inv_d_min = 1.0f / ref.d_min;
            auto sample_inv_d = [&]() noexcept -> float {
                return std::clamp(1.0f / std::max(rng.range(inv_d_max, inv_d_min), 1e-5f), ref.d_min, ref.d_max);
            };

            RefPatch rp;
            for (int y = c_border; y < ref.h - c_border; ++y) {
                for (int x = c_border; x < ref.w - c_border; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                    if (!ref.valid_mask[idx]) continue;
                    build_ref_patch(ref, x, y, c_rad, c_stride, rp);
                    if (!rp.valid) continue;
                    has_tex[idx] = 1;

                    float best_d = ref.depth[idx] > 0.0f ? ref.depth[idx] : sample_inv_d();
                    glm::vec3 best_n(0.0f, 0.0f, 1.0f);
                    float best_s = eval_plane_zncc(ref, rp, srcs, rels, x, y, best_d, best_n);
                    for (int t = 0; t < 2; ++t) {
                        const float cd = sample_inv_d();
                        const glm::vec3 cn = perturb_normal({0.0f, 0.0f, 1.0f}, 0.45f, rng);
                        const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, cd, cn);
                        if (cs > best_s) { best_s = cs; best_d = cd; best_n = cn; }
                    }
                    ref.depth[idx] = best_d; ref.normal[idx] = best_n; ref.score[idx] = best_s;
                }
            }

            for (int iter = 0; iter < 2; ++iter) {
                if (is_cancelled(cancel_flag)) return;
                const bool fwd = (iter % 2 == 0);
                const int y_beg = fwd ? c_border : (ref.h - c_border - 1);
                const int y_end = fwd ? (ref.h - c_border) : (c_border - 1);
                const int y_step = fwd ? 1 : -1;
                const int x_beg = fwd ? c_border : (ref.w - c_border - 1);
                const int x_end = fwd ? (ref.w - c_border) : (c_border - 1);
                const int x_step = fwd ? 1 : -1;
                const float rel_d = (iter == 0) ? 0.14f : 0.05f;
                const float ref_n = (iter == 0) ? 0.30f : 0.14f;

                for (int y = y_beg; y != y_end; y += y_step) {
                    for (int x = x_beg; x != x_end; x += x_step) {
                        const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                        if (!has_tex[idx]) continue;
                        build_ref_patch(ref, x, y, c_rad, c_stride, rp);
                        if (!rp.valid) continue;

                        float best_d = ref.depth[idx];
                        glm::vec3 best_n = ref.normal[idx];
                        float best_s = ref.score[idx];

                        auto try_nb = [&](int nx, int ny) {
                            if (nx < c_border || nx >= ref.w - c_border || ny < c_border || ny >= ref.h - c_border) return;
                            const std::size_t nidx = static_cast<std::size_t>(ny) * ref.w + nx;
                            if (ref.score[nidx] <= -0.5f) return;
                            const float cd = propagate_depth_along_plane(ref, nx, ny, ref.depth[nidx], ref.normal[nidx], x, y);
                            const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, cd, ref.normal[nidx]);
                            if (cs > best_s) { best_s = cs; best_d = cd; best_n = ref.normal[nidx]; }
                        };
                        try_nb(x - x_step, y);
                        try_nb(x, y - y_step);
                        try_nb(x - 3 * x_step, y);
                        try_nb(x, y - 3 * y_step);

                        const float cd = std::clamp(best_d * (1.0f + rng.range(-rel_d, rel_d)), ref.d_min, ref.d_max);
                        const glm::vec3 cn = perturb_normal(best_n, ref_n, rng);
                        const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, cd, cn);
                        if (cs > best_s) { best_s = cs; best_d = cd; best_n = cn; }

                        ref.depth[idx] = best_d; ref.normal[idx] = best_n; ref.score[idx] = best_s;
                    }
                }
            }

            // Color-consistent planar diffusion into flat/textureless interiors (2 passes; multi-view geometric fusion still verifies!)
            const float min_prop_sc = static_cast<float>(opts.min_zncc * 0.90);
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<float> nd = ref.depth;
                std::vector<glm::vec3> nn = ref.normal;
                std::vector<float> ns = ref.score;
                for (int y = c_border + 1; y < ref.h - c_border - 1; ++y) {
                    for (int x = c_border + 1; x < ref.w - c_border - 1; ++x) {
                        const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                        if (!ref.valid_mask[idx] || ref.score[idx] >= min_prop_sc) continue;
                        const float g0 = ref.gray[idx];
                        float d_sum = 0.0f, s_sum = 0.0f;
                        glm::vec3 n_sum(0.0f);
                        int cnt = 0;
                        for (int dy = -2; dy <= 2; ++dy) {
                            for (int dx = -2; dx <= 2; ++dx) {
                                if (dx == 0 && dy == 0) continue;
                                const int nx = x + dx, ny = y + dy;
                                const std::size_t ni = static_cast<std::size_t>(ny) * ref.w + nx;
                                if (!ref.valid_mask[ni] || ref.score[ni] < min_prop_sc) continue;
                                if (std::abs(ref.gray[ni] - g0) > 14.0f) continue;
                                d_sum += propagate_depth_along_plane(ref, nx, ny, ref.depth[ni], ref.normal[ni], x, y);
                                n_sum += ref.normal[ni];
                                s_sum += ref.score[ni];
                                ++cnt;
                            }
                        }
                        if (cnt >= 5) {
                            const float nl = glm::length(n_sum);
                            if (nl > 1e-5f) {
                                nd[idx] = std::clamp(d_sum / static_cast<float>(cnt), ref.d_min, ref.d_max);
                                nn[idx] = n_sum / nl;
                                ns[idx] = (s_sum / static_cast<float>(cnt)) * 0.96f;
                            }
                        }
                    }
                }
                ref.depth.swap(nd);
                ref.normal.swap(nn);
                ref.score.swap(ns);
            }
        });
    }

    report_prog(progress, 0.22f, "MVS PatchMatch", "Estimando mapas de profundidad (" + std::to_string(views.size()) + " vistas)");
    std::atomic<std::size_t> views_done{0};
    std::mutex prog_mtx;

    parallel_for_mvs(views.size(), opts.max_threads, cancel_flag, [&](std::size_t vi) {
        MvsView& ref = views[vi];
        const std::size_t npix = static_cast<std::size_t>(ref.w) * ref.h;
        ref.depth.assign(npix, 0.0f);
        ref.normal.assign(npix, glm::vec3(0.0f, 0.0f, 1.0f));
        ref.score.assign(npix, -1.0f);
        ref.tex_std.assign(npix, 0.0f);

        if (ref.src_views.empty()) return;

        // On High/Ultra views (>=480px), stride=2 gives a 9x9 effective patch (4x wider support on matte walls & JPEG blocks) at 5x5 cost!
        const int p_stride = (std::max(ref.w, ref.h) >= 480 && patch_rad >= 2) ? 2 : 1;
        const int border = patch_rad * p_stride + 1;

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

        // Seed depth map with z-buffered sparse SfM projections first (nearest foreground wins!)
        for (const auto& [pidx, sd] : sparse_seed_zbuf[vi]) {
            const int sx = pidx % ref.w;
            const int sy = pidx / ref.w;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const int nx = sx + dx, ny = sy + dy;
                    if (nx < border || nx >= ref.w - border || ny < border || ny >= ref.h - border) continue;
                    const std::size_t idx = static_cast<std::size_t>(ny) * ref.w + nx;
                    if (!ref.valid_mask[idx]) continue;
                    if (ref.depth[idx] <= 0.0f || sd < ref.depth[idx]) {
                        ref.depth[idx] = sd;
                    }
                }
            }
        }

        // Pre-flag pixels with sufficient local texture so featureless areas skip PatchMatch in O(1)
        std::vector<std::uint8_t> has_tex(npix, 0);
        MvsRng rng{0x9E3779B9u ^ static_cast<std::uint32_t>(vi * 2654435761u)};
        const float inv_d_max = 1.0f / ref.d_max;
        const float inv_d_min = 1.0f / ref.d_min;
        auto sample_inv_depth = [&]() noexcept -> float {
            const float inv_d = rng.range(inv_d_max, inv_d_min);
            return std::clamp(1.0f / std::max(inv_d, 1e-5f), ref.d_min, ref.d_max);
        };

        // Random initialization in uniform inverse depth 1/d (seeded from 0.5x Coarse Pyramid when available!)
        const MvsView* coarse_ref = (use_pyramid && vi < coarse_views.size()) ? &coarse_views[vi] : nullptr;
        const float smooth_keep_sc = static_cast<float>(opts.min_zncc * 0.92);
        RefPatch rp;
        for (int y = border; y < ref.h - border; ++y) {
            for (int x = border; x < ref.w - border; ++x) {
                const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                if (!ref.valid_mask[idx]) continue;

                // Query coarse 0.5x pyramid prior (great for smooth walls & low-texture furniture!)
                float coarse_d = 0.0f;
                glm::vec3 coarse_n(0.0f, 0.0f, 1.0f);
                float coarse_s = -1.0f;
                if (coarse_ref && coarse_ref->w > 0 && coarse_ref->h > 0 && !coarse_ref->score.empty()) {
                    const int cx_i = std::clamp(x / 2, 0, coarse_ref->w - 1);
                    const int cy_i = std::clamp(y / 2, 0, coarse_ref->h - 1);
                    const std::size_t cidx = static_cast<std::size_t>(cy_i) * coarse_ref->w + cx_i;
                    if (coarse_ref->score[cidx] >= static_cast<float>(opts.min_zncc * 0.72) &&
                        std::abs(coarse_ref->gray[cidx] - ref.gray[idx]) <= 16.0f) {
                        coarse_d = coarse_ref->depth[cidx];
                        coarse_n = coarse_ref->normal[cidx];
                        coarse_s = coarse_ref->score[cidx];
                    }
                }

                build_ref_patch(ref, x, y, patch_rad, p_stride, rp);
                ref.tex_std[idx] = rp.std_dev;
                if (!rp.valid) {
                    // Low-texture fine pixel: inherit validated coarse plane so multi-view geometric fusion keeps smooth walls solid!
                    if (coarse_d > 0.0f && coarse_s >= smooth_keep_sc) {
                        ref.depth[idx] = coarse_d;
                        ref.normal[idx] = coarse_n;
                        ref.score[idx] = coarse_s * 0.96f;
                    }
                    continue;
                }
                has_tex[idx] = 1;

                float best_d = (coarse_d > 0.0f) ? coarse_d : (ref.depth[idx] > 0.0f ? ref.depth[idx] : sample_inv_depth());
                glm::vec3 best_n = (coarse_d > 0.0f) ? coarse_n : glm::vec3(0.0f, 0.0f, 1.0f);
                float best_s = eval_plane_zncc(ref, rp, srcs, rels, x, y, best_d, best_n);

                if (ref.depth[idx] > 0.0f && coarse_d > 0.0f) {
                    const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, ref.depth[idx], {0.0f, 0.0f, 1.0f});
                    if (cs > best_s) { best_s = cs; best_d = ref.depth[idx]; best_n = {0.0f, 0.0f, 1.0f}; }
                }

                const int rand_trials = (coarse_d > 0.0f && best_s >= opts.min_zncc) ? 1 : 3;
                for (int t = 0; t < rand_trials; ++t) {
                    const float cd = sample_inv_depth();
                    const glm::vec3 cn = perturb_normal({0.0f, 0.0f, 1.0f}, 0.45f, rng);
                    const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, cd, cn);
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

        // Alternating PatchMatch multi-scale spatial propagation + relative shrinking refinement
        for (int iter = 0; iter < pm_iters; ++iter) {
            if (is_cancelled(cancel_flag)) return;
            const bool fwd = (iter % 2 == 0);
            const int y_beg = fwd ? border : (ref.h - border - 1);
            const int y_end = fwd ? (ref.h - border) : (border - 1);
            const int y_step = fwd ? 1 : -1;
            const int x_beg = fwd ? border : (ref.w - border - 1);
            const int x_end = fwd ? (ref.w - border) : (border - 1);
            const int x_step = fwd ? 1 : -1;

            // Relative depth refinement shrinks 0.16 -> 0.056 -> 0.020 -> 0.008 (locks tightly inside 2.8% fusion gate!)
            const float rel_d_win = std::max(0.008f, 0.16f * std::pow(0.36f, static_cast<float>(iter)));
            const float ref_n_win = 0.35f * std::pow(0.45f, static_cast<float>(iter));

            for (int y = y_beg; y != y_end; y += y_step) {
                for (int x = x_beg; x != x_end; x += x_step) {
                    const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                    if (!has_tex[idx]) continue;

                    build_ref_patch(ref, x, y, patch_rad, p_stride, rp);
                    if (!rp.valid) continue;

                    float best_d = ref.depth[idx];
                    glm::vec3 best_n = ref.normal[idx];
                    float best_s = ref.score[idx];

                    auto try_neighbor = [&](int nx, int ny) {
                        if (nx < border || nx >= ref.w - border || ny < border || ny >= ref.h - border) return;
                        const std::size_t nidx = static_cast<std::size_t>(ny) * ref.w + nx;
                        if (ref.score[nidx] <= -0.5f) return;
                        const float cd = propagate_depth_along_plane(ref, nx, ny, ref.depth[nidx], ref.normal[nidx], x, y);
                        const glm::vec3 cn = ref.normal[nidx];
                        const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, cd, cn);
                        if (cs > best_s) {
                            best_s = cs;
                            best_d = cd;
                            best_n = cn;
                        }
                    };

                    // Multi-scale strides (1, 2, 5) jump cleanly across small low-texture bands on matte surfaces
                    try_neighbor(x - x_step, y);
                    try_neighbor(x, y - y_step);
                    try_neighbor(x - 2 * x_step, y);
                    try_neighbor(x, y - 2 * y_step);
                    try_neighbor(x - 5 * x_step, y);
                    try_neighbor(x, y - 5 * y_step);

                    // Decoupled (depth-only, normal-only, and joint) relative refinement trials
                    {
                        const float cd = std::clamp(best_d * (1.0f + rng.range(-rel_d_win, rel_d_win)), ref.d_min, ref.d_max);
                        const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, cd, best_n);
                        if (cs > best_s) { best_s = cs; best_d = cd; }
                    }
                    {
                        const glm::vec3 cn = perturb_normal(best_n, ref_n_win, rng);
                        const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, best_d, cn);
                        if (cs > best_s) { best_s = cs; best_n = cn; }
                    }
                    {
                        const float cd = std::clamp(best_d * (1.0f + rng.range(-rel_d_win * 0.5f, rel_d_win * 0.5f)), ref.d_min, ref.d_max);
                        const glm::vec3 cn = perturb_normal(best_n, ref_n_win * 0.6f, rng);
                        const float cs = eval_plane_zncc(ref, rp, srcs, rels, x, y, cd, cn);
                        if (cs > best_s) { best_s = cs; best_d = cd; best_n = cn; }
                    }

                    ref.depth[idx] = best_d;
                    ref.normal[idx] = best_n;
                    ref.score[idx] = best_s;
                }
            }
        }

        // Edge- & crease-preserving 3x3 depth median & normal smoothing filter (preserves sharp 90-deg edges!)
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
                    const glm::vec3 n0 = ref.normal[idx];
                    const float tol = d0 * 0.038f;
                    int cnt = 0;
                    glm::vec3 nsum(0.0f);
                    for (int dy = -1; dy <= 1; ++dy) {
                        const std::size_t rr = static_cast<std::size_t>(y + dy) * ref.w;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const std::size_t ni = rr + static_cast<std::size_t>(x + dx);
                            if (!ref.valid_mask[ni] || ref.score[ni] < min_sc_f) continue;
                            const float nd = ref.depth[ni];
                            if (std::abs(nd - d0) <= tol && glm::dot(n0, ref.normal[ni]) >= 0.65f) {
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
            const float pm_span = (opts.enable_ai_depth_fill && opts.mono_depth_cb) ? 0.56f : 0.68f;
            report_prog(progress, 0.12f + pm_span * (static_cast<float>(c) / static_cast<float>(views.size())),
                        "MVS PatchMatch",
                        std::to_string(c) + " / " + std::to_string(views.size()) + " mapas de profundidad");
        }
    });

    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "MVS denso cancelado.";
        return res;
    }

    // 3.25. 8-Direction Color-Gated ACMP Planar Prior (Observe 1.6 — Razor-Flat White Walls, Paper & Smooth Panels)
    // Sweeps from geometrically verified high-texture anchors (edges, seams, light switches, printed logos) across
    // uniform-color smooth regions without crossing color edges, fits a consensus 3D plane via C(k,3) RANSAC + PCA,
    // and verifies multi-view photometric & visibility consistency. Curved/textured objects are 100% untouched!
    std::size_t planar_pixels_total = 0;
    if (opts.enable_planar_prior && views.size() >= 2) {
        const auto t_pl0 = std::chrono::steady_clock::now();
        report_prog(progress, 0.64f, "Planar Prior (ACMP)",
                    "Aplanando paredes, papel y superficies lisas desde anclas 3D...");

        struct PlanarViewUpdate {
            std::vector<float> depth;
            std::vector<glm::vec3> normal;
            std::vector<float> score;
            std::size_t updated_count = 0;
        };
        std::vector<PlanarViewUpdate> planar_updates(views.size());
        const float min_mvs_sc = static_cast<float>(opts.min_zncc);
        const float anchor_min_sc = std::max(0.58f, min_mvs_sc + 0.10f);
        const float planar_emit_sc = std::max(0.56f, min_mvs_sc + 0.09f);

        auto color_l1 = [](const glm::vec3& a, const glm::vec3& b) noexcept -> float {
            return std::abs(a.r - b.r) + std::abs(a.g - b.g) + std::abs(a.b - b.b);
        };

        auto fit_plane_pca_cam = [](const glm::vec3* pts, int n, glm::vec3& out_n, float& out_d) noexcept -> bool {
            if (n < 3) return false;
            glm::dvec3 mean(0.0);
            for (int i = 0; i < n; ++i) mean += glm::dvec3(pts[i]);
            mean /= static_cast<double>(n);

            double A[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
            for (int i = 0; i < n; ++i) {
                const glm::dvec3 d = glm::dvec3(pts[i]) - mean;
                A[0][0] += d.x * d.x; A[0][1] += d.x * d.y; A[0][2] += d.x * d.z;
                A[1][1] += d.y * d.y; A[1][2] += d.y * d.z; A[2][2] += d.z * d.z;
            }
            A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];

            double V[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
            for (int iter = 0; iter < 18; ++iter) {
                int p = 0, q = 1;
                double max_off = std::abs(A[0][1]);
                if (std::abs(A[0][2]) > max_off) { max_off = std::abs(A[0][2]); p = 0; q = 2; }
                if (std::abs(A[1][2]) > max_off) { max_off = std::abs(A[1][2]); p = 1; q = 2; }
                if (max_off < 1e-12) break;
                const double app = A[p][p], aqq = A[q][q], apq = A[p][q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < 3; ++r) {
                    if (r != p && r != q) {
                        const double arp = A[r][p], arq = A[r][q];
                        A[r][p] = A[p][r] = c * arp - s * arq;
                        A[r][q] = A[q][r] = s * arp + c * arq;
                    }
                    const double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
            int min_col = 0;
            if (A[1][1] < A[min_col][min_col]) min_col = 1;
            if (A[2][2] < A[min_col][min_col]) min_col = 2;
            glm::vec3 nv(static_cast<float>(V[0][min_col]),
                         static_cast<float>(V[1][min_col]),
                         static_cast<float>(V[2][min_col]));
            const float nl = glm::length(nv);
            if (nl < 1e-6f) return false;
            nv /= nl;
            if (nv.z < 0.0f) nv = -nv;
            out_n = nv;
            out_d = glm::dot(nv, glm::vec3(mean));
            return true;
        };

        parallel_for_mvs(views.size(), opts.max_threads, cancel_flag, [&](std::size_t vi) {
            const MvsView& ref = views[vi];
            if (ref.w < 16 || ref.h < 16 || ref.src_views.empty() || ref.depth.empty()) return;

            const std::size_t npix = static_cast<std::size_t>(ref.w) * static_cast<std::size_t>(ref.h);
            const int p_stride = (std::max(ref.w, ref.h) >= 480 && patch_rad >= 2) ? 2 : 1;
            const int border = patch_rad * p_stride + 1;
            const float inv_fx = 1.0f / static_cast<float>(ref.K.fx);
            const float inv_fy = 1.0f / static_cast<float>(ref.K.fy);
            const float cx_f = static_cast<float>(ref.K.cx);
            const float cy_f = static_cast<float>(ref.K.cy);

            // Precompute fast relative camera transforms into source views for anchor verification & photometric check
            const auto& vcheck = ref.fusion_views.empty() ? ref.src_views : ref.fusion_views;
            std::vector<const MvsView*> srcs;
            std::vector<RelCamTransform> rels;
            srcs.reserve(vcheck.size());
            rels.reserve(vcheck.size());
            const glm::dmat3 R_ref_T = glm::transpose(ref.ext.R);
            for (std::size_t si : vcheck) {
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

            // Step A: Mark geometrically verified high-texture 3D anchors (zero noise contamination!)
            std::vector<std::uint8_t> is_anchor(npix, 0);
            std::size_t anchor_count = 0;
            for (int y = border + 1; y < ref.h - border - 1; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w);
                for (int x = border + 1; x < ref.w - border - 1; ++x) {
                    const std::size_t idx = row + static_cast<std::size_t>(x);
                    if (!ref.valid_mask[idx] || ref.score[idx] < anchor_min_sc || ref.tex_std[idx] < 3.0f) continue;
                    const float d0 = ref.depth[idx];
                    if (d0 < ref.d_min || d0 > ref.d_max) continue;

                    // Local 3x3 depth coherence check (blocks isolated ZNCC spikes)
                    int loc_ok = 0;
                    const float dtol = d0 * 0.035f;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const std::size_t rr = static_cast<std::size_t>(y + dy) * static_cast<std::size_t>(ref.w);
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const std::size_t ni = rr + static_cast<std::size_t>(x + dx);
                            if (ref.score[ni] >= min_mvs_sc && std::abs(ref.depth[ni] - d0) <= dtol) {
                                ++loc_ok;
                            }
                        }
                    }
                    if (loc_ok < 4) continue;

                    // Fast 1-view geometric verification against source views
                    const float xn = (static_cast<float>(x) + 0.5f - cx_f) * inv_fx;
                    const float yn = (cy_f - (static_cast<float>(y) + 0.5f)) * inv_fy;
                    const glm::vec3 Xc(d0 * xn, d0 * yn, -d0);
                    bool geo_ok = false;
                    for (std::size_t si = 0; si < srcs.size(); ++si) {
                        const RelCamTransform& rt = rels[si];
                        const glm::vec3 Xs = rt.R_rel * Xc + rt.t_rel;
                        if (Xs.z >= -1e-4f) continue;
                        const float inv_zs = 1.0f / (-Xs.z);
                        const int sx = static_cast<int>(std::floor(rt.fx * Xs.x * inv_zs + rt.cx));
                        const int sy = static_cast<int>(std::floor(rt.cy - rt.fy * Xs.y * inv_zs));
                        if (sx < 2 || sx >= rt.w - 2 || sy < 2 || sy >= rt.h - 2) continue;
                        const MvsView& sv = *srcs[si];
                        const std::size_t sidx = static_cast<std::size_t>(sy) * static_cast<std::size_t>(sv.w) + static_cast<std::size_t>(sx);
                        if (!sv.valid_mask[sidx] || sv.score[sidx] < min_mvs_sc * 0.85f) continue;
                        const float d_exp = -Xs.z;
                        if (std::abs(sv.depth[sidx] - d_exp) <= 0.038f * d_exp) {
                            geo_ok = true;
                            break;
                        }
                    }
                    if (geo_ok) {
                        is_anchor[idx] = 1;
                        ++anchor_count;
                    }
                }
            }
            if (anchor_count < 24) return;

            // Step B: 8 linear O(W*H) color-gated directional sweeps from verified anchors across smooth surfaces
            static constexpr std::uint32_t kNoAnchor = 0xFFFFFFFFu;
            std::array<std::vector<std::uint32_t>, 8> dir_anchors;
            for (int d = 0; d < 8; ++d) dir_anchors[static_cast<std::size_t>(d)].assign(npix, kNoAnchor);

            const int max_span = std::clamp(std::max(ref.w, ref.h) / 3, 96, 320);
            static constexpr int kDx[8] = { 1, -1,  0,  0,  1, -1,  1, -1 };
            static constexpr int kDy[8] = { 0,  0,  1, -1,  1, -1, -1,  1 };

            auto run_sweep_line = [&](int dir_idx, int x0, int y0) {
                const int dx = kDx[dir_idx];
                const int dy = kDy[dir_idx];
                auto& dst = dir_anchors[static_cast<std::size_t>(dir_idx)];
                std::uint32_t cur_anc = kNoAnchor;
                glm::vec3 region_rgb(0.0f);
                glm::vec3 prev_rgb(0.0f);
                int steps = 0;
                int x = x0;
                int y = y0;
                while (x >= border && x < ref.w - border && y >= border && y < ref.h - border) {
                    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w) + static_cast<std::size_t>(x);
                    const glm::vec3 c = ref.rgb[idx];
                    if (is_anchor[idx]) {
                        cur_anc = static_cast<std::uint32_t>(idx);
                        steps = 0;
                        prev_rgb = c;
                    } else if (cur_anc != kNoAnchor && ref.valid_mask[idx] && steps < max_span) {
                        const float step_diff = color_l1(c, prev_rgb);
                        if (steps == 0) {
                            // First step off anchor: blocks foreground-to-background silhouette leaps while entering smooth wall/panel
                            if (step_diff <= 0.24f) {
                                region_rgb = c;
                                dst[idx] = cur_anc;
                                ++steps;
                                prev_rgb = c;
                            } else {
                                cur_anc = kNoAnchor;
                            }
                        } else {
                            // Inside smooth region: stop immediately at any sharp color edge or excessive material drift
                            if (step_diff <= 0.095f && color_l1(c, region_rgb) <= 0.28f) {
                                dst[idx] = cur_anc;
                                ++steps;
                                prev_rgb = c;
                            } else {
                                cur_anc = kNoAnchor;
                            }
                        }
                    } else {
                        cur_anc = kNoAnchor;
                    }
                    x += dx;
                    y += dy;
                }
            };

            const int x_lo = border, x_hi = ref.w - border - 1;
            const int y_lo = border, y_hi = ref.h - border - 1;
            // Horizontal (0: +X, 1: -X)
            for (int y = y_lo; y <= y_hi; ++y) { run_sweep_line(0, x_lo, y); run_sweep_line(1, x_hi, y); }
            // Vertical (2: +Y, 3: -Y)
            for (int x = x_lo; x <= x_hi; ++x) { run_sweep_line(2, x, y_lo); run_sweep_line(3, x, y_hi); }
            // Diagonals (4: +X,+Y, 5: -X,-Y, 6: +X,-Y, 7: -X,+Y)
            for (int x = x_lo; x <= x_hi; ++x) {
                run_sweep_line(4, x, y_lo);
                run_sweep_line(5, x, y_hi);
                run_sweep_line(6, x, y_hi);
                run_sweep_line(7, x, y_lo);
            }
            for (int y = y_lo + 1; y <= y_hi; ++y) { run_sweep_line(4, x_lo, y); run_sweep_line(7, x_hi, y); }
            for (int y = y_lo; y < y_hi; ++y) { run_sweep_line(5, x_hi, y); run_sweep_line(6, x_lo, y); }

            // Step C: Fit 3D plane via C(k,3) RANSAC + PCA on surrounding anchors & verify multi-view photometrically
            PlanarViewUpdate upd;
            upd.depth = ref.depth;
            upd.normal = ref.normal;
            upd.score = ref.score;
            const int min_photo_views = std::min<int>(2, static_cast<int>(srcs.size()));

            for (int y = y_lo; y <= y_hi; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w);
                for (int x = x_lo; x <= x_hi; ++x) {
                    const std::size_t idx = row + static_cast<std::size_t>(x);
                    if (!ref.valid_mask[idx] || is_anchor[idx]) continue;

                    // Only reconstruct holes OR low-texture smooth surfaces (never touch high-texture curved objects!)
                    const bool is_hole = (ref.score[idx] < min_mvs_sc || ref.depth[idx] < ref.d_min || ref.depth[idx] > ref.d_max);
                    const bool is_smooth_noisy = (ref.tex_std[idx] < 3.4f && ref.score[idx] < 0.72f);
                    if (!is_hole && !is_smooth_noisy) continue;

                    std::uint32_t a_ids[8];
                    glm::vec3 a_pts[8];
                    glm::vec3 a_nrms[8];
                    float a_x[8], a_y[8], a_d[8];
                    int k = 0;
                    int min_ax = ref.w, max_ax = -1, min_ay = ref.h, max_ay = -1;

                    for (int dir = 0; dir < 8; ++dir) {
                        const std::uint32_t aid = dir_anchors[static_cast<std::size_t>(dir)][idx];
                        if (aid == kNoAnchor) continue;
                        bool dup = false;
                        for (int j = 0; j < k; ++j) {
                            if (a_ids[j] == aid) { dup = true; break; }
                        }
                        if (dup) continue;
                        const int ax = static_cast<int>(aid % static_cast<std::uint32_t>(ref.w));
                        const int ay = static_cast<int>(aid / static_cast<std::uint32_t>(ref.w));
                        const float ad = ref.depth[aid];
                        const float axn = (static_cast<float>(ax) + 0.5f - cx_f) * inv_fx;
                        const float ayn = (cy_f - (static_cast<float>(ay) + 0.5f)) * inv_fy;
                        a_ids[k] = aid;
                        a_pts[k] = {ad * axn, ad * ayn, -ad};
                        a_nrms[k] = ref.normal[aid];
                        a_x[k] = static_cast<float>(ax);
                        a_y[k] = static_cast<float>(ay);
                        a_d[k] = ad;
                        min_ax = std::min(min_ax, ax);
                        max_ax = std::max(max_ax, ax);
                        min_ay = std::min(min_ay, ay);
                        max_ay = std::max(max_ay, ay);
                        ++k;
                    }
                    if (k < 3) continue;

                    // Strictly interpolate between surrounding anchors (never extrapolate wildly off open borders)
                    const bool enc_x = (min_ax <= x && max_ax >= x);
                    const bool enc_y = (min_ay <= y && max_ay >= y);
                    if (!enc_x && !enc_y) continue;
                    if (k == 3 && (!enc_x || !enc_y)) continue;

                    // Exhaustive C(k,3) RANSAC over the <=8 directional anchors (immune to foreground edge outliers!)
                    int best_inl = 0;
                    float best_score_pl = -1.0f;
                    glm::vec3 best_n(0.0f, 0.0f, 1.0f);
                    float best_dp = 0.0f;
                    std::uint8_t best_mask = 0;

                    for (int i = 0; i < k - 2; ++i) {
                        for (int j = i + 1; j < k - 1; ++j) {
                            for (int m = j + 1; m < k; ++m) {
                                // Require non-collinear 2D triangle area >= 25 px^2
                                const float area2 = std::abs((a_x[j] - a_x[i]) * (a_y[m] - a_y[i]) -
                                                             (a_y[j] - a_y[i]) * (a_x[m] - a_x[i]));
                                if (area2 < 50.0f) continue;

                                glm::vec3 n = glm::cross(a_pts[j] - a_pts[i], a_pts[m] - a_pts[i]);
                                const float nl = glm::length(n);
                                if (nl < 1e-6f) continue;
                                n /= nl;
                                if (n.z < 0.0f) n = -n;
                                const float dp = glm::dot(n, a_pts[i]);

                                int inl = 0;
                                float n_agree = 0.0f;
                                std::uint8_t mask = 0;
                                for (int q = 0; q < k; ++q) {
                                    const float dist = std::abs(glm::dot(n, a_pts[q]) - dp);
                                    if (dist <= 0.018f * a_d[q]) {
                                        ++inl;
                                        mask |= static_cast<std::uint8_t>(1u << q);
                                        n_agree += std::max(0.0f, glm::dot(n, a_nrms[q]));
                                    }
                                }
                                const int req_inl = (k >= 4) ? 4 : 3;
                                if (inl < req_inl) continue;
                                const float mean_na = n_agree / static_cast<float>(inl);
                                if (mean_na < (inl == 3 ? 0.72f : 0.55f)) continue;
                                const float sc_pl = static_cast<float>(inl) + 0.5f * mean_na;
                                if (sc_pl > best_score_pl) {
                                    best_score_pl = sc_pl;
                                    best_inl = inl;
                                    best_n = n;
                                    best_dp = dp;
                                    best_mask = mask;
                                }
                            }
                        }
                    }
                    if (best_inl < 3) continue;

                    // Refine consensus plane symmetrically via 3D PCA over all inlier anchors
                    glm::vec3 inl_pts[8];
                    int ni = 0;
                    float min_id = 1e30f, max_id = 0.0f;
                    for (int q = 0; q < k; ++q) {
                        if (best_mask & static_cast<std::uint8_t>(1u << q)) {
                            inl_pts[ni++] = a_pts[q];
                            min_id = std::min(min_id, a_d[q]);
                            max_id = std::max(max_id, a_d[q]);
                        }
                    }
                    glm::vec3 n_pl = best_n;
                    float d_pl = best_dp;
                    if (ni >= 4) {
                        glm::vec3 npca;
                        float dpca = 0.0f;
                        if (fit_plane_pca_cam(inl_pts, ni, npca, dpca) && glm::dot(npca, best_n) > 0.85f) {
                            n_pl = npca;
                            d_pl = dpca;
                        }
                    }

                    // Intersect pixel ray with verified 3D plane
                    const float xn = (static_cast<float>(x) + 0.5f - cx_f) * inv_fx;
                    const float yn = (cy_f - (static_cast<float>(y) + 0.5f)) * inv_fy;
                    const float ray_len = std::sqrt(xn * xn + yn * yn + 1.0f);
                    const float denom = n_pl.x * xn + n_pl.y * yn - n_pl.z;
                    if (-denom <= 0.22f * ray_len) continue;

                    const float d_est = d_pl / denom;
                    if (!std::isfinite(d_est) || d_est < ref.d_min || d_est > ref.d_max) continue;
                    if (d_est < min_id * 0.88f || d_est > max_id * 1.12f) continue;

                    // Multi-view photometric color & foreground-occlusion verification
                    const glm::vec3 Xc(d_est * xn, d_est * yn, -d_est);
                    const glm::vec3 ref_col = ref.rgb[idx];
                    int photo_ok = 0;
                    int occluded = 0;
                    for (std::size_t si = 0; si < srcs.size(); ++si) {
                        const RelCamTransform& rt = rels[si];
                        const glm::vec3 Xs = rt.R_rel * Xc + rt.t_rel;
                        if (Xs.z >= -1e-4f) continue;
                        const float inv_zs = 1.0f / (-Xs.z);
                        const int sx = static_cast<int>(std::floor(rt.fx * Xs.x * inv_zs + rt.cx));
                        const int sy = static_cast<int>(std::floor(rt.cy - rt.fy * Xs.y * inv_zs));
                        if (sx < 2 || sx >= rt.w - 2 || sy < 2 || sy >= rt.h - 2) continue;
                        const MvsView& sv = *srcs[si];
                        const std::size_t sidx = static_cast<std::size_t>(sy) * static_cast<std::size_t>(sv.w) + static_cast<std::size_t>(sx);
                        if (!sv.valid_mask[sidx]) continue;

                        const float d_exp = -Xs.z;
                        const float cdiff = color_l1(ref_col, sv.rgb[sidx]);
                        if (sv.score[sidx] >= anchor_min_sc && sv.depth[sidx] > 0.0f &&
                            sv.depth[sidx] < d_exp * 0.92f && cdiff > 0.24f) {
                            ++occluded;
                            break;
                        }
                        if (cdiff <= 0.19f) {
                            ++photo_ok;
                        }
                    }
                    if (occluded > 0 || photo_ok < min_photo_views) continue;

                    upd.depth[idx] = d_est;
                    upd.normal[idx] = n_pl;
                    upd.score[idx] = std::max(upd.score[idx], planar_emit_sc);
                    ++upd.updated_count;
                }
            }

            planar_updates[vi] = std::move(upd);
        });

        for (std::size_t vi = 0; vi < views.size(); ++vi) {
            if (planar_updates[vi].updated_count > 0) {
                views[vi].depth.swap(planar_updates[vi].depth);
                views[vi].normal.swap(planar_updates[vi].normal);
                views[vi].score.swap(planar_updates[vi].score);
                planar_pixels_total += planar_updates[vi].updated_count;
            }
        }
        const double pl_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pl0).count();
        if (planar_pixels_total > 0) {
            char pbuf[224];
            std::snprintf(pbuf, sizeof(pbuf),
                          "Planar Prior (ACMP 8-dir): %zu pixeles en superficies planas/lisas reconstruidos y aplanados (%.1fs)",
                          planar_pixels_total, pl_sec);
            res.logs.push_back(pbuf);
        }
    }
    res.planar_prior_pixels = planar_pixels_total;

    // 3.5. Metric-Calibrated Monocular AI Depth Hole-Filling (Observe 1.3 — Depth Anything V2 Small Apache-2.0)
    // Strictly preserves 100% of crisp classical PatchMatch MVS pixels (Rule R-03) and ONLY fills low-confidence /
    // textureless / shadowed holes after per-view 2-point RANSAC + Huber IRLS calibration in inverse-depth (1/Z) space.
    std::size_t ai_views_calibrated = 0;
    std::size_t ai_views_attempted = 0;
    std::size_t ai_pixels_filled_total = 0;
    if (opts.enable_ai_depth_fill && opts.mono_depth_cb) {
        report_prog(progress, 0.68f, "IA Profundidad (Relleno Huecos)",
                    "Calibrando Depth Anything V2 con anclas metricas SfM/MVS...");
        std::vector<float> ai_disp;
        std::vector<float> ai_z;

        struct DepthAnchor {
            float p = 0.0f;
            float inv_z = 0.0f;
            float z = 0.0f;
            float w = 1.0f;
            float x = 0.0f;
            float y = 0.0f;
        };
        std::vector<DepthAnchor> anchors;
        std::vector<float> rel_errs;

        // Fill every hole where classical MVS will NOT emit (score < min_zncc) into separate ai_depth/ai_normal
        // buffers so classical MVS verification neighbors (0.82 * min_zncc) remain 100% untouched AND zero dead-zone exists!
        const float min_mvs_emit = static_cast<float>(opts.min_zncc);
        const float min_anchor_sc = std::max(0.50f, static_cast<float>(opts.min_zncc + 0.04));

        for (std::size_t vi = 0; vi < views.size(); ++vi) {
            if (is_cancelled(cancel_flag)) {
                res.cancelled = true;
                res.summary = "MVS denso cancelado durante relleno de profundidad IA.";
                return res;
            }
            MvsView& ref = views[vi];
            const std::size_t npix = static_cast<std::size_t>(ref.w) * static_cast<std::size_t>(ref.h);
            ref.ai_depth.clear();
            ref.ai_normal.clear();
            ref.ai_score.clear();
            if (ref.src_views.empty() || ref.w < 32 || ref.h < 32) continue;

            const int p_stride = (std::max(ref.w, ref.h) >= 480 && patch_rad >= 2) ? 2 : 1;
            const int border = patch_rad * p_stride + 1;

            // Skip views that already have < 2% holes on valid pixels
            std::size_t valid_cnt = 0;
            std::size_t hole_cnt = 0;
            for (int y = border; y < ref.h - border; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w);
                for (int x = border; x < ref.w - border; ++x) {
                    const std::size_t idx = row + static_cast<std::size_t>(x);
                    if (!ref.valid_mask[idx]) continue;
                    ++valid_cnt;
                    const float min_sc_px = (ref.sem_map[idx] == SemanticClass::Reflective)
                        ? std::max(0.62f, min_mvs_emit) : min_mvs_emit;
                    if (ref.depth[idx] <= 0.0f || ref.score[idx] < min_sc_px) {
                        ++hole_cnt;
                    }
                }
            }
            if (valid_cnt == 0 || hole_cnt * 50u < valid_cnt) continue;

            ++ai_views_attempted;
            ai_disp.clear();
            if (!opts.mono_depth_cb(ref.photo_id, ref.rgb.data(), ref.w, ref.h, ai_disp) ||
                ai_disp.size() != npix) {
                continue;
            }

            // Collect spatially balanced metric anchors (sparse BA SfM landmarks + crisp classical MVS)
            anchors.clear();
            anchors.reserve(2400);
            for (const auto& [pidx, sd] : sparse_seed_zbuf[vi]) {
                if (pidx < 0 || static_cast<std::size_t>(pidx) >= npix) continue;
                const std::size_t uidx = static_cast<std::size_t>(pidx);
                if (!ref.valid_mask[uidx] || sd < ref.d_min || sd > ref.d_max) continue;
                const float pv = ai_disp[uidx];
                if (!std::isfinite(pv)) continue;
                const float ax = static_cast<float>(pidx % ref.w);
                const float ay = static_cast<float>(pidx / ref.w);
                anchors.push_back({pv, 1.0f / sd, sd, 2.0f, ax, ay});
            }
            const int a_step = std::max(2, std::min(ref.w, ref.h) / 56);
            for (int y = border; y < ref.h - border; y += a_step) {
                const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w);
                for (int x = border; x < ref.w - border; x += a_step) {
                    const std::size_t idx = row + static_cast<std::size_t>(x);
                    if (!ref.valid_mask[idx] || ref.sem_map[idx] == SemanticClass::Reflective) continue;
                    if (ref.score[idx] < min_anchor_sc) continue;
                    const float z = ref.depth[idx];
                    if (z < ref.d_min || z > ref.d_max) continue;
                    const float pv = ai_disp[idx];
                    if (!std::isfinite(pv)) continue;
                    anchors.push_back({pv, 1.0f / z, z, ref.score[idx], static_cast<float>(x), static_cast<float>(y)});
                }
            }

            if (anchors.size() >= 40) {
                double p_sum = 0.0, invz_sum = 0.0;
                for (const auto& a : anchors) {
                    p_sum += static_cast<double>(a.p);
                    invz_sum += static_cast<double>(a.inv_z);
                }
                const float p_mean = static_cast<float>(p_sum / static_cast<double>(anchors.size()));
                const float invz_mean_all = static_cast<float>(invz_sum / static_cast<double>(anchors.size()));
                double p_var = 0.0;
                for (const auto& a : anchors) {
                    const double dp = static_cast<double>(a.p - p_mean);
                    p_var += dp * dp;
                }
                const float p_std = static_cast<float>(std::sqrt(p_var / static_cast<double>(anchors.size())));

                if (p_std > 1e-5f) {
                    const float inv_p_std = 1.0f / p_std;
                    // 96-iteration deterministic 2-point RANSAC in inverse-depth space: 1/Z = a_n * pn + b_n, a_n > 0
                    MvsRng rrng{0xDA2F1107u ^ static_cast<std::uint32_t>(vi * 1664525u + 1013904223u)};
                    const std::size_t na = anchors.size();
                    float best_a = 0.0f, best_b = 0.0f;
                    float best_score = -1.0f;
                    int best_inl = 0;

                    for (int it = 0; it < 96; ++it) {
                        const std::size_t i0 = static_cast<std::size_t>(rrng.next_f() * static_cast<float>(na)) % na;
                        const std::size_t i1 = static_cast<std::size_t>(rrng.next_f() * static_cast<float>(na)) % na;
                        if (i0 == i1) continue;
                        const float pn0 = (anchors[i0].p - p_mean) * inv_p_std;
                        const float pn1 = (anchors[i1].p - p_mean) * inv_p_std;
                        const float dp = pn1 - pn0;
                        if (std::abs(dp) < 0.25f) continue;
                        const float a_cand = (anchors[i1].inv_z - anchors[i0].inv_z) / dp;
                        if (a_cand <= 1e-6f) continue; // Depth Anything V2 disparity is positively correlated with 1/Z
                        const float b_cand = anchors[i0].inv_z - a_cand * pn0;

                        float sc_sum = 0.0f;
                        int inl = 0;
                        for (std::size_t k = 0; k < na; ++k) {
                            const float pnk = (anchors[k].p - p_mean) * inv_p_std;
                            const float pred_invz = a_cand * pnk + b_cand;
                            if (pred_invz <= 1e-5f) continue;
                            const float rel = std::abs((1.0f / pred_invz) - anchors[k].z) / anchors[k].z;
                            if (rel <= 0.12f) {
                                ++inl;
                                sc_sum += anchors[k].w * (1.0f - rel / 0.12f);
                            }
                        }
                        if (sc_sum > best_score) {
                            best_score = sc_sum;
                            best_a = a_cand;
                            best_b = b_cand;
                            best_inl = inl;
                        }
                    }

                    // Refine (a_n, b_n) with 5 iterations of Huber IRLS weighted least squares
                    if (best_inl >= 35 && best_a > 1e-6f) {
                        double a_fit = static_cast<double>(best_a);
                        double b_fit = static_cast<double>(best_b);
                        const double huber_delta = std::max(1e-4, 0.08 * static_cast<double>(invz_mean_all));

                        for (int irls = 0; irls < 5; ++irls) {
                            double sw = 0.0, sp = 0.0, spp = 0.0, sy = 0.0, spy = 0.0;
                            for (const auto& anc : anchors) {
                                const double pn = static_cast<double>((anc.p - p_mean) * inv_p_std);
                                const double pred = a_fit * pn + b_fit;
                                if (pred <= 1e-5) continue;
                                const double rel_z = std::abs((1.0 / pred) - static_cast<double>(anc.z)) / static_cast<double>(anc.z);
                                if (rel_z > 0.18) continue; // Gate gross outliers out of IRLS
                                const double res_y = std::abs(static_cast<double>(anc.inv_z) - pred);
                                const double hw = (res_y <= huber_delta) ? 1.0 : (huber_delta / res_y);
                                const double w = static_cast<double>(anc.w) * hw;
                                sw += w;
                                sp += w * pn;
                                spp += w * pn * pn;
                                sy += w * static_cast<double>(anc.inv_z);
                                spy += w * pn * static_cast<double>(anc.inv_z);
                            }
                            const double det = sw * spp - sp * sp;
                            if (sw < 20.0 || det <= 1e-12) break;
                            const double na_fit = (sw * spy - sp * sy) / det;
                            const double nb_fit = (spp * sy - sp * spy) / det;
                            if (na_fit <= 1e-6) break;
                            a_fit = na_fit;
                            b_fit = nb_fit;
                        }

                        // Strict calibration acceptance check: inliers, ratio, median relative error & R^2
                        rel_errs.clear();
                        rel_errs.reserve(na);
                        float p_inl_min = 1e30f, p_inl_max = -1e30f;
                        double ss_res = 0.0, y_inl_sum = 0.0;
                        std::vector<double> y_inl_vals;
                        y_inl_vals.reserve(na);

                        for (const auto& anc : anchors) {
                            const double pn = static_cast<double>((anc.p - p_mean) * inv_p_std);
                            const double pred = a_fit * pn + b_fit;
                            if (pred <= 1e-5) continue;
                            const float rel = static_cast<float>(std::abs((1.0 / pred) - static_cast<double>(anc.z)) / static_cast<double>(anc.z));
                            if (rel <= 0.16f) {
                                rel_errs.push_back(rel);
                                p_inl_min = std::min(p_inl_min, anc.p);
                                p_inl_max = std::max(p_inl_max, anc.p);
                                const double dy = static_cast<double>(anc.inv_z) - pred;
                                ss_res += dy * dy;
                                y_inl_sum += static_cast<double>(anc.inv_z);
                                y_inl_vals.push_back(static_cast<double>(anc.inv_z));
                            }
                        }

                        const std::size_t n_inl = rel_errs.size();
                        const float inl_ratio = static_cast<float>(n_inl) / static_cast<float>(na);
                        if (a_fit > 1e-6 && n_inl >= 40 && inl_ratio >= 0.35f) {
                            const std::size_t mid = n_inl / 2;
                            std::nth_element(rel_errs.begin(), rel_errs.begin() + static_cast<std::ptrdiff_t>(mid), rel_errs.end());
                            const float med_rel = rel_errs[mid];

                            const double y_bar = y_inl_sum / static_cast<double>(n_inl);
                            double ss_tot = 0.0;
                            for (double yv : y_inl_vals) {
                                const double d = yv - y_bar;
                                ss_tot += d * d;
                            }
                            const double r2 = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : 0.0;

                            // Compare against constant-depth baseline so uncorrelated noise on near-planar views can NEVER pass!
                            std::vector<float> z_vals;
                            z_vals.reserve(anchors.size());
                            for (const auto& anc : anchors) z_vals.push_back(anc.z);
                            std::nth_element(z_vals.begin(), z_vals.begin() + static_cast<std::ptrdiff_t>(z_vals.size() / 2), z_vals.end());
                            const float z_const = z_vals[z_vals.size() / 2];
                            std::vector<float> const_errs;
                            const_errs.reserve(anchors.size());
                            for (const auto& anc : anchors) {
                                const_errs.push_back(std::abs(z_const - anc.z) / anc.z);
                            }
                            std::nth_element(const_errs.begin(), const_errs.begin() + static_cast<std::ptrdiff_t>(const_errs.size() / 2), const_errs.end());
                            const float med_rel_const = const_errs[const_errs.size() / 2];

                            const bool beats_const = (med_rel <= med_rel_const * 0.85f);
                            const bool nontrivial_slope = (a_fit >= 0.03 * static_cast<double>(invz_mean_all));

                            if (med_rel <= 0.14f && r2 >= 0.42 && nontrivial_slope && (beats_const || r2 >= 0.55)) {
                                // Smooth 8x8 Laplacian-regularized local residual field in 1/Z space:
                                // Eliminates low-frequency monocular spatial warp so large holes (monitors, tabletops, walls)
                                // snap seamlessly to surrounding MVS/SfM anchors and agree tightly across views!
                                constexpr int kG = 8;
                                std::array<double, kG * kG> g_rsum{};
                                std::array<double, kG * kG> g_wsum{};
                                std::array<double, kG * kG> g_res{};
                                const double max_local_r = 0.22 * static_cast<double>(invz_mean_all);
                                const double sx_g = static_cast<double>(kG - 1) / static_cast<double>(std::max(1, ref.w - 1));
                                const double sy_g = static_cast<double>(kG - 1) / static_cast<double>(std::max(1, ref.h - 1));

                                for (const auto& anc : anchors) {
                                    const double pn = static_cast<double>((anc.p - p_mean) * inv_p_std);
                                    const double pred = a_fit * pn + b_fit;
                                    if (pred <= 1e-5) continue;
                                    const double rel = std::abs((1.0 / pred) - static_cast<double>(anc.z)) / static_cast<double>(anc.z);
                                    if (rel > 0.16) continue;
                                    const double r = std::clamp(static_cast<double>(anc.inv_z) - pred, -max_local_r, max_local_r);
                                    const double gx = std::clamp(static_cast<double>(anc.x) * sx_g, 0.0, static_cast<double>(kG - 1));
                                    const double gy = std::clamp(static_cast<double>(anc.y) * sy_g, 0.0, static_cast<double>(kG - 1));
                                    const int x0 = std::min(kG - 2, static_cast<int>(gx));
                                    const int y0 = std::min(kG - 2, static_cast<int>(gy));
                                    const double fx = gx - static_cast<double>(x0);
                                    const double fy = gy - static_cast<double>(y0);
                                    const double wb[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy};
                                    const int idx4[4] = {y0 * kG + x0, y0 * kG + x0 + 1, (y0 + 1) * kG + x0, (y0 + 1) * kG + x0 + 1};
                                    for (int c = 0; c < 4; ++c) {
                                        const double wc = static_cast<double>(anc.w) * wb[c];
                                        g_rsum[static_cast<std::size_t>(idx4[c])] += wc * r;
                                        g_wsum[static_cast<std::size_t>(idx4[c])] += wc;
                                    }
                                }

                                // 20 Gauss-Seidel passes solve the strongly regularized 8x8 smooth residual field (~5 us)
                                constexpr double kLamSmooth = 3.5;
                                constexpr double kLamZero = 1.2;
                                for (int gs = 0; gs < 20; ++gs) {
                                    for (int gy = 0; gy < kG; ++gy) {
                                        for (int gx = 0; gx < kG; ++gx) {
                                            const std::size_t gi = static_cast<std::size_t>(gy * kG + gx);
                                            double nb_sum = 0.0;
                                            int nb_cnt = 0;
                                            if (gx > 0)      { nb_sum += g_res[gi - 1]; ++nb_cnt; }
                                            if (gx + 1 < kG) { nb_sum += g_res[gi + 1]; ++nb_cnt; }
                                            if (gy > 0)      { nb_sum += g_res[gi - kG]; ++nb_cnt; }
                                            if (gy + 1 < kG) { nb_sum += g_res[gi + kG]; ++nb_cnt; }
                                            const double num = g_rsum[gi] + kLamSmooth * nb_sum;
                                            const double den = g_wsum[gi] + kLamZero + kLamSmooth * static_cast<double>(nb_cnt);
                                            g_res[gi] = std::clamp(num / std::max(den, 1e-6), -max_local_r, max_local_r);
                                        }
                                    }
                                }

                                // Calibrated metric depth map for hole-filling (guarded against extrapolation!)
                                const float p_span = std::max(p_std, p_inl_max - p_inl_min);
                                const float p_lo = p_inl_min - 0.35f * p_span;
                                const float p_hi = p_inl_max + 0.35f * p_span;

                                ai_z.assign(npix, 0.0f);
                                for (int y = 0; y < ref.h; ++y) {
                                    const double gy = std::clamp(static_cast<double>(y) * sy_g, 0.0, static_cast<double>(kG - 1));
                                    const int y0 = std::min(kG - 2, static_cast<int>(gy));
                                    const double fy = gy - static_cast<double>(y0);
                                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w);
                                    for (int x = 0; x < ref.w; ++x) {
                                        const std::size_t i = row + static_cast<std::size_t>(x);
                                        const float pv = ai_disp[i];
                                        if (!std::isfinite(pv) || pv < p_lo || pv > p_hi) continue;
                                        const double gx = std::clamp(static_cast<double>(x) * sx_g, 0.0, static_cast<double>(kG - 1));
                                        const int x0 = std::min(kG - 2, static_cast<int>(gx));
                                        const double fx = gx - static_cast<double>(x0);
                                        const double r00 = g_res[static_cast<std::size_t>(y0 * kG + x0)];
                                        const double r10 = g_res[static_cast<std::size_t>(y0 * kG + x0 + 1)];
                                        const double r01 = g_res[static_cast<std::size_t>((y0 + 1) * kG + x0)];
                                        const double r11 = g_res[static_cast<std::size_t>((y0 + 1) * kG + x0 + 1)];
                                        const double local_r = (r00 * (1.0 - fx) + r10 * fx) * (1.0 - fy) +
                                                               (r01 * (1.0 - fx) + r11 * fx) * fy;
                                        const double pred_invz = a_fit * static_cast<double>((pv - p_mean) * inv_p_std) + b_fit + local_r;
                                        if (pred_invz <= 1e-5) continue;
                                        const float z = static_cast<float>(1.0 / pred_invz);
                                        if (z >= ref.d_min && z <= ref.d_max) {
                                            ai_z[i] = z;
                                        }
                                    }
                                }

                                const float inv_fx = 1.0f / static_cast<float>(ref.K.fx);
                                const float inv_fy = 1.0f / static_cast<float>(ref.K.fy);
                                const float cx_f = static_cast<float>(ref.K.cx);
                                const float cy_f = static_cast<float>(ref.K.cy);
                                const float ai_conf = std::clamp(0.55f - med_rel * 1.5f, 0.34f, 0.54f);
                                const int fill_border = std::max(border, 4);

                                // Edge-aware 5x5 bilateral depth smoothing for rock-solid normal estimation
                                // (eliminates 1-pixel ViT upsample micro-ripples that would otherwise tilt normals >45 deg!)
                                std::vector<float> ai_z_smooth(npix, 0.0f);
                                for (int y = 2; y < ref.h - 2; ++y) {
                                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w);
                                    for (int x = 2; x < ref.w - 2; ++x) {
                                        const std::size_t idx = row + static_cast<std::size_t>(x);
                                        const float z0 = ai_z[idx];
                                        if (z0 <= 0.0f) continue;
                                        const float tol_s = 0.045f * z0;
                                        float zsum = 0.0f;
                                        int zcnt = 0;
                                        for (int dy = -2; dy <= 2; ++dy) {
                                            const std::size_t rr = static_cast<std::size_t>(y + dy) * static_cast<std::size_t>(ref.w);
                                            for (int dx = -2; dx <= 2; ++dx) {
                                                const float zn = ai_z[rr + static_cast<std::size_t>(x + dx)];
                                                if (zn > 0.0f && std::abs(zn - z0) <= tol_s) {
                                                    zsum += zn;
                                                    ++zcnt;
                                                }
                                            }
                                        }
                                        ai_z_smooth[idx] = (zcnt > 0) ? (zsum / static_cast<float>(zcnt)) : z0;
                                    }
                                }

                                auto backproj_cam = [&](int px, int py, float zz) noexcept -> glm::vec3 {
                                    const float xn = (static_cast<float>(px) + 0.5f - cx_f) * inv_fx;
                                    const float yn = (cy_f - (static_cast<float>(py) + 0.5f)) * inv_fy;
                                    return {zz * xn, zz * yn, -zz};
                                };

                                ref.ai_depth.assign(npix, 0.0f);
                                ref.ai_normal.assign(npix, glm::vec3(0.0f, 0.0f, 1.0f));
                                ref.ai_score.assign(npix, 0.0f);

                                std::size_t filled_here = 0;
                                for (int y = fill_border; y < ref.h - fill_border; ++y) {
                                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(ref.w);
                                    for (int x = fill_border; x < ref.w - fill_border; ++x) {
                                        const std::size_t idx = row + static_cast<std::size_t>(x);
                                        if (!ref.valid_mask[idx]) continue;

                                        // Rule R-03: Only fill pixels where classical MVS did NOT emit (eliminates 0.377..0.459 dead zone!)
                                        const float min_sc_px = (ref.sem_map[idx] == SemanticClass::Reflective)
                                            ? std::max(0.62f, min_mvs_emit) : min_mvs_emit;
                                        if (ref.depth[idx] > 0.0f && ref.score[idx] >= min_sc_px) continue;

                                        const float z = ai_z_smooth[idx];
                                        if (z <= 0.0f) continue;

                                        const float zl = ai_z[idx - 1];
                                        const float zr = ai_z[idx + 1];
                                        const float zu = ai_z[idx - static_cast<std::size_t>(ref.w)];
                                        const float zd = ai_z[idx + static_cast<std::size_t>(ref.w)];
                                        if (zl <= 0.0f || zr <= 0.0f || zu <= 0.0f || zd <= 0.0f) continue;

                                        // Reject flying silhouette depth discontinuities (keeps small foreground roofs/objects while blocking rubber webs!)
                                        const float edge_tol1 = 0.075f * z;
                                        if (std::abs(zl - z) > edge_tol1 || std::abs(zr - z) > edge_tol1 ||
                                            std::abs(zu - z) > edge_tol1 || std::abs(zd - z) > edge_tol1) {
                                            continue;
                                        }
                                        const float zl2 = ai_z[idx - 2];
                                        const float zr2 = ai_z[idx + 2];
                                        const float zu2 = ai_z[idx - static_cast<std::size_t>(ref.w) * 2u];
                                        const float zd2 = ai_z[idx + static_cast<std::size_t>(ref.w) * 2u];
                                        const float edge_tol2 = 0.145f * z;
                                        if (zl2 <= 0.0f || zr2 <= 0.0f || zu2 <= 0.0f || zd2 <= 0.0f ||
                                            std::abs(zl2 - z) > edge_tol2 || std::abs(zr2 - z) > edge_tol2 ||
                                            std::abs(zu2 - z) > edge_tol2 || std::abs(zd2 - z) > edge_tol2) {
                                            continue;
                                        }

                                        // Compute smooth front-facing camera-space normal over +/-3 px window on smoothed depth
                                        const float zsl = ai_z_smooth[idx - 3];
                                        const float zsr = ai_z_smooth[idx + 3];
                                        const float zsu = ai_z_smooth[idx - static_cast<std::size_t>(ref.w) * 3u];
                                        const float zsd = ai_z_smooth[idx + static_cast<std::size_t>(ref.w) * 3u];
                                        const bool wide_ok = (zsl > 0.0f && zsr > 0.0f && zsu > 0.0f && zsd > 0.0f &&
                                                              std::abs(zsl - z) <= 0.15f * z && std::abs(zsr - z) <= 0.15f * z &&
                                                              std::abs(zsu - z) <= 0.15f * z && std::abs(zsd - z) <= 0.15f * z);
                                        const glm::vec3 pc = backproj_cam(x, y, z);
                                        const glm::vec3 tx = wide_ok
                                            ? (backproj_cam(x + 3, y, zsr) - backproj_cam(x - 3, y, zsl))
                                            : (backproj_cam(x + 1, y, zr) - backproj_cam(x - 1, y, zl));
                                        const glm::vec3 ty = wide_ok
                                            ? (backproj_cam(x, y - 3, zsu) - backproj_cam(x, y + 3, zsd))
                                            : (backproj_cam(x, y - 1, zu) - backproj_cam(x, y + 1, zd));
                                        glm::vec3 n = glm::cross(tx, ty);
                                        const float nl = glm::length(n);
                                        if (nl <= 1e-7f) continue;
                                        n /= nl;
                                        if (n.z < 0.0f) n = -n;
                                        const glm::vec3 to_cam = glm::normalize(-pc);
                                        if (glm::dot(n, to_cam) < 0.20f) continue;

                                        ref.ai_depth[idx] = z;
                                        ref.ai_normal[idx] = n;
                                        ref.ai_score[idx] = ai_conf;
                                        ++filled_here;
                                    }
                                }

                                if (filled_here > 0) {
                                    ++ai_views_calibrated;
                                    ai_pixels_filled_total += filled_here;
                                } else {
                                    ref.ai_depth.clear();
                                    ref.ai_normal.clear();
                                    ref.ai_score.clear();
                                }
                            }
                        }
                    }
                }
            }

            if (progress && (vi + 1 == views.size() || ((vi + 1) % 4 == 0))) {
                report_prog(progress,
                            0.68f + 0.14f * (static_cast<float>(vi + 1) / static_cast<float>(views.size())),
                            "IA Profundidad (Relleno Huecos)",
                            std::to_string(vi + 1) + " / " + std::to_string(views.size()) +
                            " vistas (" + std::to_string(ai_views_calibrated) + " calibradas)");
            }
        }

        if (ai_views_attempted > 0) {
            char abuf[256];
            std::snprintf(abuf, sizeof(abuf),
                          "Depth Anything V2 Small (IA): %zu/%zu vistas calibradas metricamente (%zu pixeles de huecos rellenados antes de fusion multivista)",
                          ai_views_calibrated, ai_views_attempted, ai_pixels_filled_total);
            res.logs.push_back(abuf);
        }
    }

    // 4. Parallel Multi-View Geometric Consistency Filtering & Oriented Voxel Fusion
    report_prog(progress, 0.82f, "Fusionando nube densa", "Filtrado geometrico multivista y voxeles");

    // Determine auto voxel size from median physical pixel footprint using true per-view d_med!
    double voxel_size = opts.voxel_size;
    if (voxel_size <= 1e-6) {
        std::vector<double> footprints;
        footprints.reserve(views.size());
        for (const auto& v : views) {
            if (v.d_med > 1e-4f && v.K.fx > 20.0) {
                footprints.push_back(static_cast<double>(v.d_med) / v.K.fx);
            }
        }
        if (!footprints.empty()) {
            const std::size_t mid = footprints.size() / 2;
            std::nth_element(footprints.begin(), footprints.begin() + static_cast<std::ptrdiff_t>(mid), footprints.end());
            const double min_auto_vox = opts.use_roi_box ? 0.001 : 0.004;
            const double fp_mul = opts.use_roi_box ? 1.45 : 1.85;
            voxel_size = std::clamp(footprints[mid] * fp_mul, min_auto_vox, 0.035);
        } else {
            voxel_size = opts.use_roi_box ? 0.004 : 0.015;
        }
    }
    const double inv_voxel = 1.0 / voxel_size;

    // Intern island_id strings to compact uint32_t indices (zero string allocation/hashing in inner loop!)
    std::vector<std::string> island_names;
    std::unordered_map<std::string, std::uint32_t> island_to_idx;
    std::vector<std::uint32_t> view_island_idx(views.size(), 0);
    for (std::size_t vi = 0; vi < views.size(); ++vi) {
        auto it = island_to_idx.find(views[vi].island_id);
        if (it == island_to_idx.end()) {
            const auto id = static_cast<std::uint32_t>(island_names.size());
            island_names.push_back(views[vi].island_id);
            island_to_idx[views[vi].island_id] = id;
            view_island_idx[vi] = id;
        } else {
            view_island_idx[vi] = it->second;
        }
    }

    struct VoxelKey {
        std::int64_t x, y, z;
        std::uint32_t island_idx;
        std::uint8_t side; // 0 = primary face, 1 = opposing face of thin geometry (prevents normal cancellation!)
        bool operator==(const VoxelKey& o) const noexcept {
            return x == o.x && y == o.y && z == o.z && island_idx == o.island_idx && side == o.side;
        }
    };
    struct VoxelKeyHash {
        std::size_t operator()(const VoxelKey& k) const noexcept {
            std::size_t h = static_cast<std::size_t>(k.x * 73856093LL) ^
                            static_cast<std::size_t>(k.y * 19349663LL) ^
                            static_cast<std::size_t>(k.z * 83492791LL);
            h ^= (static_cast<std::size_t>(k.island_idx) * 2654435761ULL) ^ (static_cast<std::size_t>(k.side) * 1099511628211ULL);
            return h;
        }
    };
    struct VoxelAccum {
        glm::dvec3 pos_sum{0.0};
        glm::dvec3 norm_sum{0.0};
        glm::vec3 col_sum{0.0f};
        float weight_sum = 0.0f;
        float zncc_w_sum = 0.0f;
        int count = 0;
        int max_consistent = 0;
        bool has_mvs = false; // true = contains crisp classical MVS hits (never polluted by AI depth fill!)
        SemanticClass sem_cls = SemanticClass::Static;
        std::string instance_id;
    };

    using VoxelMap = std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash>;
    const int fuse_threads = choose_threads(opts.max_threads, views.size());
    std::vector<VoxelMap> thread_voxels(static_cast<std::size_t>(fuse_threads));
    std::atomic<std::size_t> next_view{0};

    auto fuse_worker = [&](int tid) {
        VoxelMap& local_map = thread_voxels[static_cast<std::size_t>(tid)];
        local_map.reserve(std::min<std::size_t>(opts.max_output_points, 120000));

        while (!is_cancelled(cancel_flag)) {
            const std::size_t vi = next_view.fetch_add(1, std::memory_order_relaxed);
            if (vi >= views.size()) break;

            const MvsView& ref = views[vi];
            const auto& check_views = ref.fusion_views.empty() ? ref.src_views : ref.fusion_views;
            if (check_views.empty()) continue;

            const int p_stride = (std::max(ref.w, ref.h) >= 480 && patch_rad >= 2) ? 2 : 1;
            const int border = patch_rad * p_stride + 1;
            const int req_views = std::min(std::max(1, opts.min_consistent_views), static_cast<int>(check_views.size()));
            const int req_ai_views = std::min(std::max(2, opts.min_consistent_views), static_cast<int>(check_views.size()));
            const double ai_depth_tol = std::max(opts.depth_consistency_rel * 2.8, 0.085);
            const double ai_reproj_tol = std::max(opts.reproj_consistency_px * 4.5, 7.5);
            const glm::dmat3 R_ref_T = glm::transpose(ref.ext.R);
            const std::uint32_t isl_idx = view_island_idx[vi];

            for (int y = border; y < ref.h - border; ++y) {
                for (int x = border; x < ref.w - border; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * ref.w + x;
                    if (!ref.valid_mask[idx]) continue;

                    const SemanticClass cls = ref.sem_map[idx];
                    const double min_sc = (cls == SemanticClass::Reflective) ? std::max(0.62, opts.min_zncc) : opts.min_zncc;
                    bool is_ai = false;
                    float sc = ref.score[idx];
                    float d = ref.depth[idx];
                    glm::vec3 ref_n_cam = ref.normal[idx];

                    if (sc < static_cast<float>(min_sc) || d < ref.d_min || d > ref.d_max) {
                        if (!ref.ai_depth.empty() && ref.ai_depth[idx] > 0.0f && ref.ai_score[idx] > 0.1f) {
                            is_ai = true;
                            d = ref.ai_depth[idx];
                            ref_n_cam = ref.ai_normal[idx];
                            sc = ref.ai_score[idx];
                        } else {
                            continue;
                        }
                    }
                    if (d < ref.d_min || d > ref.d_max) continue;

                    const glm::dvec2 px_ref(static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5);
                    const glm::dvec2 nrm = ref.K.pixel_to_norm(px_ref);
                    const glm::dvec3 Xc(static_cast<double>(d) * nrm.x, static_cast<double>(d) * nrm.y, -static_cast<double>(d));
                    const glm::dvec3 Xw = ref.ext.cam_to_world(Xc);
                    const glm::dvec3 Nw = glm::normalize(R_ref_T * glm::dvec3(ref_n_cam));
                    const glm::dvec3 to_cam = glm::normalize(ref.center - Xw);
                    const double view_dot = glm::dot(Nw, to_cam);
                    if (view_dot <= (is_ai ? 0.20 : 0.12)) continue;

                    int consistent = 0;
                    glm::dvec3 Xw_acc = Xw;
                    glm::dvec3 Nw_acc = Nw;
                    const double dep_tol = is_ai ? ai_depth_tol : opts.depth_consistency_rel;
                    const double rep_tol = is_ai ? ai_reproj_tol : opts.reproj_consistency_px;
                    const double min_ndot = is_ai ? 0.45 : 0.45;
                    const glm::vec3& ref_col = ref.rgb[idx];

                    for (std::size_t si : check_views) {
                        const MvsView& sv = views[si];
                        const glm::dvec3 Xs = sv.ext.world_to_cam(Xw);
                        if (Xs.z >= -1e-4) continue;
                        const glm::dvec2 ps = sv.K.project_cam(Xs);
                        const int sx = static_cast<int>(std::floor(ps.x));
                        const int sy = static_cast<int>(std::floor(ps.y));
                        if (sx < 2 || sx >= sv.w - 2 || sy < 2 || sy >= sv.h - 2) continue;
                        const std::size_t sidx = static_cast<std::size_t>(sy) * sv.w + sx;
                        if (!sv.valid_mask[sidx]) continue;

                        double d_src0 = 0.0;
                        glm::dvec3 ns_cam(0.0, 0.0, 1.0);
                        if (!is_ai) {
                            // Classical MVS points stay strictly verified by classical MVS neighbors only!
                            if (sv.score[sidx] < static_cast<float>(opts.min_zncc * 0.82)) continue;
                            d_src0 = static_cast<double>(sv.depth[sidx]);
                            ns_cam = glm::dvec3(sv.normal[sidx]);
                        } else {
                            // AI hole-fill verifies against crisp classical MVS OR calibrated AI depth in neighbor view
                            if (sv.score[sidx] >= static_cast<float>(opts.min_zncc * 0.82) && sv.depth[sidx] > 0.0f) {
                                d_src0 = static_cast<double>(sv.depth[sidx]);
                                ns_cam = glm::dvec3(sv.normal[sidx]);
                            } else if (!sv.ai_depth.empty() && sv.ai_depth[sidx] > 0.0f) {
                                d_src0 = static_cast<double>(sv.ai_depth[sidx]);
                                ns_cam = glm::dvec3(sv.ai_normal[sidx]);
                            } else {
                                continue;
                            }
                            // Photometric color check blocks occlusion leaks across foreground/background silhouettes!
                            const glm::vec3& sc_col = sv.rgb[sidx];
                            const float cdiff = std::abs(ref_col.r - sc_col.r) +
                                                std::abs(ref_col.g - sc_col.g) +
                                                std::abs(ref_col.b - sc_col.b);
                            if (cdiff > 0.30f) continue;
                        }

                        const glm::dvec3 Nw_s = glm::normalize(glm::transpose(sv.ext.R) * ns_cam);
                        if (glm::dot(Nw, Nw_s) < min_ndot) continue;

                        // Plane-interpolate d_src onto exact continuous subpixel ps to remove integer-rounding error!
                        const glm::dvec2 snrm0 = sv.K.pixel_to_norm({static_cast<double>(sx) + 0.5, static_cast<double>(sy) + 0.5});
                        const glm::dvec2 snrm = sv.K.pixel_to_norm(ps);
                        const double p_num = d_src0 * (ns_cam.x * snrm0.x + ns_cam.y * snrm0.y - ns_cam.z);
                        const double p_den = ns_cam.x * snrm.x + ns_cam.y * snrm.y - ns_cam.z;
                        const double d_src = (p_den < -1e-4)
                            ? std::clamp(p_num / p_den, static_cast<double>(sv.d_min), static_cast<double>(sv.d_max))
                            : d_src0;

                        const double d_exp = -Xs.z;
                        if (std::abs(d_src - d_exp) > dep_tol * d_exp) continue;

                        const glm::dvec3 Xw_s = sv.ext.cam_to_world({d_src * snrm.x, d_src * snrm.y, -d_src});
                        const double back_err = reprojection_error_px(ref.ext, ref.K, Xw_s, px_ref);
                        if (back_err <= rep_tol) {
                            ++consistent;
                            Xw_acc += Xw_s;
                            Nw_acc += Nw_s;
                        }
                    }

                    if (consistent < (is_ai ? req_ai_views : req_views)) continue;

                    const double inv_obs = 1.0 / static_cast<double>(consistent + 1);
                    const glm::dvec3 X_fused = Xw_acc * inv_obs;
                    if (opts.use_roi_box) {
                        if (X_fused.x < roi_min_w.x || X_fused.x > roi_max_w.x ||
                            X_fused.y < roi_min_w.y || X_fused.y > roi_max_w.y ||
                            X_fused.z < roi_min_w.z || X_fused.z > roi_max_w.z) {
                            continue;
                        }
                    }
                    const glm::dvec3 N_fused = glm::normalize(Nw_acc);

                    VoxelKey key{
                        static_cast<std::int64_t>(std::floor(X_fused.x * inv_voxel)),
                        static_cast<std::int64_t>(std::floor(X_fused.y * inv_voxel)),
                        static_cast<std::int64_t>(std::floor(X_fused.z * inv_voxel)),
                        isl_idx,
                        0
                    };
                    // Protect opposing sides of thin structures from cancelling normals in the same voxel!
                    auto it_exist = local_map.find(key);
                    if (it_exist != local_map.end() && it_exist->second.count > 0 &&
                        glm::dot(N_fused, it_exist->second.norm_sum) < 0.0) {
                        key.side = 1;
                    }
                    auto& acc = local_map[key];

                    // Strict MVS priority: never dilute a classical MVS voxel with AI fill; classical MVS replaces prior AI fill!
                    if (is_ai && acc.has_mvs) continue;
                    if (!is_ai && !acc.has_mvs && acc.count > 0) {
                        acc = VoxelAccum{};
                    }

                    const float view_cos = static_cast<float>(std::clamp(view_dot, 0.20, 1.0));
                    float w = sc * (1.0f + 0.25f * static_cast<float>(consistent)) * ref.sharpness_weight * view_cos;
                    if (is_ai) w *= 0.45f;
                    if (cls == SemanticClass::Reflective && acc.weight_sum > 1e-4f) {
                        const glm::vec3 cur_rgb = acc.col_sum / acc.weight_sum;
                        const float cur_lum = 0.299f * cur_rgb.r + 0.587f * cur_rgb.g + 0.114f * cur_rgb.b;
                        const float new_lum = 0.299f * ref.rgb[idx].r + 0.587f * ref.rgb[idx].g + 0.114f * ref.rgb[idx].b;
                        if (new_lum > cur_lum + 0.15f) w *= 0.30f;
                    }
                    acc.pos_sum += X_fused * static_cast<double>(w);
                    acc.norm_sum += N_fused * static_cast<double>(w);
                    acc.col_sum += ref.rgb[idx] * w;
                    acc.weight_sum += w;
                    acc.zncc_w_sum += sc * w;
                    acc.count += 1;
                    acc.max_consistent = std::max(acc.max_consistent, consistent);
                    if (!is_ai) acc.has_mvs = true;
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
    };

    if (fuse_threads <= 1) {
        fuse_worker(0);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(fuse_threads));
        for (int t = 0; t < fuse_threads; ++t) workers.emplace_back(fuse_worker, t);
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    if (is_cancelled(cancel_flag)) {
        res.cancelled = true;
        res.summary = "MVS denso cancelado durante la fusion.";
        return res;
    }

    // Merge thread-local voxel maps into master map
    VoxelMap voxels = std::move(thread_voxels[0]);
    for (std::size_t t = 1; t < thread_voxels.size(); ++t) {
        for (auto& [k_raw, src_acc] : thread_voxels[t]) {
            VoxelKey k = k_raw;
            auto it = voxels.find(k);
            if (it != voxels.end() && glm::dot(src_acc.norm_sum, it->second.norm_sum) < 0.0) {
                k.side = (k.side == 0) ? 1 : 0;
                it = voxels.find(k);
            }
            if (it == voxels.end()) {
                voxels.emplace(k, std::move(src_acc));
            } else {
                auto& dst = it->second;
                if (dst.has_mvs && !src_acc.has_mvs) {
                    // Classical MVS dominates AI hole-fill in the same voxel
                } else if (!dst.has_mvs && src_acc.has_mvs) {
                    dst = std::move(src_acc);
                } else {
                    dst.pos_sum += src_acc.pos_sum;
                    dst.norm_sum += src_acc.norm_sum;
                    dst.col_sum += src_acc.col_sum;
                    dst.weight_sum += src_acc.weight_sum;
                    dst.zncc_w_sum += src_acc.zncc_w_sum;
                    dst.count += src_acc.count;
                    dst.max_consistent = std::max(dst.max_consistent, src_acc.max_consistent);
                    if (!src_acc.instance_id.empty()) {
                        dst.instance_id = src_acc.instance_id;
                        dst.sem_cls = SemanticClass::Identified;
                    }
                }
            }
        }
        thread_voxels[t].clear();
    }

    // Collect fused voxel entries.
    // Note: points that already passed multi-view geometric verification (max_consistent >= 2, i.e. 3+ agreeing cameras)
    // are valid even with count == 1 at fine 4mm voxels (fixes missing outer borders & distant walls!).
    struct FusedEntry {
        glm::dvec3 pos_sum{0.0};
        glm::dvec3 norm_sum{0.0};
        glm::vec3 col_sum{0.0f};
        float weight_sum = 0.0f;
        float zncc_w_sum = 0.0f;
        int count = 0;
        bool has_mvs = true;
        std::uint32_t island_idx = 0;
        SemanticClass sem_cls = SemanticClass::Static;
        std::string instance_id;
    };

    const bool require_multi_hit_when_1view = (views.size() >= 6);
    std::vector<FusedEntry> fused;
    fused.reserve(voxels.size());
    for (auto& [k, acc] : voxels) {
        if (acc.weight_sum <= 1e-6f) continue;
        if (!acc.has_mvs && require_multi_hit_when_1view && acc.count < 2) continue;
        if (require_multi_hit_when_1view && acc.max_consistent < 2 && acc.count < 2) continue;
        fused.push_back({acc.pos_sum, acc.norm_sum, acc.col_sum, acc.weight_sum, acc.zncc_w_sum,
                         acc.count, acc.has_mvs, k.island_idx, acc.sem_cls, std::move(acc.instance_id)});
    }
    if (fused.size() < 200) {
        fused.clear();
        for (auto& [k, acc] : voxels) {
            if (acc.weight_sum <= 1e-6f) continue;
            fused.push_back({acc.pos_sum, acc.norm_sum, acc.col_sum, acc.weight_sum, acc.zncc_w_sum,
                             acc.count, acc.has_mvs, k.island_idx, acc.sem_cls, acc.instance_id});
        }
    }
    voxels.clear();

    // Iterative Spatial Uniform Voxel Coarsening (surface-area law):
    // Guarantees 100% uniform scene coverage across center, floor, walls & borders instead of dropping outer views!
    double effective_voxel_size = voxel_size;
    for (int pass = 0; pass < 3 && fused.size() > opts.max_output_points; ++pass) {
        const double ratio = static_cast<double>(fused.size()) / static_cast<double>(std::max<std::size_t>(1, opts.max_output_points));
        effective_voxel_size *= std::max(1.12, std::sqrt(ratio) * 1.05);
        const double inv_cv = 1.0 / effective_voxel_size;

        VoxelMap coarse;
        coarse.reserve(opts.max_output_points + opts.max_output_points / 4);
        for (auto& fe : fused) {
            const glm::dvec3 c = fe.pos_sum / static_cast<double>(fe.weight_sum);
            VoxelKey key{
                static_cast<std::int64_t>(std::floor(c.x * inv_cv)),
                static_cast<std::int64_t>(std::floor(c.y * inv_cv)),
                static_cast<std::int64_t>(std::floor(c.z * inv_cv)),
                fe.island_idx,
                0
            };
            auto it = coarse.find(key);
            if (it != coarse.end() && glm::dot(fe.norm_sum, it->second.norm_sum) < 0.0) {
                key.side = 1;
                it = coarse.find(key);
            }
            if (it == coarse.end()) {
                VoxelAccum acc;
                acc.pos_sum = fe.pos_sum;
                acc.norm_sum = fe.norm_sum;
                acc.col_sum = fe.col_sum;
                acc.weight_sum = fe.weight_sum;
                acc.zncc_w_sum = fe.zncc_w_sum;
                acc.count = fe.count;
                acc.has_mvs = fe.has_mvs;
                acc.sem_cls = fe.sem_cls;
                acc.instance_id = std::move(fe.instance_id);
                coarse.emplace(key, std::move(acc));
            } else {
                auto& dst = it->second;
                if (dst.has_mvs && !fe.has_mvs) {
                    // Classical MVS dominates AI hole-fill during coarsening
                } else if (!dst.has_mvs && fe.has_mvs) {
                    dst.pos_sum = fe.pos_sum;
                    dst.norm_sum = fe.norm_sum;
                    dst.col_sum = fe.col_sum;
                    dst.weight_sum = fe.weight_sum;
                    dst.zncc_w_sum = fe.zncc_w_sum;
                    dst.count = fe.count;
                    dst.has_mvs = true;
                    dst.sem_cls = fe.sem_cls;
                    dst.instance_id = std::move(fe.instance_id);
                } else {
                    dst.pos_sum += fe.pos_sum;
                    dst.norm_sum += fe.norm_sum;
                    dst.col_sum += fe.col_sum;
                    dst.weight_sum += fe.weight_sum;
                    dst.zncc_w_sum += fe.zncc_w_sum;
                    dst.count += fe.count;
                    if (!fe.instance_id.empty()) {
                        dst.instance_id = std::move(fe.instance_id);
                        dst.sem_cls = SemanticClass::Identified;
                    }
                }
            }
        }
        fused.clear();
        fused.reserve(coarse.size());
        for (auto& [k, acc] : coarse) {
            fused.push_back({acc.pos_sum, acc.norm_sum, acc.col_sum, acc.weight_sum, acc.zncc_w_sum,
                             acc.count, acc.has_mvs, k.island_idx, acc.sem_cls, std::move(acc.instance_id)});
        }
    }

    // Exact budget tie-breaker: spatially uniform 3D Morton-ordered stride keeps even coverage across the entire scene!
    if (fused.size() > opts.max_output_points && opts.max_output_points > 0) {
        glm::dvec3 bmin(1e30), bmax(-1e30);
        for (const auto& fe : fused) {
            const glm::dvec3 p = fe.pos_sum / static_cast<double>(fe.weight_sum);
            bmin = glm::min(bmin, p);
            bmax = glm::max(bmax, p);
        }
        const glm::dvec3 ext = glm::max(bmax - bmin, glm::dvec3(1e-6));
        struct MortonItem {
            std::uint32_t island_idx;
            std::uint64_t code;
            std::size_t idx;
        };
        std::vector<MortonItem> order;
        order.reserve(fused.size());
        for (std::size_t i = 0; i < fused.size(); ++i) {
            const glm::dvec3 p = fused[i].pos_sum / static_cast<double>(fused[i].weight_sum);
            const auto qx = static_cast<std::uint32_t>(std::clamp((p.x - bmin.x) / ext.x, 0.0, 1.0) * 2097151.0);
            const auto qy = static_cast<std::uint32_t>(std::clamp((p.y - bmin.y) / ext.y, 0.0, 1.0) * 2097151.0);
            const auto qz = static_cast<std::uint32_t>(std::clamp((p.z - bmin.z) / ext.z, 0.0, 1.0) * 2097151.0);
            order.push_back({fused[i].island_idx, morton3d(qx, qy, qz), i});
        }
        std::sort(order.begin(), order.end(), [](const MortonItem& a, const MortonItem& b) {
            return (a.island_idx != b.island_idx) ? (a.island_idx < b.island_idx) : (a.code < b.code);
        });
        std::vector<FusedEntry> strided;
        strided.reserve(opts.max_output_points);
        const std::size_t N_tot = order.size();
        const std::size_t M_cap = opts.max_output_points;
        for (std::size_t k = 0; k < M_cap; ++k) {
            const std::size_t pick = (k * N_tot) / M_cap;
            strided.push_back(std::move(fused[order[pick].idx]));
        }
        fused.swap(strided);
    }

    std::vector<EnvironmentPoint> out_pts;
    out_pts.reserve(fused.size());
    std::size_t ai_only_out_pts = 0;
    for (auto& fe : fused) {
        EnvironmentPoint ep;
        ep.position = fe.pos_sum / static_cast<double>(fe.weight_sum);
        const double nlen = glm::length(fe.norm_sum);
        ep.normal = (nlen > 1e-6) ? glm::vec3(fe.norm_sum / nlen) : glm::vec3(0.0f, 1.0f, 0.0f);
        ep.has_normal = true;
        ep.color = glm::clamp(fe.col_sum / fe.weight_sum, glm::vec3(0.0f), glm::vec3(1.0f));
        ep.semantic_class = fe.sem_cls;
        ep.instance_id = std::move(fe.instance_id);
        const float mean_zncc = std::clamp(fe.zncc_w_sum / fe.weight_sum, 0.0f, 1.0f);
        if (fe.has_mvs) {
            ep.confidence = std::clamp(mean_zncc * (0.65f + 0.35f * std::min(1.0f, static_cast<float>(fe.count) / 4.0f)), 0.30f, 1.0f);
        } else {
            ++ai_only_out_pts;
            ep.confidence = std::clamp(0.42f + 0.16f * std::min(1.0f, static_cast<float>(fe.count) / 5.0f), 0.38f, 0.60f);
        }
        ep.source_group_id = group.id;
        ep.island_id = island_names[fe.island_idx];
        out_pts.push_back(std::move(ep));
    }

    res.dense_points = std::move(out_pts);
    res.views_processed = views.size();
    res.ai_depth_views_calibrated = ai_views_calibrated;
    res.ai_filled_points = ai_only_out_pts;
    res.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    res.success = !res.dense_points.empty();
    if (!res.success) {
        res.error = "MVS denso no pudo fusionar puntos consistentes. Verifica que las camaras SfM tengan solapamiento.";
    } else {
        char buf[320];
        if (ai_only_out_pts > 0) {
            std::snprintf(buf, sizeof(buf),
                          "MVS denso completado: %zu puntos 3D (%zu relleno IA Depth Anything V2, %zu vistas calibradas) desde %zu vistas (voxel %.3fm, %.1fs)",
                          res.dense_points.size(), ai_only_out_pts, ai_views_calibrated, res.views_processed, effective_voxel_size, res.elapsed_seconds);
        } else {
            std::snprintf(buf, sizeof(buf),
                          "MVS denso completado: %zu puntos 3D orientados con color desde %zu vistas (voxel %.3fm, %.1fs)",
                          res.dense_points.size(), res.views_processed, effective_voxel_size, res.elapsed_seconds);
        }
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
    std::size_t roi_skipped = 0;
    for (const auto& pid : grp->photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (!ph || ph->excluded_blurry || !ph->computed_pose.has_value() || ph->file_path.empty()) continue;
        std::string iid;
        if (!grp->environment.islands.empty()) {
            auto it = photo_island.find(pid);
            if (it == photo_island.end()) continue;
            iid = it->second;
        }
        // Fast pre-decode frustum filter when 3D Focus Box (ROI) is active (skips irrelevant frames in <1 ms!)
        if (opts.use_roi_box && ph->width >= 32 && ph->height >= 32) {
            const Extrinsics ext_chk = camera_pose_to_extrinsics(*ph->computed_pose);
            IntrinsicsMatrix K_chk = resolve_photo_intrinsics(project, *ph, ph->width, ph->height);
            K_chk.k1 = 0.0;
            K_chk.k2 = 0.0;
            const RoiScreenCrop pre = compute_roi_screen_crop(
                ext_chk, K_chk, ph->width, ph->height, opts.roi_min, opts.roi_max, 64);
            if (!pre.visible) {
                ++roi_skipped;
                continue;
            }
        }
        reg_photos.push_back(ph);
        reg_islands.push_back(iid);
    }

    if (reg_photos.size() < 2) {
        res.error = opts.use_roi_box
            ? "Menos de 2 cámaras ven la Caja de Recorte 3D (ROI). Amplía o desplaza la caja sobre los objetos."
            : "Ejecuta 'Calcular SfM' primero (se necesitan al menos 2 camaras calculadas visibles).";
        return res;
    }

    // Observe 1.5 Smart MVS Keyframe Selection:
    // On dense 150-600 frame videos, selects the geometrically most diverse + sharpest keyframes per island
    // before JPEG decoding (3-4x faster PatchMatch + Depth V2 with richer baselines; 4K texture still uses ALL frames!).
    std::size_t pruned_keyframes = 0;
    if (opts.max_reference_views > 0 && reg_photos.size() > static_cast<std::size_t>(opts.max_reference_views)) {
        const std::size_t target_k = static_cast<std::size_t>(std::max(8, opts.max_reference_views));
        std::unordered_map<std::string, std::vector<std::size_t>> by_isl;
        std::vector<std::string> isl_order;
        for (std::size_t i = 0; i < reg_photos.size(); ++i) {
            auto& vec = by_isl[reg_islands[i]];
            if (vec.empty()) isl_order.push_back(reg_islands[i]);
            vec.push_back(i);
        }

        std::vector<std::size_t> kept_indices;
        kept_indices.reserve(target_k);
        const std::size_t total_n = reg_photos.size();

        for (const auto& iid : isl_order) {
            const auto& idxs = by_isl[iid];
            const std::size_t m = idxs.size();
            const std::size_t quota = std::min(
                m,
                std::max<std::size_t>(std::min<std::size_t>(m, 8u),
                                      static_cast<std::size_t>(std::llround(static_cast<double>(target_k) * static_cast<double>(m) / static_cast<double>(total_n)))));
            if (quota >= m) {
                kept_indices.insert(kept_indices.end(), idxs.begin(), idxs.end());
                continue;
            }

            // Compute normalized position + forward orientation + sharpness score per camera in this island
            std::vector<glm::dvec3> pos(m);
            std::vector<glm::dvec3> fwd(m);
            std::vector<double> sharp(m, 1.0);
            glm::dvec3 pmin(1e30), pmax(-1e30);
            double max_sh = 1.0;
            for (std::size_t j = 0; j < m; ++j) {
                const Photo* ph = reg_photos[idxs[j]];
                pos[j] = ph->computed_pose->position;
                fwd[j] = ph->computed_pose->forward();
                sharp[j] = (ph->sharpness_score > 0.0) ? ph->sharpness_score : 80.0;
                max_sh = std::max(max_sh, sharp[j]);
                pmin = glm::min(pmin, pos[j]);
                pmax = glm::max(pmax, pos[j]);
            }
            const double span = std::max(0.25, glm::length(pmax - pmin));
            const double inv_span = 1.0 / span;
            auto pose_dist = [&](std::size_t a, std::size_t b) noexcept -> double {
                const double dp = glm::length(pos[a] - pos[b]) * inv_span;
                const double da = glm::length(fwd[a] - fwd[b]) * 0.45;
                return std::sqrt(dp * dp + da * da);
            };

            // Seed with sharpest camera
            std::size_t first = 0;
            for (std::size_t j = 1; j < m; ++j) {
                if (sharp[j] > sharp[first]) first = j;
            }
            std::vector<std::uint8_t> chosen(m, 0u);
            std::vector<double> min_d(m, 1e30);
            chosen[first] = 1u;
            kept_indices.push_back(idxs[first]);
            for (std::size_t j = 0; j < m; ++j) min_d[j] = pose_dist(j, first);

            for (std::size_t step = 1; step < quota; ++step) {
                std::size_t best_j = m;
                double best_val = -1.0;
                for (std::size_t j = 0; j < m; ++j) {
                    if (chosen[j]) continue;
                    const double sh_bonus = 0.78 + 0.22 * std::clamp(sharp[j] / max_sh, 0.0, 1.0);
                    const double val = min_d[j] * sh_bonus;
                    if (val > best_val) {
                        best_val = val;
                        best_j = j;
                    }
                }
                if (best_j >= m) break;
                chosen[best_j] = 1u;
                kept_indices.push_back(idxs[best_j]);
                for (std::size_t j = 0; j < m; ++j) {
                    if (!chosen[j]) {
                        const double d = pose_dist(j, best_j);
                        if (d < min_d[j]) min_d[j] = d;
                    }
                }
            }
        }

        std::sort(kept_indices.begin(), kept_indices.end());
        std::vector<const Photo*> filt_photos;
        std::vector<std::string> filt_islands;
        filt_photos.reserve(kept_indices.size());
        filt_islands.reserve(kept_indices.size());
        for (std::size_t ki : kept_indices) {
            filt_photos.push_back(reg_photos[ki]);
            filt_islands.push_back(reg_islands[ki]);
        }
        pruned_keyframes = reg_photos.size() - filt_photos.size();
        reg_photos.swap(filt_photos);
        reg_islands.swap(filt_islands);
    }

    report_prog(progress, 0.02f, opts.use_roi_box ? "Cargando vistas ROI 3D" : "Cargando vistas MVS",
                "0 / " + std::to_string(reg_photos.size()));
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
                                oriented.data(), ow, oh, project, ph, group_id, reg_islands[i], opts.max_image_dim, &opts);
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
                        opts.use_roi_box ? "Cargando vistas ROI 3D" : "Cargando vistas MVS",
                        std::to_string(c) + " / " + std::to_string(reg_photos.size()));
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
        else if (opts.use_roi_box) ++roi_skipped;
    }

    MvsDenseResult out = run_patchmatch_mvs_core(project, *grp, views, opts, cancel_flag, progress);
    out.views_skipped_outside_roi = roi_skipped;
    out.views_pruned_keyframes = pruned_keyframes;
    if (pruned_keyframes > 0) {
        out.logs.insert(out.logs.begin(),
                        "Keyframes MVS optimizados: " + std::to_string(views.size()) + " vistas clave mas nitidas/espaciadas (" +
                        std::to_string(pruned_keyframes) + " frames redundantes omitidos; textura UV sigue usando todas).");
    }
    if (opts.use_roi_box) {
        out.logs.insert(out.logs.begin(),
                        "Zona 3D (ROI): " + std::to_string(views.size()) + " vistas enfocadas a resolución nativa (" +
                        std::to_string(roi_skipped) + " cámaras fuera de la caja omitidas).");
    }
    return out;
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
    std::size_t roi_skipped = 0;
    for (const auto& img : images) {
        const Photo* ph = project.find_photo(img.photo_id);
        if (!ph || ph->excluded_blurry || !ph->computed_pose.has_value() || !img.rgba) continue;
        const std::string iid = photo_island.count(ph->id) ? photo_island[ph->id] : std::string{};
        if (!opts.target_island_id.empty() && iid != opts.target_island_id) continue;
        MvsView v = build_mvs_view_from_rgba(img.rgba, img.width, img.height, project, *ph, group_id, iid, opts.max_image_dim, &opts);
        if (v.w >= 32 && v.h >= 32) views.push_back(std::move(v));
        else if (opts.use_roi_box) ++roi_skipped;
    }

    MvsDenseResult out = run_patchmatch_mvs_core(project, *grp, views, opts, cancel_flag, progress);
    out.views_skipped_outside_roi = roi_skipped;
    return out;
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
