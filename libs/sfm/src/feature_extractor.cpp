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

constexpr float kPiF = 3.14159265358979323846f;
constexpr float kTwoPiF = 6.28318530717958647692f;

// Deterministic sparse +/-1 random projection table mapping 128-D RootSIFT -> 256-bit SimHash
// for sub-millisecond coarse visual loop-closure pre-filtering!
struct SimHashBit {
    std::uint8_t idx[8];
    std::int8_t sgn[8];
};

const std::array<SimHashBit, 256>& simhash_table() {
    static const std::array<SimHashBit, 256> kTable = []() {
        std::array<SimHashBit, 256> tbl{};
        std::uint32_t rng = 0x51F72026u;
        auto next_u = [&]() -> std::uint32_t {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        for (std::size_t b = 0; b < 256; ++b) {
            for (int k = 0; k < 8; ++k) {
                tbl[b].idx[k] = static_cast<std::uint8_t>(next_u() & 127u);
                tbl[b].sgn[k] = (k < 4) ? static_cast<std::int8_t>(1) : static_cast<std::int8_t>(-1);
            }
        }
        return tbl;
    }();
    return kTable;
}

std::array<std::uint64_t, 4> compute_simhash(const std::array<std::uint8_t, 128>& desc) noexcept {
    const auto& tbl = simhash_table();
    std::array<std::uint64_t, 4> sig{0, 0, 0, 0};
    for (std::size_t b = 0; b < 256; ++b) {
        int acc = 0;
        const auto& row = tbl[b];
        for (int k = 0; k < 8; ++k) {
            acc += static_cast<int>(row.sgn[k]) * static_cast<int>(desc[row.idx[k]]);
        }
        if (acc > 0) {
            sig[b >> 6] |= (1ull << (b & 63u));
        }
    }
    return sig;
}

std::vector<float> gaussian_blur_sigma(const std::vector<float>& src, int w, int h, float sigma) {
    if (sigma < 0.25f) return src;
    const int rad = std::clamp(static_cast<int>(std::ceil(3.0f * sigma)), 1, 16);
    std::vector<float> kern(static_cast<std::size_t>(2 * rad + 1));
    const float inv_2s2 = 1.0f / (2.0f * sigma * sigma);
    float sum = 0.0f;
    for (int d = -rad; d <= rad; ++d) {
        const float val = std::exp(-static_cast<float>(d * d) * inv_2s2);
        kern[static_cast<std::size_t>(d + rad)] = val;
        sum += val;
    }
    for (float& v : kern) v /= sum;

    std::vector<float> tmp(static_cast<std::size_t>(w) * h, 0.0f);
    std::vector<float> dst(static_cast<std::size_t>(w) * h, 0.0f);

    for (int y = 0; y < h; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int d = -rad; d <= rad; ++d) {
                const int sx = std::clamp(x + d, 0, w - 1);
                acc += src[row + static_cast<std::size_t>(sx)] * kern[static_cast<std::size_t>(d + rad)];
            }
            tmp[row + static_cast<std::size_t>(x)] = acc;
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int d = -rad; d <= rad; ++d) {
                const int sy = std::clamp(y + d, 0, h - 1);
                acc += tmp[static_cast<std::size_t>(sy) * w + static_cast<std::size_t>(x)] *
                       kern[static_cast<std::size_t>(d + rad)];
            }
            dst[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] = acc;
        }
    }
    return dst;
}

std::vector<float> downsample_half(const std::vector<float>& src, int sw, int sh, int& dw, int& dh) {
    dw = std::max(1, sw / 2);
    dh = std::max(1, sh / 2);
    std::vector<float> dst(static_cast<std::size_t>(dw) * dh, 0.0f);
    for (int y = 0; y < dh; ++y) {
        const int sy = std::min(y * 2, sh - 1);
        for (int x = 0; x < dw; ++x) {
            const int sx = std::min(x * 2, sw - 1);
            dst[static_cast<std::size_t>(y) * dw + x] = src[static_cast<std::size_t>(sy) * sw + sx];
        }
    }
    return dst;
}

// Adaptive Low-Light Shadow Lift + 8x8 Tile Clip-Limited CLAHE (matching luminance ONLY).
// Auto-gates strictly on dark / heavy-shadow frames (mean < 95 or p25 < 35) so daylight scenes are untouched.
void enhance_low_light_gray(std::vector<float>& gray, int w, int h) {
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
    if (mean >= 95.0f && p25 >= 35) return; // Well-lit scene: leave 100% untouched

    const float dark_factor = std::clamp((95.0f - mean) / 60.0f, 0.0f, 1.0f);
    const float shadow_factor = std::clamp((35.0f - static_cast<float>(p25)) / 30.0f, 0.0f, 1.0f);
    const float strength = std::clamp(std::max(dark_factor, 0.75f * shadow_factor), 0.25f, 0.92f);
    const float gamma = 1.0f - 0.36f * strength; // [0.64 .. 0.91]

    // Step 1: Noise-floor protected shadow lift (suppresses dead black ISO floor <= 4)
    std::vector<std::uint8_t> lifted(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float v = std::clamp(gray[i], 0.0f, 255.0f);
        if (v <= 4.0f) {
            lifted[i] = static_cast<std::uint8_t>(v);
        } else {
            const float norm = (v - 4.0f) / 251.0f;
            const float lv = 4.0f + 251.0f * std::pow(norm, gamma);
            lifted[i] = static_cast<std::uint8_t>(std::clamp(lv + 0.5f, 0.0f, 255.0f));
        }
    }

    // Step 2: 8x8 Tile CLAHE (clip limit 2.2) with smooth bilinear tile interpolation
    constexpr int kTiles = 8;
    constexpr int kBins = 64; // 64 bins = 4 gray levels/bin, super fast & naturally smooths low-light ISO grain!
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
            const int clip = std::max(1, static_cast<int>(std::round(2.2 * static_cast<double>(cnt) / static_cast<double>(kBins))));
            int excess = 0;
            for (int b = 0; b < kBins; ++b) {
                if (th[static_cast<std::size_t>(b)] > clip) {
                    excess += th[static_cast<std::size_t>(b)] - clip;
                    th[static_cast<std::size_t>(b)] = clip;
                }
            }
            const int add_all = excess / kBins;
            const int rem = excess - add_all * kBins;
            for (int b = 0; b < kBins; ++b) {
                th[static_cast<std::size_t>(b)] += add_all + (b < rem ? 1 : 0);
            }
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
            // Smoothly blend lifted+CLAHE with original lifted gray (preserves SNR in very dark pixels)
            const float raw_l = static_cast<float>(lifted[idx]);
            const float noise_gate = std::clamp((gray[idx] - 5.0f) / 14.0f, 0.0f, 1.0f);
            const float blend = strength * 0.72f * noise_gate;
            gray[idx] = std::clamp(raw_l * (1.0f - blend) + eq * blend, 0.0f, 255.0f);
        }
    }
}

// Anti-aliased area/box downsampling for shrinking high-res phone images without Moire aliasing
std::vector<float> downsample_area_gray(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
    std::vector<float> dst(static_cast<std::size_t>(dw) * dh, 0.0f);
    const float sx_ratio = static_cast<float>(sw) / static_cast<float>(dw);
    const float sy_ratio = static_cast<float>(sh) / static_cast<float>(dh);

    if (sx_ratio <= 1.25f && sy_ratio <= 1.25f) {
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

    for (int y = 0; y < dh; ++y) {
        const float y0_f = static_cast<float>(y) * sy_ratio;
        const float y1_f = static_cast<float>(y + 1) * sy_ratio;
        const int iy0 = std::clamp(static_cast<int>(std::floor(y0_f)), 0, sh - 1);
        const int iy1 = std::clamp(static_cast<int>(std::ceil(y1_f)) - 1, iy0, sh - 1);

        for (int x = 0; x < dw; ++x) {
            const float x0_f = static_cast<float>(x) * sx_ratio;
            const float x1_f = static_cast<float>(x + 1) * sx_ratio;
            const int ix0 = std::clamp(static_cast<int>(std::floor(x0_f)), 0, sw - 1);
            const int ix1 = std::clamp(static_cast<int>(std::ceil(x1_f)) - 1, ix0, sw - 1);

            float sum = 0.0f;
            float wsum = 0.0f;
            for (int sy = iy0; sy <= iy1; ++sy) {
                const float wy = std::min(y1_f, static_cast<float>(sy + 1)) - std::max(y0_f, static_cast<float>(sy));
                if (wy <= 0.0f) continue;
                const std::size_t row = static_cast<std::size_t>(sy) * sw;
                for (int sx = ix0; sx <= ix1; ++sx) {
                    const float wx = std::min(x1_f, static_cast<float>(sx + 1)) - std::max(x0_f, static_cast<float>(sx));
                    if (wx <= 0.0f) continue;
                    const float w = wx * wy;
                    sum += src[row + static_cast<std::size_t>(sx)] * w;
                    wsum += w;
                }
            }
            dst[static_cast<std::size_t>(y) * dw + x] = (wsum > 1e-6f) ? (sum / wsum) : 0.0f;
        }
    }
    return dst;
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
                                 LayerBits& out_bits,
                                 std::string& out_inst) {
    out_cls = project.effective_default_class(group_id);
    out_bits = 0;
    out_inst.clear();

    if (!photo.bitmap_mask.empty()) {
        out_bits = photo.bitmap_mask.layer_bits_at_uv(u, v);
        if (const auto cls_opt = photo.bitmap_mask.class_at_uv(u, v)) {
            out_cls = *cls_opt;
        }
        out_inst = std::string(photo.bitmap_mask.instance_id_at_uv(u, v));
        return;
    }

    for (const auto& reg : photo.regions) {
        if (point_in_polygon_uv(reg.polygon_uv, u, v)) {
            out_cls = reg.semantic_class;
            if (is_modifier_class(reg.semantic_class)) {
                out_bits |= semantic_class_bit(reg.semantic_class);
            } else {
                out_bits = (out_bits & ~kBaseClassBitMask) | semantic_class_bit(reg.semantic_class);
            }
            if (!reg.instance_id.empty()) out_inst = reg.instance_id;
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

// Compute 128-D RootSIFT descriptor at (x, y, sigma_oct, angle) on precomputed gradient magnitude/orientation maps.
std::array<std::uint8_t, 128> build_rootsift_descriptor(
    const std::vector<float>& grad_mag,
    const std::vector<float>& grad_ori,
    int w,
    int h,
    float x,
    float y,
    float sigma_oct,
    float angle) {
    float hist[4][4][8]{};

    const float ca = std::cos(-angle);
    const float sa = std::sin(-angle);
    const float hist_width = 3.0f * sigma_oct;
    const int rad = std::clamp(static_cast<int>(std::round(hist_width * 1.41421356f * 2.5f)), 4, 40);
    const int ix0 = static_cast<int>(std::round(x));
    const int iy0 = static_cast<int>(std::round(y));

    for (int dy = -rad; dy <= rad; ++dy) {
        const int py = iy0 + dy;
        if (py < 1 || py >= h - 1) continue;
        const float fdy = static_cast<float>(py) - y;
        const std::size_t row = static_cast<std::size_t>(py) * w;

        for (int dx = -rad; dx <= rad; ++dx) {
            const int px = ix0 + dx;
            if (px < 1 || px >= w - 1) continue;
            const float fdx = static_cast<float>(px) - x;

            const float rx = (fdx * ca - fdy * sa) / hist_width;
            const float ry = (fdx * sa + fdy * ca) / hist_width;
            const float cbin = rx + 1.5f;
            const float rbin = ry + 1.5f;
            if (rbin <= -1.0f || rbin >= 4.0f || cbin <= -1.0f || cbin >= 4.0f) continue;

            const float mag = grad_mag[row + static_cast<std::size_t>(px)];
            if (mag <= 1e-6f) continue;
            float ori = grad_ori[row + static_cast<std::size_t>(px)] - angle;
            while (ori < 0.0f) ori += kTwoPiF;
            while (ori >= kTwoPiF) ori -= kTwoPiF;

            const float obin = ori * (8.0f / kTwoPiF);
            const float weight = mag * std::exp(-0.125f * (rx * rx + ry * ry));

            const int r0 = static_cast<int>(std::floor(rbin));
            const int c0 = static_cast<int>(std::floor(cbin));
            const int o0 = static_cast<int>(std::floor(obin));
            const float dr = rbin - static_cast<float>(r0);
            const float dc = cbin - static_cast<float>(c0);
            const float do_ = obin - static_cast<float>(o0);

            for (int rr = 0; rr <= 1; ++rr) {
                const int rb = r0 + rr;
                if (rb < 0 || rb >= 4) continue;
                const float wr = (rr == 0) ? (1.0f - dr) : dr;
                for (int cc = 0; cc <= 1; ++cc) {
                    const int cb = c0 + cc;
                    if (cb < 0 || cb >= 4) continue;
                    const float wrc = weight * wr * ((cc == 0) ? (1.0f - dc) : dc);
                    const int ob0 = (o0 & 7);
                    const int ob1 = ((o0 + 1) & 7);
                    hist[rb][cb][ob0] += wrc * (1.0f - do_);
                    hist[rb][cb][ob1] += wrc * do_;
                }
            }
        }
    }

    float vec[128];
    float norm2 = 0.0f;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            for (int o = 0; o < 8; ++o) {
                const int idx = (r * 4 + c) * 8 + o;
                const float v = hist[r][c][o];
                vec[idx] = v;
                norm2 += v * v;
            }
        }
    }

    // Standard SIFT L2 normalize -> clip at 0.2 -> L2 normalize
    if (norm2 > 1e-12f) {
        const float inv = 1.0f / std::sqrt(norm2);
        float norm2_c = 0.0f;
        for (float& v : vec) {
            v = std::min(0.2f, v * inv);
            norm2_c += v * v;
        }
        if (norm2_c > 1e-12f) {
            const float inv_c = 1.0f / std::sqrt(norm2_c);
            for (float& v : vec) v *= inv_c;
        }
    }

    // RootSIFT (Arandjelovic & Zisserman): L1-normalize -> sqrt -> L2-normalize -> uint8 [0..255]
    float l1 = 0.0f;
    for (float v : vec) l1 += std::max(0.0f, v);
    if (l1 > 1e-12f) {
        float l2_sq = 0.0f;
        for (float& v : vec) {
            v = std::sqrt(std::max(0.0f, v) / l1);
            l2_sq += v * v;
        }
        if (l2_sq > 1e-12f) {
            const float inv = 1.0f / std::sqrt(l2_sq);
            for (float& v : vec) v *= inv;
        }
    }

    std::array<std::uint8_t, 128> out{};
    for (std::size_t i = 0; i < 128; ++i) {
        out[i] = static_cast<std::uint8_t>(std::clamp(std::round(vec[i] * 512.0f), 0.0f, 255.0f));
    }
    return out;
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
    // Always use actual oriented RGBA pixel dimensions so keypoints & intrinsics have exact 1:1 square pixels!
    out.orig_width = img_w;
    out.orig_height = img_h;
    if (!rgba || img_w < 32 || img_h < 32) return out;

    // Convert RGBA -> grayscale [0..255] and cap working resolution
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
        base_gray = downsample_area_gray(full_gray, img_w, img_h, base_w, base_h);
    } else {
        base_gray = std::move(full_gray);
    }

    // Rescue RootSIFT keypoints in dark/night interiors without altering daylight scenes
    enhance_low_light_gray(base_gray, base_w, base_h);

    const int S = std::clamp(opts.scales_per_octave, 2, 4);
    const int num_octaves = std::clamp(opts.num_octaves, 1, 5);
    const float sigma0 = 1.6f;
    const float k_factor = std::pow(2.0f, 1.0f / static_cast<float>(S));
    static constexpr float kOctaveWeights[5] = {0.42f, 0.30f, 0.18f, 0.08f, 0.02f};

    std::vector<FeatureKeypoint> all_kps;
    all_kps.reserve(static_cast<std::size_t>(opts.max_keypoints) + 128);

    // Initial base image blurred to sigma0 (assuming input pixel blur ~0.5)
    std::vector<float> oct_base = gaussian_blur_sigma(base_gray, base_w, base_h, std::sqrt(sigma0 * sigma0 - 0.25f));
    int ow = base_w;
    int oh = base_h;
    float oct_scale = 1.0f;

    for (int oct = 0; oct < num_octaves; ++oct) {
        if (ow < 40 || oh < 40) break;

        // Build S + 3 Gaussian levels and S + 2 DoG levels
        const int n_gauss = S + 3;
        std::vector<std::vector<float>> G(static_cast<std::size_t>(n_gauss));
        std::vector<float> sigmas(static_cast<std::size_t>(n_gauss), sigma0);
        G[0] = oct_base;
        for (int s = 1; s < n_gauss; ++s) {
            const float prev_s = sigmas[static_cast<std::size_t>(s - 1)];
            const float cur_s = prev_s * k_factor;
            const float inc_s = std::sqrt(std::max(0.01f, cur_s * cur_s - prev_s * prev_s));
            sigmas[static_cast<std::size_t>(s)] = cur_s;
            G[static_cast<std::size_t>(s)] = gaussian_blur_sigma(G[static_cast<std::size_t>(s - 1)], ow, oh, inc_s);
        }

        const int n_dog = S + 2;
        std::vector<std::vector<float>> D(static_cast<std::size_t>(n_dog),
                                          std::vector<float>(static_cast<std::size_t>(ow) * oh, 0.0f));
        for (int s = 0; s < n_dog; ++s) {
            const auto& g0 = G[static_cast<std::size_t>(s)];
            const auto& g1 = G[static_cast<std::size_t>(s + 1)];
            auto& d = D[static_cast<std::size_t>(s)];
            for (std::size_t i = 0; i < d.size(); ++i) {
                d[i] = g1[i] - g0[i];
            }
        }

        // Precompute gradient magnitude & orientation maps for scales 1..S
        std::vector<std::vector<float>> gmag(static_cast<std::size_t>(n_gauss));
        std::vector<std::vector<float>> gori(static_cast<std::size_t>(n_gauss));
        for (int s = 1; s <= S; ++s) {
            const auto& img = G[static_cast<std::size_t>(s)];
            auto& mg = gmag[static_cast<std::size_t>(s)];
            auto& og = gori[static_cast<std::size_t>(s)];
            mg.assign(static_cast<std::size_t>(ow) * oh, 0.0f);
            og.assign(static_cast<std::size_t>(ow) * oh, 0.0f);
            for (int y = 1; y < oh - 1; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * ow;
                for (int x = 1; x < ow - 1; ++x) {
                    const float gx = 0.5f * (img[row + x + 1] - img[row + x - 1]);
                    const float gy = 0.5f * (img[row + ow + x] - img[row - ow + x]);
                    mg[row + x] = std::sqrt(gx * gx + gy * gy);
                    float ang = std::atan2(gy, gx);
                    if (ang < 0.0f) ang += kTwoPiF;
                    og[row + x] = ang;
                }
            }
        }

        // Grid-distributed 3D DoG extrema detection
        constexpr int kGridX = 16;
        constexpr int kGridY = 12;
        struct RawExtremum {
            float x, y;
            int s;
            float sigma_oct;
            float response;
        };
        std::array<std::vector<RawExtremum>, kGridX * kGridY> cells;

        const float contrast_thresh = 1.8f; // Captures fine indoor furniture/wall texture for higher SfM recall
        const int border = 6;

        for (int s = 1; s <= S; ++s) {
            const auto& dm = D[static_cast<std::size_t>(s - 1)];
            const auto& dc = D[static_cast<std::size_t>(s)];
            const auto& dp = D[static_cast<std::size_t>(s + 1)];

            for (int y = border; y < oh - border; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * ow;
                for (int x = border; x < ow - border; ++x) {
                    const float v = dc[row + x];
                    if (std::abs(v) < contrast_thresh) continue;

                    const bool is_pos = (v > 0.0f);
                    bool extremum = true;
                    for (int dy = -1; dy <= 1 && extremum; ++dy) {
                        const std::size_t rr = static_cast<std::size_t>(y + dy) * ow;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const std::size_t idx = rr + static_cast<std::size_t>(x + dx);
                            if (is_pos) {
                                if (dm[idx] >= v || dp[idx] >= v) { extremum = false; break; }
                                if ((dx != 0 || dy != 0) && dc[idx] >= v) { extremum = false; break; }
                            } else {
                                if (dm[idx] <= v || dp[idx] <= v) { extremum = false; break; }
                                if ((dx != 0 || dy != 0) && dc[idx] <= v) { extremum = false; break; }
                            }
                        }
                    }
                    if (!extremum) continue;

                    // Edge rejection via 2x2 Hessian curvature ratio (r = 10 -> (r+1)^2 / r = 12.1)
                    const float dxx = dc[row + x + 1] - 2.0f * v + dc[row + x - 1];
                    const float dyy = dc[row + ow + x] - 2.0f * v + dc[row - ow + x];
                    const float dxy = 0.25f * (dc[row + ow + x + 1] - dc[row + ow + x - 1] -
                                               dc[row - ow + x + 1] + dc[row - ow + x - 1]);
                    const float tr = dxx + dyy;
                    const float det = dxx * dyy - dxy * dxy;
                    if (det <= 1e-6f || (tr * tr * 10.0f) >= (121.0f * det)) continue;

                    // Subpixel quadratic refinement in x, y, s
                    const float gx = 0.5f * (dc[row + x + 1] - dc[row + x - 1]);
                    const float gy = 0.5f * (dc[row + ow + x] - dc[row - ow + x]);
                    const float gs = 0.5f * (dp[row + x] - dm[row + x]);
                    const float dss = dp[row + x] - 2.0f * v + dm[row + x];

                    float sub_x = static_cast<float>(x);
                    float sub_y = static_cast<float>(y);
                    float sub_s = static_cast<float>(s);
                    if (std::abs(dxx) > 1e-4f) sub_x += std::clamp(-gx / dxx, -0.5f, 0.5f);
                    if (std::abs(dyy) > 1e-4f) sub_y += std::clamp(-gy / dyy, -0.5f, 0.5f);
                    if (std::abs(dss) > 1e-4f) sub_s += std::clamp(-gs / dss, -0.5f, 0.5f);

                    const float peak_val = std::abs(v + 0.5f * (gx * (sub_x - x) + gy * (sub_y - y) + gs * (sub_s - s)));
                    if (peak_val < contrast_thresh) continue;

                    const float sig_oct = sigma0 * std::pow(2.0f, sub_s / static_cast<float>(S));
                    const int gx_i = std::clamp((x * kGridX) / ow, 0, kGridX - 1);
                    const int gy_i = std::clamp((y * kGridY) / oh, 0, kGridY - 1);
                    cells[static_cast<std::size_t>(gy_i * kGridX + gx_i)].push_back({sub_x, sub_y, s, sig_oct, peak_val});
                }
            }
        }

        const int oct_budget = std::max(80, static_cast<int>(std::round(static_cast<float>(opts.max_keypoints) * kOctaveWeights[oct])));
        const int per_cell = std::max(2, (oct_budget + kGridX * kGridY - 1) / (kGridX * kGridY));
        std::vector<FeatureKeypoint> oct_kps;
        oct_kps.reserve(static_cast<std::size_t>(oct_budget) + 64);

        for (auto& cell : cells) {
            if (cell.empty()) continue;
            if (static_cast<int>(cell.size()) > per_cell) {
                std::partial_sort(cell.begin(), cell.begin() + per_cell, cell.end(),
                                  [](const RawExtremum& a, const RawExtremum& b) { return a.response > b.response; });
                cell.resize(static_cast<std::size_t>(per_cell));
            }

            for (const auto& e : cell) {
                // Exact subsampled octave-to-base coordinate mapping: downsample_half samples src[2*y, 2*x],
                // so octave pixel e sits at base_gray coordinate (e.x * oct_scale, e.y * oct_scale) with pixel center +0.5!
                const float u = (e.x * oct_scale + 0.5f) / static_cast<float>(base_w);
                const float v = (e.y * oct_scale + 0.5f) / static_cast<float>(base_h);
                if (u <= 0.0f || u >= 1.0f || v <= 0.0f || v >= 1.0f) continue;

                // Rule R-05: Query multi-layer bit-tensor & compose orthogonal policies (e.g. Ground|Reflective) right at extraction!
                SemanticClass cls = SemanticClass::Static;
                LayerBits lbits = 0;
                std::string inst_id;
                query_photo_semantics_at_uv(project, photo, group_id, u, v, cls, lbits, inst_id);
                const auto pol = project.effective_policy_for_bits(group_id, lbits);
                if (pol.sfm_intra_group == SfmUsage::Exclude) {
                    continue;
                }

                // 36-bin dominant gradient orientation histogram
                const auto& mg = gmag[static_cast<std::size_t>(e.s)];
                const auto& og = gori[static_cast<std::size_t>(e.s)];
                float ohist[36]{};
                const float sig_ori = 1.5f * e.sigma_oct;
                const int orad = std::clamp(static_cast<int>(std::round(3.0f * sig_ori)), 3, 18);
                const float inv_2s2 = 1.0f / (2.0f * sig_ori * sig_ori);
                const int ix = static_cast<int>(std::round(e.x));
                const int iy = static_cast<int>(std::round(e.y));

                for (int dy = -orad; dy <= orad; ++dy) {
                    const int py = iy + dy;
                    if (py < 1 || py >= oh - 1) continue;
                    const std::size_t rr = static_cast<std::size_t>(py) * ow;
                    for (int dx = -orad; dx <= orad; ++dx) {
                        const int px = ix + dx;
                        if (px < 1 || px >= ow - 1) continue;
                        const float r2 = static_cast<float>(dx * dx + dy * dy);
                        if (r2 > static_cast<float>(orad * orad)) continue;
                        const float w = mg[rr + static_cast<std::size_t>(px)] * std::exp(-r2 * inv_2s2);
                        int bin = static_cast<int>(std::floor(og[rr + static_cast<std::size_t>(px)] * (36.0f / kTwoPiF))) % 36;
                        if (bin < 0) bin += 36;
                        ohist[bin] += w;
                    }
                }

                // Smooth orientation histogram twice
                for (int sm = 0; sm < 2; ++sm) {
                    float tmp[36];
                    for (int b = 0; b < 36; ++b) {
                        tmp[b] = (ohist[(b + 35) % 36] + ohist[b] + ohist[(b + 1) % 36]) / 3.0f;
                    }
                    std::copy(std::begin(tmp), std::end(tmp), std::begin(ohist));
                }

                float max_h = 0.0f;
                int best_b = 0;
                for (int b = 0; b < 36; ++b) {
                    if (ohist[b] > max_h) {
                        max_h = ohist[b];
                        best_b = b;
                    }
                }
                if (max_h <= 1e-6f) continue;

                // Collect dominant peak + up to 1 strong secondary peak (>= 80% of max)
                std::vector<float> peak_angles;
                peak_angles.reserve(2);
                auto emit_bin = [&](int b) {
                    const float vl = ohist[(b + 35) % 36];
                    const float vc = ohist[b];
                    const float vr = ohist[(b + 1) % 36];
                    const float denom = vl - 2.0f * vc + vr;
                    float sub_b = static_cast<float>(b);
                    if (std::abs(denom) > 1e-6f) sub_b += std::clamp(0.5f * (vl - vr) / denom, -0.5f, 0.5f);
                    float ang = (sub_b + 0.5f) * (kTwoPiF / 36.0f);
                    while (ang < 0.0f) ang += kTwoPiF;
                    while (ang >= kTwoPiF) ang -= kTwoPiF;
                    peak_angles.push_back(ang);
                };
                emit_bin(best_b);
                int second_b = -1;
                float second_h = 0.80f * max_h;
                for (int b = 0; b < 36; ++b) {
                    if (b == best_b) continue;
                    const float vc = ohist[b];
                    if (vc >= second_h && vc > ohist[(b + 35) % 36] && vc > ohist[(b + 1) % 36]) {
                        second_h = vc;
                        second_b = b;
                    }
                }
                if (second_b >= 0) emit_bin(second_b);

                const int ox = std::clamp(static_cast<int>(std::round(u * static_cast<float>(img_w - 1))), 0, img_w - 1);
                const int oy = std::clamp(static_cast<int>(std::round(v * static_cast<float>(img_h - 1))), 0, img_h - 1);
                const std::size_t ci = (static_cast<std::size_t>(oy) * img_w + ox) * 4;
                const glm::vec3 rgb(rgba[ci + 0] / 255.0f, rgba[ci + 1] / 255.0f, rgba[ci + 2] / 255.0f);

                for (float ang : peak_angles) {
                    FeatureKeypoint kp;
                    kp.px = {static_cast<double>(u) * static_cast<double>(out.orig_width),
                             static_cast<double>(v) * static_cast<double>(out.orig_height)};
                    kp.scale = e.sigma_oct * oct_scale;
                    kp.angle_rad = ang;
                    kp.response = e.response;
                    kp.color_rgb = rgb;
                    kp.semantic_class = cls;
                    kp.instance_id = inst_id;
                    kp.sift_desc = build_rootsift_descriptor(mg, og, ow, oh, e.x, e.y, e.sigma_oct, ang);
                    kp.binary_sig = compute_simhash(kp.sift_desc);
                    oct_kps.push_back(std::move(kp));
                }
            }
        }

        if (static_cast<int>(oct_kps.size()) > oct_budget) {
            std::partial_sort(oct_kps.begin(), oct_kps.begin() + oct_budget, oct_kps.end(),
                              [](const FeatureKeypoint& a, const FeatureKeypoint& b) { return a.response > b.response; });
            oct_kps.resize(static_cast<std::size_t>(oct_budget));
        }
        all_kps.insert(all_kps.end(),
                       std::make_move_iterator(oct_kps.begin()),
                       std::make_move_iterator(oct_kps.end()));

        // Prepare next octave base from G[S] (exact 2*sigma0) downsampled 2x
        int nw = 0, nh = 0;
        oct_base = downsample_half(G[static_cast<std::size_t>(S)], ow, oh, nw, nh);
        ow = nw;
        oh = nh;
        oct_scale *= 2.0f;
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

int sift_l2_sq_dist(const std::array<std::uint8_t, 128>& a,
                    const std::array<std::uint8_t, 128>& b) noexcept {
    int sum = 0;
    for (std::size_t i = 0; i < 128; ++i) {
        const int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
        sum += d * d;
    }
    return sum;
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
                                               int max_l2_dist,
                                               std::string_view restrict_instance_id) {
    std::vector<FeatureMatch> matches;
    const std::size_t na = fa.keypoints.size();
    const std::size_t nb = fb.keypoints.size();
    if (na < 4 || nb < 4) return matches;

    // Build filtered index lists if matching is focused inside a shared #InstanceId
    std::vector<std::size_t> idx_a_list, idx_b_list;
    idx_a_list.reserve(na);
    idx_b_list.reserve(nb);
    for (std::size_t i = 0; i < na; ++i) {
        if (restrict_instance_id.empty() || fa.keypoints[i].instance_id == restrict_instance_id) {
            idx_a_list.push_back(i);
        }
    }
    for (std::size_t j = 0; j < nb; ++j) {
        if (restrict_instance_id.empty() || fb.keypoints[j].instance_id == restrict_instance_id) {
            idx_b_list.push_back(j);
        }
    }
    if (idx_a_list.size() < 4 || idx_b_list.size() < 4) return matches;

    SemanticPolicyMatrix group_matrix = project.policy_matrix;
    if (const Group* g = project.find_group(group_id)) {
        for (const auto& [cls, pol] : g->policy_overrides) {
            group_matrix.set_policy(cls, pol);
        }
    }

    const int max_l2_sq = max_l2_dist * max_l2_dist;
    const double ratio_sq = ratio_thresh * ratio_thresh;
    constexpr int kInf = 0x3FFFFFFF;

    // Single-pass forward A -> B + simultaneous reverse B -> A nearest-neighbor tracking (~2x faster!)
    // Also excludes same-location dual-orientation keypoints from acting as d2 in Lowe's ratio test.
    std::vector<int> best_b_for_a(na, -1);
    std::vector<int> best_dist_for_a(na, kInf);
    std::vector<double> best_weight_for_a(na, 1.0);
    std::vector<int> rev_best_i(nb, -1);
    std::vector<int> rev_best_dist(nb, kInf);
    const double dup_radius_px = std::max(4.0, 4.0 * (static_cast<double>(std::max(fb.orig_width, fb.orig_height)) / 1280.0));
    const double dup_radius_sq = dup_radius_px * dup_radius_px;

    for (std::size_t i : idx_a_list) {
        const auto& ka = fa.keypoints[i];
        int d1 = kInf, d2 = kInf;
        int idx1 = -1;
        glm::dvec2 px1(0.0);

        for (std::size_t j : idx_b_list) {
            const auto& kb = fb.keypoints[j];
            if (!ka.instance_id.empty() && !kb.instance_id.empty() && ka.instance_id != kb.instance_id) {
                continue;
            }
            const int d = sift_l2_sq_dist(ka.sift_desc, kb.sift_desc);
            if (d < rev_best_dist[j]) {
                rev_best_dist[j] = d;
                rev_best_i[j] = static_cast<int>(i);
            }
            if (d < d1) {
                // Only demote previous best to d2 if it's spatially distinct from the new best
                if (idx1 >= 0) {
                    const glm::dvec2 dp = px1 - kb.px;
                    if (dp.x * dp.x + dp.y * dp.y > dup_radius_sq) {
                        d2 = d1;
                    }
                }
                d1 = d;
                idx1 = static_cast<int>(j);
                px1 = kb.px;
            } else if (d < d2) {
                if (idx1 >= 0) {
                    const glm::dvec2 dp = kb.px - px1;
                    if (dp.x * dp.x + dp.y * dp.y > dup_radius_sq) {
                        d2 = d;
                    }
                } else {
                    d2 = d;
                }
            }
        }

        if (idx1 >= 0 && d1 <= max_l2_sq && static_cast<double>(d1) <= ratio_sq * static_cast<double>(d2)) {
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
            }
        }
    }

    // O(N) exact mutual cross-check using rev_best_i computed during Pass 1
    matches.reserve(std::min(idx_a_list.size(), idx_b_list.size()) / 2);
    for (std::size_t i : idx_a_list) {
        const int j = best_b_for_a[i];
        if (j < 0) continue;
        if (rev_best_i[static_cast<std::size_t>(j)] == static_cast<int>(i)) {
            matches.push_back({
                static_cast<std::uint32_t>(i),
                static_cast<std::uint32_t>(j),
                best_dist_for_a[i],
                best_weight_for_a[i]
            });
        }
    }

    return matches;
}

} // namespace observe::sfm
