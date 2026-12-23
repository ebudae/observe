#include "photo_layer_editor.hpp"
#include "observe/core/path_utf8.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <GL/gl.h>

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <queue>

namespace observe::app {

namespace {

ImU32 to_im_col(const glm::vec3& c, float alpha) {
    return IM_COL32(
        static_cast<int>(std::clamp(c.r, 0.0f, 1.0f) * 255.0f),
        static_cast<int>(std::clamp(c.g, 0.0f, 1.0f) * 255.0f),
        static_cast<int>(std::clamp(c.b, 0.0f, 1.0f) * 255.0f),
        static_cast<int>(std::clamp(alpha, 0.0f, 1.0f) * 255.0f));
}

const char* class_label_es_utf8(observe::core::SemanticClass cls) {
    using SC = observe::core::SemanticClass;
    switch (cls) {
        case SC::Sky: return "Cielo";
        case SC::Static: return "Estático";
        case SC::Intermittent: return "Intermitente";
        case SC::Dynamic: return "Dinámico";
        case SC::Person: return "Persona";
        case SC::Tree: return "Árbol";
        case SC::Ground: return "Suelo";
        case SC::Identified: return "Con ID";
        case SC::Repetitive: return "Repetitivo";
        case SC::Reflective: return "Reflejo";
        case SC::Count: break;
    }
    return "Estático";
}

std::uint32_t pack_visibility_bits(const std::array<bool, observe::core::kSemanticClassCount>& vis) {
    std::uint32_t bits = 0;
    for (std::size_t i = 0; i < vis.size(); ++i) {
        if (vis[i]) bits |= (1u << i);
    }
    return bits;
}

// Rebuilds the RGBA GL_NEAREST overlay texture from the panoptic bitmap mask (class_map + instance_map).
// Draws crisp 1px contour outlines wherever adjacent labels differ.
void update_overlay_texture(const observe::core::Project& project,
                            const observe::core::Photo& photo,
                            PhotoLayerEditorState& state) {
    using namespace observe::core;
    const auto& mask = photo.bitmap_mask;
    if (mask.empty()) return;

    const std::uint32_t vis_bits = pack_visibility_bits(state.layer_visible);
    const bool needs_upload =
        state.overlay_gl_tex == 0 ||
        state.cached_photo_id != photo.id ||
        state.cached_revision != mask.revision() ||
        state.cached_vis_bits != vis_bits ||
        std::abs(state.cached_opacity - state.overlay_opacity) > 0.005f;

    if (!needs_upload) return;

    const int w = mask.width();
    const int h = mask.height();
    std::vector<unsigned char> rgba(static_cast<std::size_t>(w) * h * 4, 0);

    // Precompute color lookup table for classes 1..9
    std::array<glm::vec3, kSemanticClassCount + 1> class_colors{};
    for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
        class_colors[i + 1] = default_color_for(static_cast<SemanticClass>(i));
    }

    // Precompute instance color overrides from project catalog
    const auto& palette = mask.instance_palette();
    std::vector<std::optional<glm::vec3>> inst_colors(palette.size(), std::nullopt);
    for (std::size_t i = 1; i < palette.size(); ++i) {
        if (const auto* def = project.find_instance(palette[i])) {
            inst_colors[i] = def->color;
        }
    }

    const auto& cmap = mask.class_map();
    const auto& imap = mask.instance_map();
    const unsigned char fill_a = static_cast<unsigned char>(std::clamp(state.overlay_opacity, 0.05f, 0.90f) * 255.0f);
    const unsigned char edge_a = static_cast<unsigned char>(std::clamp(state.overlay_opacity + 0.45f, 0.35f, 0.98f) * 255.0f);

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            const std::uint8_t lbl = cmap[idx];
            if (lbl == kUnassignedLabel || lbl > static_cast<std::uint8_t>(kSemanticClassCount)) {
                continue;
            }
            if (!state.layer_visible[lbl - 1]) {
                continue;
            }

            glm::vec3 col = class_colors[lbl];
            const std::uint16_t inst_idx = imap[idx];
            if (inst_idx > 0 && inst_idx < inst_colors.size() && inst_colors[inst_idx].has_value()) {
                col = *inst_colors[inst_idx];
            }

            // Detect boundary pixels for crisp segmentation contour
            bool is_edge = false;
            if (x > 0 && cmap[idx - 1] != lbl) is_edge = true;
            else if (x + 1 < w && cmap[idx + 1] != lbl) is_edge = true;
            else if (y > 0 && cmap[idx - w] != lbl) is_edge = true;
            else if (y + 1 < h && cmap[idx + w] != lbl) is_edge = true;

            const std::size_t o = idx * 4;
            rgba[o + 0] = static_cast<unsigned char>(std::clamp(col.r, 0.0f, 1.0f) * 255.0f);
            rgba[o + 1] = static_cast<unsigned char>(std::clamp(col.g, 0.0f, 1.0f) * 255.0f);
            rgba[o + 2] = static_cast<unsigned char>(std::clamp(col.b, 0.0f, 1.0f) * 255.0f);
            rgba[o + 3] = is_edge ? edge_a : fill_a;
        }
    }

    if (state.overlay_gl_tex == 0) {
        GLuint tex = 0;
        glGenTextures(1, &tex);
        state.overlay_gl_tex = static_cast<std::uint32_t>(tex);
    }

    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(state.overlay_gl_tex));
    // Rule R-05: Strict GL_NEAREST sampling so pixel class boundaries stay razor-sharp
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glBindTexture(GL_TEXTURE_2D, 0);

    state.cached_photo_id = photo.id;
    state.cached_revision = mask.revision();
    state.cached_vis_bits = vis_bits;
    state.cached_opacity = state.overlay_opacity;
}

struct AutoSegmentStats {
    std::size_t sky_px = 0;
    std::size_t reflective_px = 0;
    std::size_t tree_px = 0;
    std::size_t applied_px = 0;
};

// Heuristic 1-click Auto-Capas pre-segmentation (Sky, Reflective glare, textured Tree foliage).
// Strictly paints ONLY kUnassignedLabel (0) pixels via SemanticBitmapMask::apply_ai_class_suggestions (Rule R-03).
AutoSegmentStats run_auto_segment_photo_mask(observe::core::SemanticBitmapMask& mask,
                                             const unsigned char* rgba,
                                             int w,
                                             int h) {
    using namespace observe::core;
    AutoSegmentStats stats{};
    if (!rgba || w < 8 || h < 8 || mask.width() != w || mask.height() != h) return stats;

    const std::size_t N = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<float> lum(N, 0.0f);
    std::vector<float> grad(N, 0.0f);
    for (std::size_t i = 0; i < N; ++i) {
        const float r = static_cast<float>(rgba[i * 4 + 0]);
        const float g = static_cast<float>(rgba[i * 4 + 1]);
        const float b = static_cast<float>(rgba[i * 4 + 2]);
        lum[i] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * w + x;
            const float gx = std::abs(lum[idx + 1] - lum[idx - 1]);
            const float gy = std::abs(lum[idx + w] - lum[idx - w]);
            grad[idx] = 0.5f * (gx + gy);
        }
    }

    std::vector<std::uint8_t> suggested(N, kUnassignedLabel);
    const std::uint8_t lbl_sky = encode_semantic_label(SemanticClass::Sky);
    const std::uint8_t lbl_refl = encode_semantic_label(SemanticClass::Reflective);
    const std::uint8_t lbl_tree = encode_semantic_label(SemanticClass::Tree);

    // 1. Sky: top-border connected smooth blue or bright overcast region (>= 2% of image area)
    {
        std::vector<std::uint8_t> sky_cand(N, 0);
        std::queue<int> q;
        const int top_rows = std::max(3, h / 32);
        const int max_sky_y = static_cast<int>(h * 0.78f);

        auto is_sky_pixel = [&](std::size_t idx) -> bool {
            const float r = static_cast<float>(rgba[idx * 4 + 0]);
            const float g = static_cast<float>(rgba[idx * 4 + 1]);
            const float b = static_cast<float>(rgba[idx * 4 + 2]);
            const float maxc = std::max({r, g, b});
            const float minc = std::min({r, g, b});
            const float sat = maxc - minc;
            const bool blue_sky = (b > 118.0f && b > r + 14.0f && b >= g - 6.0f && grad[idx] < 24.0f);
            const bool overcast_sky = (lum[idx] > 194.0f && sat < 34.0f && grad[idx] < 16.0f);
            return blue_sky || overcast_sky;
        };

        for (int y = 0; y < top_rows; ++y) {
            for (int x = 0; x < w; ++x) {
                const std::size_t idx = static_cast<std::size_t>(y) * w + x;
                if (is_sky_pixel(idx)) {
                    sky_cand[idx] = 1;
                    q.push(static_cast<int>(idx));
                }
            }
        }
        std::size_t sky_count = 0;
        static constexpr int kDx[4] = {-1, 1, 0, 0};
        static constexpr int kDy[4] = {0, 0, -1, 1};
        while (!q.empty()) {
            const int cur = q.front();
            q.pop();
            ++sky_count;
            const int cx = cur % w;
            const int cy = cur / w;
            const float cr = static_cast<float>(rgba[static_cast<std::size_t>(cur) * 4 + 0]);
            const float cg = static_cast<float>(rgba[static_cast<std::size_t>(cur) * 4 + 1]);
            const float cb = static_cast<float>(rgba[static_cast<std::size_t>(cur) * 4 + 2]);
            for (int k = 0; k < 4; ++k) {
                const int nx = cx + kDx[k];
                const int ny = cy + kDy[k];
                if (nx < 0 || nx >= w || ny < 0 || ny >= max_sky_y) continue;
                const std::size_t nidx = static_cast<std::size_t>(ny) * w + nx;
                if (sky_cand[nidx] || !is_sky_pixel(nidx)) continue;
                const float dr = std::abs(static_cast<float>(rgba[nidx * 4 + 0]) - cr);
                const float dg = std::abs(static_cast<float>(rgba[nidx * 4 + 1]) - cg);
                const float db = std::abs(static_cast<float>(rgba[nidx * 4 + 2]) - cb);
                if (std::max({dr, dg, db}) <= 26.0f) {
                    sky_cand[nidx] = 1;
                    q.push(static_cast<int>(nidx));
                }
            }
        }
        if (sky_count * 50 >= N) { // >= 2% area avoids indoor ceiling false positives
            for (std::size_t i = 0; i < N; ++i) {
                if (sky_cand[i]) {
                    suggested[i] = lbl_sky;
                    ++stats.sky_px;
                }
            }
        }
    }

    // 2. Reflective: compact blown-out specular glare highlights (not Sky, bounded component area)
    {
        std::vector<std::uint8_t> glare(N, 0);
        for (std::size_t i = 0; i < N; ++i) {
            if (suggested[i] != kUnassignedLabel) continue;
            const int r = rgba[i * 4 + 0];
            const int g = rgba[i * 4 + 1];
            const int b = rgba[i * 4 + 2];
            if (std::min({r, g, b}) >= 242 && lum[i] >= 246.0f) {
                glare[i] = 1;
            }
        }
        std::vector<std::uint8_t> vis(N, 0);
        std::vector<int> comp;
        std::queue<int> q;
        const std::size_t max_glare_comp = std::max<std::size_t>(64, N / 32); // <= 3.1% area
        for (std::size_t i = 0; i < N; ++i) {
            if (!glare[i] || vis[i]) continue;
            comp.clear();
            vis[i] = 1;
            q.push(static_cast<int>(i));
            while (!q.empty()) {
                const int cur = q.front();
                q.pop();
                comp.push_back(cur);
                const int cx = cur % w;
                const int cy = cur / w;
                static constexpr int kDx[4] = {-1, 1, 0, 0};
                static constexpr int kDy[4] = {0, 0, -1, 1};
                for (int k = 0; k < 4; ++k) {
                    const int nx = cx + kDx[k];
                    const int ny = cy + kDy[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    const std::size_t nidx = static_cast<std::size_t>(ny) * w + nx;
                    if (glare[nidx] && !vis[nidx]) {
                        vis[nidx] = 1;
                        q.push(static_cast<int>(nidx));
                    }
                }
            }
            if (comp.size() >= 8 && comp.size() <= max_glare_comp) {
                for (int px : comp) {
                    suggested[static_cast<std::size_t>(px)] = lbl_refl;
                    ++stats.reflective_px;
                }
            }
        }
    }

    // 3. Tree / Foliage: textured natural green vegetation (requires local gradient so smooth green desk mats are safe!)
    {
        std::vector<std::uint8_t> foliage(N, 0);
        for (int y = 1; y < h - 1; ++y) {
            for (int x = 1; x < w - 1; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * w + x;
                if (suggested[i] != kUnassignedLabel) continue;
                const float r = static_cast<float>(rgba[i * 4 + 0]);
                const float g = static_cast<float>(rgba[i * 4 + 1]);
                const float b = static_cast<float>(rgba[i * 4 + 2]);
                const float maxc = std::max({r, g, b});
                const float minc = std::min({r, g, b});
                const float rel_sat = (maxc > 1.0f) ? ((maxc - minc) / maxc) : 0.0f;
                const float exg = 2.0f * g - r - b;
                if (g > 42.0f && g < 225.0f && g > r * 1.06f && g > b * 1.24f &&
                    exg > 26.0f && rel_sat < 0.78f && grad[i] > 10.5f) {
                    foliage[i] = 1;
                }
            }
        }
        // 3x3 morphological majority filter keeps cohesive canopies and eliminates isolated speckles
        for (int y = 1; y < h - 1; ++y) {
            for (int x = 1; x < w - 1; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * w + x;
                if (suggested[i] != kUnassignedLabel) continue;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        cnt += foliage[static_cast<std::size_t>(y + dy) * w + (x + dx)];
                    }
                }
                if (cnt >= 4) {
                    suggested[i] = lbl_tree;
                    ++stats.tree_px;
                }
            }
        }
    }

    stats.applied_px = mask.apply_ai_class_suggestions(suggested.data(), N);
    return stats;
}

// Fast 1-click Edge-Aware SmartBrush region growing (color similarity + neighbor step + gradient edge barrier)
std::vector<std::size_t> grow_smart_edge_region(const unsigned char* rgba,
                                                int w,
                                                int h,
                                                int seed_x,
                                                int seed_y,
                                                float tolerance) {
    std::vector<std::size_t> region;
    if (!rgba || w < 4 || h < 4 || seed_x < 0 || seed_y < 0 || seed_x >= w || seed_y >= h) return region;

    const std::size_t N = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const std::size_t sidx = static_cast<std::size_t>(seed_y) * w + static_cast<std::size_t>(seed_x);
    // Average 3x3 patch around seed for noise-resilient reference color
    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
    int scnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const int yy = std::clamp(seed_y + dy, 0, h - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            const int xx = std::clamp(seed_x + dx, 0, w - 1);
            const std::size_t oi = (static_cast<std::size_t>(yy) * w + xx) * 4u;
            sr += static_cast<float>(rgba[oi + 0]);
            sg += static_cast<float>(rgba[oi + 1]);
            sb += static_cast<float>(rgba[oi + 2]);
            ++scnt;
        }
    }
    sr /= static_cast<float>(scnt);
    sg /= static_cast<float>(scnt);
    sb /= static_cast<float>(scnt);

    const float tol = std::clamp(tolerance, 4.0f, 90.0f);
    const float seed_thresh2 = (tol * 1.45f) * (tol * 1.45f) * 3.0f;
    const float step_thresh2 = (tol * 0.85f) * (tol * 0.85f) * 3.0f;
    const float edge_stop = tol * 1.75f;

    auto grad_at = [&](int x, int y) noexcept -> float {
        const int xm = std::max(0, x - 1);
        const int xp = std::min(w - 1, x + 1);
        const int ym = std::max(0, y - 1);
        const int yp = std::min(h - 1, y + 1);
        auto lum_xy = [&](int ix, int iy) noexcept -> float {
            const std::size_t o = (static_cast<std::size_t>(iy) * w + ix) * 4u;
            return 0.299f * rgba[o] + 0.587f * rgba[o + 1] + 0.114f * rgba[o + 2];
        };
        return 0.5f * (std::abs(lum_xy(xp, y) - lum_xy(xm, y)) + std::abs(lum_xy(x, yp) - lum_xy(x, ym)));
    };

    std::vector<std::uint8_t> vis(N, 0);
    std::queue<int> q;
    vis[sidx] = 1;
    q.push(static_cast<int>(sidx));
    region.reserve(4096);

    static constexpr int kDx[4] = {-1, 1, 0, 0};
    static constexpr int kDy[4] = {0, 0, -1, 1};
    while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        region.push_back(static_cast<std::size_t>(cur));
        const int cx = cur % w;
        const int cy = cur / w;
        const std::size_t co = static_cast<std::size_t>(cur) * 4u;
        const float cr = static_cast<float>(rgba[co + 0]);
        const float cg = static_cast<float>(rgba[co + 1]);
        const float cb = static_cast<float>(rgba[co + 2]);

        for (int k = 0; k < 4; ++k) {
            const int nx = cx + kDx[k];
            const int ny = cy + kDy[k];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            const std::size_t nidx = static_cast<std::size_t>(ny) * w + nx;
            if (vis[nidx]) continue;

            const std::size_t no = nidx * 4u;
            const float nr = static_cast<float>(rgba[no + 0]);
            const float ng = static_cast<float>(rgba[no + 1]);
            const float nb = static_cast<float>(rgba[no + 2]);

            const float dsr = nr - sr, dsg = ng - sg, dsb = nb - sb;
            if (dsr * dsr + dsg * dsg + dsb * dsb > seed_thresh2) continue;
            const float dcr = nr - cr, dcg = ng - cg, dcb = nb - cb;
            if (dcr * dcr + dcg * dcg + dcb * dcb > step_thresh2) continue;
            if (grad_at(nx, ny) > edge_stop) continue;

            vis[nidx] = 1;
            q.push(static_cast<int>(nidx));
        }
    }
    return region;
}

void draw_tie_point_markers(ImDrawList* dl,
                            const observe::core::Project& project,
                            const std::string& photo_id,
                            const std::string& active_tp_id,
                            const ImVec2& img_min,
                            float draw_w,
                            float draw_h) {
    for (const auto& cp : project.control_points) {
        for (const auto& ob : cp.observations) {
            if (ob.photo_id != photo_id) continue;
            const ImVec2 p(img_min.x + ob.uv.x * draw_w, img_min.y + ob.uv.y * draw_h);
            const bool is_active = (cp.id == active_tp_id);
            const bool paired = (cp.observations.size() >= 2);
            const ImU32 col = paired
                ? IM_COL32(62, 245, 138, 255)
                : to_im_col(cp.color, 1.0f);
            const float r = is_active ? 10.0f : 7.5f;
            dl->AddCircle(p, r + 1.5f, IM_COL32(10, 12, 16, 220), 20, 3.0f);
            dl->AddCircle(p, r, col, 20, is_active ? 2.4f : 1.7f);
            dl->AddLine(ImVec2(p.x - r - 4.0f, p.y), ImVec2(p.x - 3.0f, p.y), col, 1.8f);
            dl->AddLine(ImVec2(p.x + 3.0f, p.y), ImVec2(p.x + r + 4.0f, p.y), col, 1.8f);
            dl->AddLine(ImVec2(p.x, p.y - r - 4.0f), ImVec2(p.x, p.y - 3.0f), col, 1.8f);
            dl->AddLine(ImVec2(p.x, p.y + 3.0f), ImVec2(p.x, p.y + r + 4.0f), col, 1.8f);
            dl->AddCircleFilled(p, 2.2f, IM_COL32(255, 255, 255, 255));

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%s (%zu)%s",
                          cp.id.c_str(), cp.observations.size(),
                          cp.world_position.has_value() ? " 3D" : "");
            const ImVec2 lp(p.x + r + 5.0f, p.y - 8.0f);
            const ImVec2 ts = ImGui::CalcTextSize(lbl);
            dl->AddRectFilled(ImVec2(lp.x - 3.0f, lp.y - 2.0f),
                              ImVec2(lp.x + ts.x + 3.0f, lp.y + ts.y + 2.0f),
                              is_active ? IM_COL32(26, 36, 52, 235) : IM_COL32(14, 16, 20, 215), 3.0f);
            dl->AddText(lp, col, lbl);
        }
    }
}

std::string make_next_tie_point_id(const observe::core::Project& project) {
    for (int idx = 1; idx < 9999; ++idx) {
        const std::string cand = "TP-" + std::to_string(idx);
        if (!project.find_control_point(cand)) return cand;
    }
    return "TP-1";
}

} // namespace

PhotoLayerEditorState::~PhotoLayerEditorState() {
    release_gpu_resources();
}

void PhotoLayerEditorState::release_gpu_resources() {
    if (overlay_gl_tex != 0) {
        const GLuint id = static_cast<GLuint>(overlay_gl_tex);
        glDeleteTextures(1, &id);
        overlay_gl_tex = 0;
    }
}

bool draw_photo_layer_editor(observe::core::Project& project,
                             observe::core::Photo* photo,
                             PhotoTextureCache& tex_cache,
                             const std::filesystem::path& project_root,
                             PhotoLayerEditorState& state,
                             std::string& status_out) {
    using namespace observe::core;
    bool modified = false;

    if (!photo) {
        ImGui::Spacing();
        ImGui::TextDisabled("No hay ninguna foto seleccionada en el grupo actual.");
        ImGui::TextDisabled("Usa 'Archivo -> Añadir fotos...' o el botón '+ Fotos' en la barra superior.");
        return false;
    }

    // Reset transient stroke/polygon draft cleanly whenever active photo switches (prevents leaking draft to next photo)
    if (state.active_photo_id != photo->id) {
        state.active_photo_id = photo->id;
        state.draft_polygon_uv.clear();
        state.shape_dragging = false;
        state.stroke_active = false;
        state.right_erase_active = false;
        state.selected_region_idx = -1;
    }
    state.request_next_photo = false;

    // Ensure panoptic bitmap mask is allocated (loading saved PNG + companion .oinst if present, else rasterizing existing regions)
    if (photo->bitmap_mask.empty()) {
        std::error_code ec;
        bool loaded_png = false;
        if (!photo->class_mask_file_path.empty()) {
            std::filesystem::path mp = path_from_utf8(photo->class_mask_file_path);
            if (mp.is_relative() && !project_root.empty()) mp = project_root / mp;
            if (std::filesystem::exists(mp, ec) && !ec) {
                loaded_png = load_class_mask_png(photo->bitmap_mask, mp);
                if (loaded_png) photo->sync_mask_summary();
            }
        }
        if (!loaded_png) {
            photo->ensure_bitmap_mask(960);
        }
    }

    auto& mask = photo->bitmap_mask;

    // 2D keyboard shortcuts when not typing in an InputText
    const ImGuiIO& io = ImGui::GetIO();
    if (!io.WantTextInput && !io.KeyCtrl && !io.KeyAlt) {
        if (ImGui::IsKeyPressed(ImGuiKey_B)) state.tool = BitmapPaintTool::Brush;
        else if (ImGui::IsKeyPressed(ImGuiKey_E)) state.tool = BitmapPaintTool::Eraser;
        else if (ImGui::IsKeyPressed(ImGuiKey_W)) state.tool = BitmapPaintTool::SmartBrush;
        else if (ImGui::IsKeyPressed(ImGuiKey_T)) state.tool = BitmapPaintTool::TiePoint;
        else if (ImGui::IsKeyPressed(ImGuiKey_L)) state.tool = BitmapPaintTool::Line;
        else if (ImGui::IsKeyPressed(ImGuiKey_R)) state.tool = BitmapPaintTool::Rect;
        else if (ImGui::IsKeyPressed(ImGuiKey_P)) state.tool = BitmapPaintTool::Polygon;
        else if (ImGui::IsKeyPressed(ImGuiKey_G)) state.tool = BitmapPaintTool::Fill;
        else if (ImGui::IsKeyPressed(ImGuiKey_V)) state.tool = BitmapPaintTool::GuideVertical;
        else if (ImGui::IsKeyPressed(ImGuiKey_H)) state.tool = BitmapPaintTool::GuideHorizontal;
        else if (ImGui::IsKeyPressed(ImGuiKey_F)) state.tool = BitmapPaintTool::FlatFace;
        else if (ImGui::IsKeyPressed(ImGuiKey_Home)) { state.zoom = 1.0f; state.pan_uv = {0.5f, 0.5f}; state.split_zoom = 1.0f; state.split_pan_uv = {0.5f, 0.5f}; }
        else if (ImGui::IsKeyPressed(ImGuiKey_K)) state.protect_assigned = !state.protect_assigned;
        else if (ImGui::IsKeyPressed(ImGuiKey_1)) { state.active_class = static_cast<SemanticClass>(0); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_2)) { state.active_class = static_cast<SemanticClass>(1); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_3)) { state.active_class = static_cast<SemanticClass>(2); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_4)) { state.active_class = static_cast<SemanticClass>(3); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_5)) { state.active_class = static_cast<SemanticClass>(4); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_6)) { state.active_class = static_cast<SemanticClass>(5); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_7)) { state.active_class = static_cast<SemanticClass>(6); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_8)) { state.active_class = static_cast<SemanticClass>(7); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_9)) { state.active_class = static_cast<SemanticClass>(8); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_0)) { state.active_class = static_cast<SemanticClass>(9); if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush; }
        else if (ImGui::IsKeyPressed(ImGuiKey_Enter) && state.draft_polygon_uv.empty()) {
            photo->mask_review_state = MaskReviewState::Reviewed;
            photo->sync_mask_summary();
            state.request_next_photo = true;
            status_out = "Foto marcada como Revisada (OK): " + photo->name;
        }
    }

    // ==================== Row 1: Bitmap Painting Tool Selector ====================
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(7.0f, 3.0f));

    auto tool_button = [&](const char* label, BitmapPaintTool t) {
        const bool active = (state.tool == t);
        ImGui::PushStyleColor(ImGuiCol_Button, active ? ImVec4(0.86f, 0.54f, 0.16f, 1.0f) : ImVec4(0.20f, 0.22f, 0.26f, 1.0f));
        if (ImGui::Button(label)) {
            state.tool = t;
            state.draft_polygon_uv.clear();
            state.shape_dragging = false;
            state.stroke_active = false;
        }
        ImGui::PopStyleColor();
    };

    tool_button("Pincel", BitmapPaintTool::Brush); ImGui::SameLine();
    tool_button("Pincel IA (W)", BitmapPaintTool::SmartBrush); ImGui::SameLine();
    tool_button("Goma (0)", BitmapPaintTool::Eraser); ImGui::SameLine();
    tool_button("Línea", BitmapPaintTool::Line); ImGui::SameLine();
    tool_button("Rectángulo", BitmapPaintTool::Rect); ImGui::SameLine();
    tool_button("Polígono", BitmapPaintTool::Polygon); ImGui::SameLine();
    tool_button("Rellenar", BitmapPaintTool::Fill); ImGui::SameLine();
    tool_button("Punto TP (T)", BitmapPaintTool::TiePoint); ImGui::SameLine();
    tool_button("Vertical |", BitmapPaintTool::GuideVertical); ImGui::SameLine();
    tool_button("Horizontal -", BitmapPaintTool::GuideHorizontal); ImGui::SameLine();
    tool_button("Cara Lisa", BitmapPaintTool::FlatFace);

    ImGui::SameLine();
    ImGui::SetNextItemWidth(125.0f);
    if (ImGui::BeginCombo("##active_cls", class_label_es_utf8(state.active_class))) {
        for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
            const auto cls = static_cast<SemanticClass>(i);
            const bool sel = (cls == state.active_class);
            const glm::vec3 c = default_color_for(cls);
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(c.r, c.g, c.b, 1.0f));
            char item_lbl[64];
            std::snprintf(item_lbl, sizeof(item_lbl), "[%zu] %s", i + 1, class_label_es_utf8(cls));
            if (ImGui::Selectable(item_lbl, sel)) {
                state.active_class = cls;
                if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush;
            }
            ImGui::PopStyleColor();
            if (sel) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }

    ImGui::SameLine();
    ImGui::SetNextItemWidth(108.0f);
    ImGui::InputTextWithHint("##instid", "ID (ej. mesa-pc)", state.active_instance_id, sizeof(state.active_instance_id));
    if (!project.instances.empty()) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(62.0f);
        if (ImGui::BeginCombo("##idpicker", "IDs")) {
            if (ImGui::Selectable("(Ninguno)", state.active_instance_id[0] == '\0')) {
                state.active_instance_id[0] = '\0';
            }
            for (const auto& inst : project.instances) {
                const bool sel = (inst.id == state.active_instance_id);
                const std::string item = "#" + inst.id + " (" + inst.label + ")";
                if (ImGui::Selectable(item.c_str(), sel)) {
                    std::snprintf(state.active_instance_id, sizeof(state.active_instance_id), "%s", inst.id.c_str());
                    state.active_class = inst.semantic_class;
                    if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush;
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::SameLine();
    ImGui::SetNextItemWidth(78.0f);
    ImGui::SliderFloat("Tam", &state.brush_radius_px, 2.0f, 120.0f, "%.0fpx");

    ImGui::SameLine();
    ImGui::Checkbox("Proteger pintado", &state.protect_assigned);
    ImGui::SameLine();
    ImGui::Checkbox("Guías", &state.show_structural_guides);

    if (state.tool == BitmapPaintTool::SmartBrush) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(85.0f);
        ImGui::SliderFloat("Tol", &state.smart_tolerance, 6.0f, 65.0f, "%.0f");
    } else if (state.tool == BitmapPaintTool::GuideVertical || state.tool == BitmapPaintTool::GuideHorizontal) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(95.0f);
        ImGui::DragFloat("Medida (m)", &state.guide_known_length_m, 0.05f, 0.0f, 200.0f, "%.2fm");
    } else if (state.tool == BitmapPaintTool::FlatFace) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(155.0f);
        const char* flat_names[] = {"Suelo horizontal", "Pared vertical", "Plano cualquiera", "Alisar rugosidad"};
        int flat_idx = 0;
        if (state.flat_face_kind == StructuralConstraintKind::FlatVerticalPlane) flat_idx = 1;
        else if (state.flat_face_kind == StructuralConstraintKind::FlatArbitraryPlane) flat_idx = 2;
        else if (state.flat_face_kind == StructuralConstraintKind::SmoothSurface) flat_idx = 3;
        if (ImGui::Combo("##flatkind", &flat_idx, flat_names, 4)) {
            if (flat_idx == 0) state.flat_face_kind = StructuralConstraintKind::FlatHorizontalPlane;
            else if (flat_idx == 1) state.flat_face_kind = StructuralConstraintKind::FlatVerticalPlane;
            else if (flat_idx == 2) state.flat_face_kind = StructuralConstraintKind::FlatArbitraryPlane;
            else state.flat_face_kind = StructuralConstraintKind::SmoothSurface;
        }
    }

    // ==================== Row 2: Base Class, Fill All, Review OK, Undo/Redo, Clear, Save PNG, Opacity ====================
    const bool ctrl_held = ImGui::GetIO().KeyCtrl;
    const bool shift_held = ImGui::GetIO().KeyShift;
    const bool want_undo = !ImGui::GetIO().WantTextInput && ctrl_held && !shift_held && ImGui::IsKeyPressed(ImGuiKey_Z);
    const bool want_redo = !ImGui::GetIO().WantTextInput && ctrl_held &&
                           (ImGui::IsKeyPressed(ImGuiKey_Y) || (shift_held && ImGui::IsKeyPressed(ImGuiKey_Z)));

    ImGui::TextDisabled("Base (0):");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(105.0f);
    if (ImGui::BeginCombo("##default_base_cls", class_label_es_utf8(project.default_unassigned_class))) {
        for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
            const auto cls = static_cast<SemanticClass>(i);
            const bool sel = (cls == project.default_unassigned_class);
            if (ImGui::Selectable(class_label_es_utf8(cls), sel)) {
                project.default_unassigned_class = cls;
                status_out = std::string("Clase base por defecto (0) cambiada a ") + class_label_es_utf8(cls);
            }
            if (sel) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }

    ImGui::SameLine();
    if (ImGui::SmallButton("Rellenar todo")) {
        const std::uint8_t lbl = encode_semantic_label(state.active_class);
        const std::uint16_t inst = (state.active_instance_id[0] != '\0') ? mask.intern_instance_id(state.active_instance_id) : 0;
        mask.fill_all(lbl, inst, state.protect_assigned);
        modified = true;
        status_out = std::string("Foto rellenada con ") + class_label_es_utf8(state.active_class);
    }

    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.44f, 0.62f, 1.0f));
    if (ImGui::SmallButton("Auto-Capas (IA)")) {
        std::vector<unsigned char> img_rgba;
        if (decode_photo_rgba_for_mask(*photo, project_root, mask.width(), mask.height(), img_rgba)) {
            const AutoSegmentStats st = run_auto_segment_photo_mask(mask, img_rgba.data(), mask.width(), mask.height());
            if (st.applied_px > 0) {
                modified = true;
                photo->sync_mask_summary();
                const double total = static_cast<double>(std::max(1, mask.width() * mask.height()));
                char abuf[220];
                std::snprintf(abuf, sizeof(abuf),
                              "Auto-Capas (R-03): Cielo %.1f%%, Reflejo %.1f%%, Arbol %.1f%% (sin tocar pintura manual).",
                              100.0 * static_cast<double>(st.sky_px) / total,
                              100.0 * static_cast<double>(st.reflective_px) / total,
                              100.0 * static_cast<double>(st.tree_px) / total);
                status_out = abuf;
            } else {
                status_out = "Auto-Capas: no se detecto cielo, reflejos ni vegetacion nuevos en zonas sin pintar.";
            }
        } else {
            status_out = "Auto-Capas: no se pudo leer la imagen original en disco.";
        }
    }
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Pre-segmenta automaticamente Cielo, Reflejos y Arboles en 1 clic.\nRespeta la Regla R-03: solo pinta pixeles 0 sin tocar tus capas manuales (Ctrl+Z deshace).");
    }

    ImGui::SameLine();
    const bool is_reviewed = (photo->mask_review_state == MaskReviewState::Reviewed);
    ImGui::PushStyleColor(ImGuiCol_Button, is_reviewed ? ImVec4(0.18f, 0.58f, 0.30f, 1.0f) : ImVec4(0.20f, 0.34f, 0.44f, 1.0f));
    if (ImGui::SmallButton(is_reviewed ? "Revisada OK" : "Marcar OK (Enter)")) {
        photo->mask_review_state = is_reviewed ? MaskReviewState::InProgress : MaskReviewState::Reviewed;
        photo->sync_mask_summary();
        if (!is_reviewed) state.request_next_photo = true;
        status_out = is_reviewed ? "Foto devuelta a En progreso." : ("Foto marcada Revisada (OK): " + photo->name);
    }
    ImGui::PopStyleColor();

    ImGui::SameLine();
    ImGui::BeginDisabled(!mask.can_undo());
    if (ImGui::SmallButton("Deshacer") || (want_undo && mask.can_undo())) {
        if (mask.undo()) {
            modified = true;
            status_out = "Deshacer aplicado en mapa de bits.";
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!mask.can_redo());
    if (ImGui::SmallButton("Rehacer") || (want_redo && mask.can_redo())) {
        if (mask.redo()) {
            modified = true;
            status_out = "Rehacer aplicado en mapa de bits.";
        }
    }
    ImGui::EndDisabled();

    ImGui::SameLine();
    if (ImGui::SmallButton("Limpiar (0)")) {
        mask.clear_all();
        modified = true;
        status_out = std::string("Mapa limpiado a 0 (Base: ") + class_label_es_utf8(project.default_unassigned_class) + ").";
    }

    ImGui::SameLine();
    if (ImGui::SmallButton("Guardar PNG")) {
        const std::filesystem::path base_dir = project_root.empty() ? std::filesystem::current_path() : project_root;
        const std::string safe_id = sanitize_filename_component(photo->id);
        const std::filesystem::path rel_png = std::filesystem::path("masks") / (safe_id + "_class.png");
        const std::filesystem::path out_png = base_dir / rel_png;
        std::string err;
        if (save_class_mask_png(mask, out_png, &err)) {
            photo->class_mask_file_path = path_to_utf8(rel_png);
            photo->mask_dirty = false;
            photo->sync_mask_summary();
            status_out = "Máscara panóptica guardada: " + path_to_utf8(out_png);
        } else {
            status_out = "Error guardando PNG: " + err;
        }
    }

    if ((state.tool == BitmapPaintTool::Polygon || state.tool == BitmapPaintTool::FlatFace) &&
        state.draft_polygon_uv.size() >= 3) {
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.84f, 0.48f, 0.14f, 1.0f));
        const char* close_lbl = (state.tool == BitmapPaintTool::FlatFace) ? "Cerrar cara lisa" : "Cerrar polígono";
        if (ImGui::SmallButton(close_lbl)) {
            if (state.tool == BitmapPaintTool::FlatFace) {
                StructuralConstraint sc;
                sc.id = "sc-flat-" + photo->id + "-" + std::to_string(photo->structural_constraints.size() + 1);
                sc.kind = state.flat_face_kind;
                sc.label = (state.flat_face_kind == StructuralConstraintKind::FlatHorizontalPlane) ? "Suelo horizontal liso"
                         : (state.flat_face_kind == StructuralConstraintKind::FlatVerticalPlane) ? "Pared plana lisa"
                         : (state.flat_face_kind == StructuralConstraintKind::SmoothSurface) ? "Cara sin rugosidad"
                         : "Plano liso";
                sc.points_uv = state.draft_polygon_uv;
                sc.enforce_zero_roughness = true;
                sc.smoothness_strength = 1.0f;
                sc.provenance = Provenance::Manual;
                photo->structural_constraints.push_back(std::move(sc));
                state.draft_polygon_uv.clear();
                modified = true;
                status_out = "Restricción de cara lisa / sin rugosidad añadida.";
            } else {
                const std::uint8_t lbl = encode_semantic_label(state.active_class);
                const std::uint16_t inst = mask.intern_instance_id(state.active_instance_id);
                if (inst > 0 && project.find_instance(state.active_instance_id) == nullptr) {
                    project.instances.push_back({state.active_instance_id, state.active_instance_id, state.active_class,
                                                 default_color_for(state.active_class), "Creado en mapa de bits 2D"});
                }
                mask.push_undo_snapshot();
                mask.paint_polygon_uv(state.draft_polygon_uv, lbl, inst, state.protect_assigned);
                state.draft_polygon_uv.clear();
                modified = true;
                status_out = std::string("Polígono rasterizado en capa ") + class_label_es_utf8(state.active_class);
            }
        }
        ImGui::PopStyleColor();
    }

    ImGui::SameLine();
    ImGui::SetNextItemWidth(74.0f);
    ImGui::SliderFloat("Opacidad", &state.overlay_opacity, 0.05f, 0.85f, "%.2f");

    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, state.split_view ? ImVec4(0.84f, 0.34f, 0.64f, 1.0f) : ImVec4(0.22f, 0.26f, 0.34f, 1.0f));
    if (ImGui::SmallButton(state.split_view ? "Vista Doble [ON]" : "Vista Doble (2 fotos)")) {
        state.split_view = !state.split_view;
        if (state.split_view && (state.split_photo_id.empty() || state.split_photo_id == photo->id)) {
            for (const auto& cand : project.photos) {
                if (cand.id != photo->id) {
                    state.split_photo_id = cand.id;
                    break;
                }
            }
        }
        if (state.split_view) state.tool = BitmapPaintTool::TiePoint;
    }
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Abre 2 fotos lado a lado para pinchar Tie Points (TP) exactos entre fotos o islas.");
    }

    ImGui::SameLine();
    char zbuf[32];
    std::snprintf(zbuf, sizeof(zbuf), "Zoom %.0f%%", state.zoom * 100.0f);
    if (ImGui::SmallButton(zbuf)) {
        state.zoom = 1.0f;
        state.pan_uv = {0.5f, 0.5f};
        state.split_zoom = 1.0f;
        state.split_pan_uv = {0.5f, 0.5f};
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Rueda = Zoom | Botón medio o Espacio+Arrastrar = Mover | Clic aquí o Inicio = 100%%.");
    }

    // Active Tie Point quick bar (shown when TiePoint tool or Split View is active)
    if (state.tool == BitmapPaintTool::TiePoint || state.split_view) {
        if (state.active_tie_point_id.empty()) state.active_tie_point_id = make_next_tie_point_id(project);
        ImGui::TextColored(ImVec4(0.96f, 0.42f, 0.78f, 1.0f), "Tie Point activo:");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(100.0f);
        if (ImGui::BeginCombo("##active_tp_combo", state.active_tie_point_id.c_str())) {
            for (const auto& cp : project.control_points) {
                char item[96];
                std::snprintf(item, sizeof(item), "%s (%zu fotos)", cp.id.c_str(), cp.observations.size());
                if (ImGui::Selectable(item, cp.id == state.active_tie_point_id)) {
                    state.active_tie_point_id = cp.id;
                }
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("+ Nuevo TP")) {
            state.active_tie_point_id = make_next_tie_point_id(project);
            status_out = "Tie Point listo: " + state.active_tie_point_id + " (haz clic en el mismo punto exacto en 2+ fotos).";
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Quitar en Foto A")) {
            if (project.remove_control_point_observation(state.active_tie_point_id, photo->id)) {
                modified = true;
                status_out = "Observación eliminada de " + state.active_tie_point_id + " en " + photo->name;
            }
        }
        if (state.split_view) {
            ImGui::SameLine();
            ImGui::TextDisabled("| Foto B:");
            ImGui::SameLine();
            const Photo* cur_b = project.find_photo(state.split_photo_id);
            ImGui::SetNextItemWidth(175.0f);
            if (ImGui::BeginCombo("##split_photo_b", cur_b ? cur_b->name.c_str() : "(elegir Foto B)")) {
                for (const auto& cand : project.photos) {
                    const std::string tag = cand.computed_pose.has_value() ? "[SfM] " : "[Sin pose] ";
                    const std::string lbl = tag + cand.name;
                    if (ImGui::Selectable(lbl.c_str(), cand.id == state.split_photo_id)) {
                        state.split_photo_id = cand.id;
                        state.split_zoom = 1.0f;
                        state.split_pan_uv = {0.5f, 0.5f};
                    }
                }
                ImGui::EndCombo();
            }
        }
        // Live pairing feedback
        const ControlPoint* acp = project.find_control_point(state.active_tie_point_id);
        bool has_a = false, has_b = false;
        if (acp) {
            for (const auto& ob : acp->observations) {
                if (ob.photo_id == photo->id) has_a = true;
                if (ob.photo_id == state.split_photo_id) has_b = true;
            }
        }
        ImGui::SameLine();
        if (has_a && (!state.split_view || has_b)) {
            ImGui::TextColored(ImVec4(0.32f, 0.94f, 0.52f, 1.0f),
                               "[%s: %zu foto(s) - OK]", state.active_tie_point_id.c_str(),
                               acp ? acp->observations.size() : 0);
        } else {
            ImGui::TextColored(ImVec4(0.98f, 0.72f, 0.24f, 1.0f),
                               "[Pincha %s en %s]", state.active_tie_point_id.c_str(),
                               !has_a ? "Foto A" : "Foto B");
        }
    }

    ImGui::PopStyleVar();

    // Row 3: Quick layer visibility toggle chips [1..9]
    for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
        if (i > 0) ImGui::SameLine();
        const auto cls = static_cast<SemanticClass>(i);
        const glm::vec3 c = default_color_for(cls);
        const bool vis = state.layer_visible[i];
        ImGui::PushStyleColor(ImGuiCol_Button, vis ? ImVec4(c.r * 0.45f, c.g * 0.45f, c.b * 0.45f, 0.95f)
                                                   : ImVec4(0.18f, 0.19f, 0.22f, 0.9f));
        ImGui::PushStyleColor(ImGuiCol_Text, vis ? ImVec4(0.96f, 0.97f, 0.99f, 1.0f)
                                                 : ImVec4(0.55f, 0.57f, 0.62f, 1.0f));
        char btn_label[48];
        std::snprintf(btn_label, sizeof(btn_label), "%zu:%s##chip%zu", i + 1, class_label_es_utf8(cls), i);
        if (ImGui::SmallButton(btn_label)) {
            state.layer_visible[i] = !state.layer_visible[i];
        }
        ImGui::PopStyleColor(2);
    }

    ImGui::Separator();

    // ==================== 2D Image + GL_NEAREST Panoptic Bitmap Canvas ====================
    const LoadedTexture& photo_tex = tex_cache.get_or_load(*photo, project_root);
    if (photo->sharpness_score < 0.0 && photo_tex.sharpness_score >= 0.0) {
        photo->sharpness_score = photo_tex.sharpness_score;
    }
    update_overlay_texture(project, *photo, state);

    int hover_mx = -1;
    int hover_my = -1;

    if (ImGui::BeginChild("##photo_canvas_host", ImVec2(0.0f, -24.0f), false,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        Photo* split_photo = state.split_view ? project.find_photo(state.split_photo_id) : nullptr;
        const bool dual = (state.split_view && split_photo != nullptr);
        const float gap_w = dual ? 6.0f : 0.0f;
        const float canvas_w = std::max(64.0f, dual ? ((avail.x - gap_w) * 0.5f) : avail.x);
        const float canvas_h = std::max(64.0f, avail.y);

        const float img_aspect = (photo_tex.height > 0)
            ? (static_cast<float>(photo_tex.width) / static_cast<float>(photo_tex.height))
            : static_cast<float>(photo->aspect_ratio());

        float fit_w = canvas_w;
        float fit_h = fit_w / std::max(0.05f, img_aspect);
        if (fit_h > canvas_h) {
            fit_h = canvas_h;
            fit_w = fit_h * img_aspect;
        }
        fit_w = std::max(16.0f, fit_w);
        fit_h = std::max(16.0f, fit_h);

        state.zoom = std::clamp(state.zoom, 1.0f, 12.0f);
        if (state.zoom <= 1.01f) state.pan_uv = {0.5f, 0.5f};
        float draw_w = fit_w * state.zoom;
        float draw_h = fit_h * state.zoom;

        const ImVec2 cursor = ImGui::GetCursorScreenPos();
        const ImVec2 host_max(cursor.x + canvas_w, cursor.y + canvas_h);
        const ImVec2 host_cen(cursor.x + canvas_w * 0.5f, cursor.y + canvas_h * 0.5f);
        ImVec2 img_min(host_cen.x - state.pan_uv.x * draw_w, host_cen.y - state.pan_uv.y * draw_h);
        ImVec2 img_max(img_min.x + draw_w, img_min.y + draw_h);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->PushClipRect(cursor, host_max, true);
        dl->AddRectFilled(cursor, host_max, IM_COL32(18, 20, 24, 255));

        if (photo_tex.gl_id != 0) {
            dl->AddImage(static_cast<ImTextureID>(static_cast<uintptr_t>(photo_tex.gl_id)), img_min, img_max);
        }
        if (state.overlay_gl_tex != 0) {
            dl->AddImage(static_cast<ImTextureID>(static_cast<uintptr_t>(state.overlay_gl_tex)), img_min, img_max);
        }
        dl->AddRect(img_min, img_max, IM_COL32(72, 80, 96, 255), 0.0f, 0, 1.5f);

        ImGui::InvisibleButton("##photo_canvas", ImVec2(canvas_w, canvas_h));
        const ImVec2 mp = ImGui::GetMousePos();
        const bool hovered_a = ImGui::IsItemHovered();
        const bool panning_a = hovered_a && (ImGui::IsMouseDragging(ImGuiMouseButton_Middle) ||
                                             (ImGui::IsKeyDown(ImGuiKey_Space) && ImGui::IsMouseDragging(ImGuiMouseButton_Left)));
        if (panning_a && draw_w > 1.0f && draw_h > 1.0f) {
            state.pan_uv.x = std::clamp(state.pan_uv.x - io.MouseDelta.x / draw_w, 0.0f, 1.0f);
            state.pan_uv.y = std::clamp(state.pan_uv.y - io.MouseDelta.y / draw_h, 0.0f, 1.0f);
            img_min = ImVec2(host_cen.x - state.pan_uv.x * draw_w, host_cen.y - state.pan_uv.y * draw_h);
            img_max = ImVec2(img_min.x + draw_w, img_min.y + draw_h);
        }
        if (hovered_a && std::abs(io.MouseWheel) > 0.01f) {
            if (io.KeyShift) {
                const float factor = (io.MouseWheel > 0.0f) ? 1.15f : (1.0f / 1.15f);
                state.brush_radius_px = std::clamp(state.brush_radius_px * factor, 2.0f, 120.0f);
            } else {
                const glm::vec2 uv_under((mp.x - img_min.x) / std::max(1.0f, draw_w),
                                         (mp.y - img_min.y) / std::max(1.0f, draw_h));
                const float zf = (io.MouseWheel > 0.0f) ? 1.22f : (1.0f / 1.22f);
                state.zoom = std::clamp(state.zoom * zf, 1.0f, 12.0f);
                draw_w = fit_w * state.zoom;
                draw_h = fit_h * state.zoom;
                if (state.zoom <= 1.01f) {
                    state.pan_uv = {0.5f, 0.5f};
                } else {
                    state.pan_uv.x = std::clamp(uv_under.x - (mp.x - host_cen.x) / draw_w, 0.0f, 1.0f);
                    state.pan_uv.y = std::clamp(uv_under.y - (mp.y - host_cen.y) / draw_h, 0.0f, 1.0f);
                }
                img_min = ImVec2(host_cen.x - state.pan_uv.x * draw_w, host_cen.y - state.pan_uv.y * draw_h);
                img_max = ImVec2(img_min.x + draw_w, img_min.y + draw_h);
            }
        }

        const bool in_image = hovered_a && !panning_a && !ImGui::IsKeyDown(ImGuiKey_Space) &&
                              mp.x >= img_min.x && mp.x <= img_max.x &&
                              mp.y >= img_min.y && mp.y <= img_max.y;

        const auto screen_to_uv = [&](const ImVec2& p) -> glm::vec2 {
            return {
                std::clamp((p.x - img_min.x) / draw_w, 0.0f, 1.0f),
                std::clamp((p.y - img_min.y) / draw_h, 0.0f, 1.0f)
            };
        };
        const auto screen_to_mask = [&](const ImVec2& p) -> glm::vec2 {
            const glm::vec2 uv = screen_to_uv(p);
            return {uv.x * static_cast<float>(mask.width()), uv.y * static_cast<float>(mask.height())};
        };
        const auto mask_to_screen = [&](const glm::vec2& m) -> ImVec2 {
            return {
                img_min.x + (m.x / static_cast<float>(std::max(1, mask.width()))) * draw_w,
                img_min.y + (m.y / static_cast<float>(std::max(1, mask.height()))) * draw_h
            };
        };

        if (in_image) {
            const glm::vec2 mpos = screen_to_mask(mp);
            hover_mx = std::clamp(static_cast<int>(std::floor(mpos.x)), 0, mask.width() - 1);
            hover_my = std::clamp(static_cast<int>(std::floor(mpos.y)), 0, mask.height() - 1);

            // Alt+LeftClick eyedropper: pick semantic class + InstanceId under cursor
            if (io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                const std::uint8_t picked_lbl = mask.label_at(hover_mx, hover_my);
                if (const auto picked_cls = decode_semantic_label(picked_lbl)) {
                    state.active_class = *picked_cls;
                    const auto picked_inst = mask.instance_id_for_index(mask.instance_index_at(hover_mx, hover_my));
                    std::snprintf(state.active_instance_id, sizeof(state.active_instance_id), "%s", std::string(picked_inst).c_str());
                    if (state.tool == BitmapPaintTool::Eraser) state.tool = BitmapPaintTool::Brush;
                    status_out = std::string("Cuentagotas: ") + class_label_es_utf8(*picked_cls);
                }
            }
        }

        const std::uint8_t active_label = (state.tool == BitmapPaintTool::Eraser)
            ? kUnassignedLabel
            : encode_semantic_label(state.active_class);

        const auto resolve_active_instance = [&]() -> std::uint16_t {
            if (active_label == kUnassignedLabel || state.active_instance_id[0] == '\0') return 0;
            if (project.find_instance(state.active_instance_id) == nullptr) {
                project.instances.push_back({state.active_instance_id, state.active_instance_id, state.active_class,
                                             default_color_for(state.active_class), "Creado en mapa de bits 2D"});
            }
            return mask.intern_instance_id(state.active_instance_id);
        };

        const glm::vec3 tool_col = (state.tool == BitmapPaintTool::Eraser)
            ? glm::vec3(0.95f, 0.95f, 0.95f)
            : default_color_for(state.active_class);

        // ---- Tool 1 & 2: Brush & Eraser (Right-click in Brush mode acts as quick temporary Eraser) ----
        if (state.tool == BitmapPaintTool::Brush || state.tool == BitmapPaintTool::Eraser) {
            if (in_image && !io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                mask.push_undo_snapshot();
                state.stroke_active = true;
                state.right_erase_active = false;
                state.last_mask_pos = screen_to_mask(mp);
                const std::uint16_t inst = resolve_active_instance();
                mask.paint_disc(state.last_mask_pos.x, state.last_mask_pos.y, state.brush_radius_px,
                                active_label, inst, state.protect_assigned);
                modified = true;
            }
            if (state.tool == BitmapPaintTool::Brush && in_image && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                mask.push_undo_snapshot();
                state.stroke_active = true;
                state.right_erase_active = true;
                state.last_mask_pos = screen_to_mask(mp);
                mask.paint_disc(state.last_mask_pos.x, state.last_mask_pos.y, state.brush_radius_px,
                                kUnassignedLabel, 0, false);
                modified = true;
            }
            const bool active_btn_down = state.right_erase_active
                ? ImGui::IsMouseDown(ImGuiMouseButton_Right)
                : ImGui::IsMouseDown(ImGuiMouseButton_Left);
            if (state.stroke_active && active_btn_down) {
                const glm::vec2 cur_m = screen_to_mask(mp);
                if (glm::length(cur_m - state.last_mask_pos) >= 0.5f) {
                    const std::uint8_t stroke_lbl = state.right_erase_active ? kUnassignedLabel : active_label;
                    const std::uint16_t inst = state.right_erase_active ? 0 : resolve_active_instance();
                    mask.paint_stroke(state.last_mask_pos.x, state.last_mask_pos.y, cur_m.x, cur_m.y,
                                      state.brush_radius_px, stroke_lbl, inst,
                                      state.right_erase_active ? false : state.protect_assigned);
                    state.last_mask_pos = cur_m;
                    modified = true;
                }
            }
            if (state.stroke_active && !active_btn_down) {
                state.stroke_active = false;
                state.right_erase_active = false;
            }

            if (in_image) {
                const float screen_r = state.brush_radius_px * (draw_w / static_cast<float>(std::max(1, mask.width())));
                dl->AddCircle(mp, std::max(2.0f, screen_r), to_im_col(tool_col, 0.95f), 28, 1.8f);
            }
        }
        // ---- Tool 3 & 4: Line & Filled Rectangle ----
        else if (state.tool == BitmapPaintTool::Line || state.tool == BitmapPaintTool::Rect) {
            if (in_image && !io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                state.shape_dragging = true;
                state.shape_start_mask = screen_to_mask(mp);
            }
            if (state.shape_dragging) {
                const glm::vec2 cur_m = screen_to_mask(mp);
                const ImVec2 p0 = mask_to_screen(state.shape_start_mask);
                const ImVec2 p1 = mask_to_screen(cur_m);
                if (state.tool == BitmapPaintTool::Line) {
                    const float sw = std::max(2.0f, state.brush_radius_px * 2.0f * (draw_w / static_cast<float>(std::max(1, mask.width()))));
                    dl->AddLine(p0, p1, to_im_col(tool_col, 0.85f), sw);
                } else {
                    const ImVec2 rmin(std::min(p0.x, p1.x), std::min(p0.y, p1.y));
                    const ImVec2 rmax(std::max(p0.x, p1.x), std::max(p0.y, p1.y));
                    dl->AddRectFilled(rmin, rmax, to_im_col(tool_col, 0.30f));
                    dl->AddRect(rmin, rmax, to_im_col(tool_col, 0.95f), 0.0f, 0, 2.0f);
                }

                if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                    mask.push_undo_snapshot();
                    const std::uint16_t inst = resolve_active_instance();
                    if (state.tool == BitmapPaintTool::Line) {
                        mask.paint_stroke(state.shape_start_mask.x, state.shape_start_mask.y,
                                          cur_m.x, cur_m.y, state.brush_radius_px,
                                          active_label, inst, state.protect_assigned);
                    } else {
                        mask.paint_rect(static_cast<int>(state.shape_start_mask.x),
                                        static_cast<int>(state.shape_start_mask.y),
                                        static_cast<int>(cur_m.x),
                                        static_cast<int>(cur_m.y),
                                        active_label, inst, state.protect_assigned);
                    }
                    state.shape_dragging = false;
                    modified = true;
                }
            }
        }
        // ---- Tool 5: Filled Polygon (convex or concave scanline) ----
        else if (state.tool == BitmapPaintTool::Polygon) {
            if (in_image && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                state.draft_polygon_uv.push_back(screen_to_uv(mp));
            }
            if (in_image && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && state.draft_polygon_uv.size() >= 3) {
                mask.push_undo_snapshot();
                const std::uint16_t inst = resolve_active_instance();
                mask.paint_polygon_uv(state.draft_polygon_uv, active_label, inst, state.protect_assigned);
                state.draft_polygon_uv.clear();
                modified = true;
                status_out = std::string("Polígono pintado en capa ") + class_label_es_utf8(state.active_class);
            }
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                state.draft_polygon_uv.clear();
            } else if (ImGui::IsKeyPressed(ImGuiKey_Backspace) && !state.draft_polygon_uv.empty()) {
                state.draft_polygon_uv.pop_back();
            }

            if (!state.draft_polygon_uv.empty()) {
                std::vector<ImVec2> pts;
                pts.reserve(state.draft_polygon_uv.size() + 1);
                for (const auto& uv : state.draft_polygon_uv) {
                    const ImVec2 p(img_min.x + uv.x * draw_w, img_min.y + uv.y * draw_h);
                    pts.push_back(p);
                    dl->AddCircleFilled(p, 4.5f, to_im_col(tool_col, 1.0f));
                }
                if (in_image) pts.push_back(mp);
                if (pts.size() >= 2) {
                    dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), to_im_col(tool_col, 0.95f), 0, 2.0f);
                }
            }
        }
        // ---- Tool 6: Bucket Flood Fill ----
        else if (state.tool == BitmapPaintTool::Fill) {
            if (in_image && !io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                const std::uint16_t inst = resolve_active_instance();
                const std::uint16_t final_inst = (active_label == kUnassignedLabel) ? 0 : inst;
                if (mask.label_at(hover_mx, hover_my) != active_label || mask.instance_index_at(hover_mx, hover_my) != final_inst) {
                    mask.push_undo_snapshot();
                    const std::size_t filled = mask.flood_fill(hover_mx, hover_my, active_label, inst);
                    if (filled > 0) {
                        modified = true;
                        status_out = "Relleno aplicado: " + std::to_string(filled) + " píxeles.";
                    }
                }
            }
        }
        // ---- Tool 7 & 8: Structural World Vertical / Horizontal Guide Lines ----
        else if (state.tool == BitmapPaintTool::GuideVertical || state.tool == BitmapPaintTool::GuideHorizontal) {
            const bool is_vert = (state.tool == BitmapPaintTool::GuideVertical);
            const ImU32 guide_col = is_vert ? IM_COL32(80, 235, 255, 255) : IM_COL32(95, 245, 145, 255);
            if (in_image && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                state.shape_dragging = true;
                state.shape_start_mask = screen_to_uv(mp); // Store normalized UV in shape_start_mask
            }
            if (state.shape_dragging) {
                const glm::vec2 cur_uv = screen_to_uv(mp);
                const ImVec2 p0(img_min.x + state.shape_start_mask.x * draw_w, img_min.y + state.shape_start_mask.y * draw_h);
                const ImVec2 p1(img_min.x + cur_uv.x * draw_w, img_min.y + cur_uv.y * draw_h);
                dl->AddLine(p0, p1, guide_col, 2.5f);
                dl->AddCircleFilled(p0, 4.0f, guide_col);
                dl->AddCircleFilled(p1, 4.0f, guide_col);

                if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                    if (glm::length(cur_uv - state.shape_start_mask) > 0.015f) {
                        StructuralConstraint sc;
                        sc.id = std::string(is_vert ? "sc-v-" : "sc-h-") + photo->id + "-" +
                                std::to_string(photo->structural_constraints.size() + 1);
                        sc.kind = is_vert ? StructuralConstraintKind::VerticalLine : StructuralConstraintKind::HorizontalLine;
                        sc.label = is_vert ? "Línea vertical real" : "Línea horizontal real";
                        sc.points_uv = {state.shape_start_mask, cur_uv};
                        sc.known_length_m = static_cast<double>(state.guide_known_length_m);
                        sc.provenance = Provenance::Manual;
                        photo->structural_constraints.push_back(std::move(sc));
                        modified = true;
                        status_out = is_vert ? "Guía vertical añadida." : "Guía horizontal añadida.";
                    }
                    state.shape_dragging = false;
                }
            }
        }
        // ---- Tool 9: Flat / Zero-Roughness Face Polygon ----
        else if (state.tool == BitmapPaintTool::FlatFace) {
            const ImU32 flat_col = IM_COL32(250, 200, 72, 245);
            if (in_image && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                state.draft_polygon_uv.push_back(screen_to_uv(mp));
            }
            if (in_image && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && state.draft_polygon_uv.size() >= 3) {
                StructuralConstraint sc;
                sc.id = "sc-flat-" + photo->id + "-" + std::to_string(photo->structural_constraints.size() + 1);
                sc.kind = state.flat_face_kind;
                sc.label = (state.flat_face_kind == StructuralConstraintKind::FlatHorizontalPlane) ? "Suelo horizontal liso"
                         : (state.flat_face_kind == StructuralConstraintKind::FlatVerticalPlane) ? "Pared plana lisa"
                         : (state.flat_face_kind == StructuralConstraintKind::SmoothSurface) ? "Cara sin rugosidad"
                         : "Plano liso";
                sc.points_uv = state.draft_polygon_uv;
                sc.enforce_zero_roughness = true;
                sc.smoothness_strength = 1.0f;
                sc.provenance = Provenance::Manual;
                photo->structural_constraints.push_back(std::move(sc));
                state.draft_polygon_uv.clear();
                modified = true;
                status_out = "Cara plana / sin rugosidad registrada.";
            }
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                state.draft_polygon_uv.clear();
            } else if (ImGui::IsKeyPressed(ImGuiKey_Backspace) && !state.draft_polygon_uv.empty()) {
                state.draft_polygon_uv.pop_back();
            }
            if (!state.draft_polygon_uv.empty()) {
                std::vector<ImVec2> pts;
                pts.reserve(state.draft_polygon_uv.size() + 1);
                for (const auto& uv : state.draft_polygon_uv) {
                    const ImVec2 p(img_min.x + uv.x * draw_w, img_min.y + uv.y * draw_h);
                    pts.push_back(p);
                    dl->AddCircleFilled(p, 4.5f, flat_col);
                }
                if (in_image) pts.push_back(mp);
                if (pts.size() >= 2) {
                    dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), flat_col, 0, 2.2f);
                }
            }
        }
        // ---- Tool 10: Smart Edge-Aware 1-Click Object Brush (Observe 1.1) ----
        else if (state.tool == BitmapPaintTool::SmartBrush) {
            if (in_image && !io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                if (state.cached_rgba_photo_id != photo->id ||
                    state.cached_rgba_w != mask.width() || state.cached_rgba_h != mask.height() ||
                    state.cached_rgba_pixels.empty()) {
                    if (decode_photo_rgba_for_mask(*photo, project_root, mask.width(), mask.height(), state.cached_rgba_pixels)) {
                        state.cached_rgba_photo_id = photo->id;
                        state.cached_rgba_w = mask.width();
                        state.cached_rgba_h = mask.height();
                    }
                }
                if (!state.cached_rgba_pixels.empty() && state.cached_rgba_w == mask.width() && state.cached_rgba_h == mask.height()) {
                    const auto pix = grow_smart_edge_region(state.cached_rgba_pixels.data(),
                                                            mask.width(), mask.height(),
                                                            hover_mx, hover_my, state.smart_tolerance);
                    const std::uint16_t inst = resolve_active_instance();
                    const std::size_t painted = mask.paint_pixel_indices(pix, active_label, inst, state.protect_assigned);
                    if (painted > 0) {
                        modified = true;
                        status_out = "Pincel IA: pintados " + std::to_string(painted) + " píxeles hasta bordes (Tol=" +
                                     std::to_string(static_cast<int>(state.smart_tolerance)) + ").";
                    }
                } else {
                    status_out = "Pincel IA: no se pudo leer la imagen original para analizar bordes.";
                }
            }
            if (in_image) {
                dl->AddCircle(mp, 8.0f, to_im_col(tool_col, 0.95f), 20, 2.0f);
                dl->AddLine(ImVec2(mp.x - 12.0f, mp.y), ImVec2(mp.x + 12.0f, mp.y), to_im_col(tool_col, 0.85f), 1.4f);
                dl->AddLine(ImVec2(mp.x, mp.y - 12.0f), ImVec2(mp.x, mp.y + 12.0f), to_im_col(tool_col, 0.85f), 1.4f);
            }
        }
        // ---- Tool 11: Exact Manual Tie Point / Control Point Pin (Observe 1.1) ----
        else if (state.tool == BitmapPaintTool::TiePoint) {
            if (state.active_tie_point_id.empty()) state.active_tie_point_id = make_next_tie_point_id(project);
            if (in_image && !io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                const glm::vec2 uv = screen_to_uv(mp);
                const auto& cp = project.upsert_control_point_observation(state.active_tie_point_id, photo->id, uv);
                modified = true;
                status_out = "Tie Point " + cp.id + " marcado en " + photo->name +
                             " (" + std::to_string(cp.observations.size()) + " foto(s)).";
            }
            if (in_image && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                if (project.remove_control_point_observation(state.active_tie_point_id, photo->id)) {
                    modified = true;
                    status_out = "Tie Point " + state.active_tie_point_id + " quitado de " + photo->name + ".";
                }
            }
            if (in_image) {
                dl->AddLine(ImVec2(mp.x - 16.0f, mp.y), ImVec2(mp.x + 16.0f, mp.y), IM_COL32(255, 110, 215, 220), 1.4f);
                dl->AddLine(ImVec2(mp.x, mp.y - 16.0f), ImVec2(mp.x, mp.y + 16.0f), IM_COL32(255, 110, 215, 220), 1.4f);
                dl->AddCircle(mp, 6.0f, IM_COL32(255, 110, 215, 220), 16, 1.4f);
            }
        }

        // Draw existing Structural Constraints (Vertical/Horizontal lines & Flat/Smooth faces)
        if (state.show_structural_guides) {
            for (const auto& sc : photo->structural_constraints) {
                if ((sc.kind == StructuralConstraintKind::VerticalLine || sc.kind == StructuralConstraintKind::HorizontalLine) &&
                    sc.points_uv.size() >= 2) {
                    const bool is_v = (sc.kind == StructuralConstraintKind::VerticalLine);
                    const ImU32 col = is_v ? IM_COL32(72, 232, 255, 255) : IM_COL32(88, 242, 140, 255);
                    const ImVec2 p0(img_min.x + sc.points_uv[0].x * draw_w, img_min.y + sc.points_uv[0].y * draw_h);
                    const ImVec2 p1(img_min.x + sc.points_uv[1].x * draw_w, img_min.y + sc.points_uv[1].y * draw_h);
                    dl->AddLine(p0, p1, IM_COL32(10, 12, 16, 200), 4.5f);
                    dl->AddLine(p0, p1, col, 2.4f);
                    dl->AddCircleFilled(p0, 4.0f, col);
                    dl->AddCircleFilled(p1, 4.0f, col);

                    char badge[64];
                    if (sc.known_length_m > 0.001) {
                        std::snprintf(badge, sizeof(badge), "[%s %.2fm]", is_v ? "V" : "H", sc.known_length_m);
                    } else {
                        std::snprintf(badge, sizeof(badge), "[%s]", is_v ? "VERT" : "HORIZ");
                    }
                    const ImVec2 mid((p0.x + p1.x) * 0.5f + 6.0f, (p0.y + p1.y) * 0.5f - 8.0f);
                    const ImVec2 ts = ImGui::CalcTextSize(badge);
                    dl->AddRectFilled(ImVec2(mid.x - 3.0f, mid.y - 2.0f),
                                      ImVec2(mid.x + ts.x + 3.0f, mid.y + ts.y + 2.0f),
                                      IM_COL32(14, 16, 20, 215), 3.0f);
                    dl->AddText(mid, col, badge);
                } else if (sc.points_uv.size() >= 3) {
                    const ImU32 col = IM_COL32(252, 204, 76, 240);
                    std::vector<ImVec2> pts;
                    pts.reserve(sc.points_uv.size());
                    ImVec2 cen(0.0f, 0.0f);
                    for (const auto& uv : sc.points_uv) {
                        const ImVec2 p(img_min.x + uv.x * draw_w, img_min.y + uv.y * draw_h);
                        pts.push_back(p);
                        cen.x += p.x;
                        cen.y += p.y;
                    }
                    cen.x /= static_cast<float>(pts.size());
                    cen.y /= static_cast<float>(pts.size());
                    dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), col, ImDrawFlags_Closed, 2.2f);
                    const char* tag = (sc.kind == StructuralConstraintKind::FlatHorizontalPlane) ? "SUELO PLANO"
                                    : (sc.kind == StructuralConstraintKind::FlatVerticalPlane) ? "PARED LISA"
                                    : (sc.kind == StructuralConstraintKind::SmoothSurface) ? "SIN RUGOSIDAD"
                                    : "CARA PLANA";
                    const ImVec2 ts = ImGui::CalcTextSize(tag);
                    dl->AddRectFilled(ImVec2(cen.x - ts.x * 0.5f - 4.0f, cen.y - ts.y * 0.5f - 2.0f),
                                      ImVec2(cen.x + ts.x * 0.5f + 4.0f, cen.y + ts.y * 0.5f + 2.0f),
                                      IM_COL32(16, 18, 22, 215), 3.0f);
                    dl->AddText(ImVec2(cen.x - ts.x * 0.5f, cen.y - ts.y * 0.5f), col, tag);
                }
            }
        }

        if (state.show_tie_points && !project.control_points.empty()) {
            draw_tie_point_markers(dl, project, photo->id, state.active_tie_point_id, img_min, draw_w, draw_h);
        }
        if (dual) {
            dl->AddRectFilled(ImVec2(cursor.x + 6.0f, cursor.y + 6.0f), ImVec2(cursor.x + 175.0f, cursor.y + 26.0f), IM_COL32(14, 16, 22, 220), 3.0f);
            dl->AddText(ImVec2(cursor.x + 12.0f, cursor.y + 9.0f), IM_COL32(95, 215, 255, 255), ("Foto A: " + photo->name).c_str());
        }
        dl->PopClipRect();

        // ==================== Right Split Pane (Foto B) for Side-by-Side Tie Point Matching ====================
        if (dual && split_photo != nullptr) {
            const LoadedTexture& tex_b = tex_cache.get_or_load_secondary(*split_photo, project_root);
            const ImVec2 cur_b(cursor.x + canvas_w + gap_w, cursor.y);
            const ImVec2 max_b(cur_b.x + canvas_w, cur_b.y + canvas_h);
            const ImVec2 cen_b(cur_b.x + canvas_w * 0.5f, cur_b.y + canvas_h * 0.5f);

            const float asp_b = (tex_b.height > 0)
                ? (static_cast<float>(tex_b.width) / static_cast<float>(tex_b.height))
                : static_cast<float>(split_photo->aspect_ratio());
            float fit_bw = canvas_w;
            float fit_bh = fit_bw / std::max(0.05f, asp_b);
            if (fit_bh > canvas_h) {
                fit_bh = canvas_h;
                fit_bw = fit_bh * asp_b;
            }
            fit_bw = std::max(16.0f, fit_bw);
            fit_bh = std::max(16.0f, fit_bh);

            state.split_zoom = std::clamp(state.split_zoom, 1.0f, 12.0f);
            if (state.split_zoom <= 1.01f) state.split_pan_uv = {0.5f, 0.5f};
            float draw_bw = fit_bw * state.split_zoom;
            float draw_bh = fit_bh * state.split_zoom;
            ImVec2 b_min(cen_b.x - state.split_pan_uv.x * draw_bw, cen_b.y - state.split_pan_uv.y * draw_bh);
            ImVec2 b_max(b_min.x + draw_bw, b_min.y + draw_bh);

            ImGui::SetCursorScreenPos(cur_b);
            dl->PushClipRect(cur_b, max_b, true);
            dl->AddRectFilled(cur_b, max_b, IM_COL32(18, 20, 24, 255));
            if (tex_b.gl_id != 0) {
                dl->AddImage(static_cast<ImTextureID>(static_cast<uintptr_t>(tex_b.gl_id)), b_min, b_max);
            }
            dl->AddRect(b_min, b_max, IM_COL32(180, 96, 152, 220), 0.0f, 0, 1.5f);

            ImGui::InvisibleButton("##photo_canvas_b", ImVec2(canvas_w, canvas_h));
            const bool hov_b = ImGui::IsItemHovered();
            const bool pan_b = hov_b && (ImGui::IsMouseDragging(ImGuiMouseButton_Middle) ||
                                         (ImGui::IsKeyDown(ImGuiKey_Space) && ImGui::IsMouseDragging(ImGuiMouseButton_Left)));
            if (pan_b && draw_bw > 1.0f && draw_bh > 1.0f) {
                state.split_pan_uv.x = std::clamp(state.split_pan_uv.x - io.MouseDelta.x / draw_bw, 0.0f, 1.0f);
                state.split_pan_uv.y = std::clamp(state.split_pan_uv.y - io.MouseDelta.y / draw_bh, 0.0f, 1.0f);
                b_min = ImVec2(cen_b.x - state.split_pan_uv.x * draw_bw, cen_b.y - state.split_pan_uv.y * draw_bh);
                b_max = ImVec2(b_min.x + draw_bw, b_min.y + draw_bh);
            }
            if (hov_b && std::abs(io.MouseWheel) > 0.01f) {
                const glm::vec2 uvb((mp.x - b_min.x) / std::max(1.0f, draw_bw),
                                    (mp.y - b_min.y) / std::max(1.0f, draw_bh));
                const float zf = (io.MouseWheel > 0.0f) ? 1.22f : (1.0f / 1.22f);
                state.split_zoom = std::clamp(state.split_zoom * zf, 1.0f, 12.0f);
                draw_bw = fit_bw * state.split_zoom;
                draw_bh = fit_bh * state.split_zoom;
                if (state.split_zoom <= 1.01f) {
                    state.split_pan_uv = {0.5f, 0.5f};
                } else {
                    state.split_pan_uv.x = std::clamp(uvb.x - (mp.x - cen_b.x) / draw_bw, 0.0f, 1.0f);
                    state.split_pan_uv.y = std::clamp(uvb.y - (mp.y - cen_b.y) / draw_bh, 0.0f, 1.0f);
                }
                b_min = ImVec2(cen_b.x - state.split_pan_uv.x * draw_bw, cen_b.y - state.split_pan_uv.y * draw_bh);
                b_max = ImVec2(b_min.x + draw_bw, b_min.y + draw_bh);
            }
            const bool in_b = hov_b && !pan_b && !ImGui::IsKeyDown(ImGuiKey_Space) &&
                              mp.x >= b_min.x && mp.x <= b_max.x && mp.y >= b_min.y && mp.y <= b_max.y;
            if (in_b) {
                if (state.active_tie_point_id.empty()) state.active_tie_point_id = make_next_tie_point_id(project);
                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    const glm::vec2 uv_b(std::clamp((mp.x - b_min.x) / draw_bw, 0.0f, 1.0f),
                                         std::clamp((mp.y - b_min.y) / draw_bh, 0.0f, 1.0f));
                    const auto& cp = project.upsert_control_point_observation(state.active_tie_point_id, split_photo->id, uv_b);
                    modified = true;
                    status_out = "Tie Point " + cp.id + " emparejado en Foto B (" + split_photo->name + ", " +
                                 std::to_string(cp.observations.size()) + " foto(s)).";
                } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                    if (project.remove_control_point_observation(state.active_tie_point_id, split_photo->id)) {
                        modified = true;
                        status_out = "Tie Point " + state.active_tie_point_id + " quitado de Foto B.";
                    }
                }
                dl->AddLine(ImVec2(mp.x - 16.0f, mp.y), ImVec2(mp.x + 16.0f, mp.y), IM_COL32(255, 110, 215, 220), 1.4f);
                dl->AddLine(ImVec2(mp.x, mp.y - 16.0f), ImVec2(mp.x, mp.y + 16.0f), IM_COL32(255, 110, 215, 220), 1.4f);
                dl->AddCircle(mp, 6.0f, IM_COL32(255, 110, 215, 220), 16, 1.4f);
            }
            if (state.show_tie_points && !project.control_points.empty()) {
                draw_tie_point_markers(dl, project, split_photo->id, state.active_tie_point_id, b_min, draw_bw, draw_bh);
            }
            dl->AddRectFilled(ImVec2(cur_b.x + 6.0f, cur_b.y + 6.0f), ImVec2(cur_b.x + 195.0f, cur_b.y + 26.0f), IM_COL32(14, 16, 22, 220), 3.0f);
            dl->AddText(ImVec2(cur_b.x + 12.0f, cur_b.y + 9.0f), IM_COL32(252, 130, 210, 255), ("Foto B: " + split_photo->name).c_str());
            dl->PopClipRect();
        }

        // Refresh overlay texture & lightweight mask summary immediately if we painted on this frame
        if (modified) {
            if (state.tool != BitmapPaintTool::TiePoint) {
                photo->mask_dirty = true;
            }
            if (photo->mask_review_state == MaskReviewState::Untouched && state.tool != BitmapPaintTool::TiePoint) {
                photo->mask_review_state = MaskReviewState::InProgress;
            }
            photo->sync_mask_summary();
            update_overlay_texture(project, *photo, state);
        }
    }
    ImGui::EndChild();

    // ==================== Live Pixel Inspector Footer ====================
    const std::string base_name = class_label_es_utf8(project.default_unassigned_class);
    if (hover_mx >= 0 && hover_my >= 0) {
        const std::uint8_t lbl = mask.label_at(hover_mx, hover_my);
        const auto cls_opt = decode_semantic_label(lbl);
        const auto inst_sv = mask.instance_id_for_index(mask.instance_index_at(hover_mx, hover_my));
        std::string cls_desc = cls_opt.has_value()
            ? (std::to_string(lbl) + ": " + class_label_es_utf8(*cls_opt))
            : ("0: Base (" + base_name + ")");
        if (!inst_sv.empty()) {
            cls_desc += " #" + std::string(inst_sv);
        }
        ImGui::TextDisabled("Mapa %dx%d | (%d,%d) -> [%s] | Zoom %.0f%% (Rueda: zoom, Shift+Rueda: tam, Espacio/Medio: mover)",
                            mask.width(), mask.height(), hover_mx, hover_my, cls_desc.c_str(), state.zoom * 100.0f);
    } else {
        ImGui::TextDisabled("%s (%dx%d) | Zoom %.0f%% | Teclas: B/W(IA)/E/T(TP)/L/R/P/G/V/H/F, Inicio=100%%, Enter=OK",
                            photo->name.c_str(), photo->width, photo->height, state.zoom * 100.0f);
    }

    return modified;
}

} // namespace observe::app
