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
        else if (ImGui::IsKeyPressed(ImGuiKey_L)) state.tool = BitmapPaintTool::Line;
        else if (ImGui::IsKeyPressed(ImGuiKey_R)) state.tool = BitmapPaintTool::Rect;
        else if (ImGui::IsKeyPressed(ImGuiKey_P)) state.tool = BitmapPaintTool::Polygon;
        else if (ImGui::IsKeyPressed(ImGuiKey_G)) state.tool = BitmapPaintTool::Fill;
        else if (ImGui::IsKeyPressed(ImGuiKey_V)) state.tool = BitmapPaintTool::GuideVertical;
        else if (ImGui::IsKeyPressed(ImGuiKey_H)) state.tool = BitmapPaintTool::GuideHorizontal;
        else if (ImGui::IsKeyPressed(ImGuiKey_F)) state.tool = BitmapPaintTool::FlatFace;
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
    tool_button("Goma (0)", BitmapPaintTool::Eraser); ImGui::SameLine();
    tool_button("Línea", BitmapPaintTool::Line); ImGui::SameLine();
    tool_button("Rectángulo", BitmapPaintTool::Rect); ImGui::SameLine();
    tool_button("Polígono", BitmapPaintTool::Polygon); ImGui::SameLine();
    tool_button("Rellenar", BitmapPaintTool::Fill); ImGui::SameLine();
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

    if (state.tool == BitmapPaintTool::GuideVertical || state.tool == BitmapPaintTool::GuideHorizontal) {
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
    ImGui::SetNextItemWidth(88.0f);
    ImGui::SliderFloat("Opacidad", &state.overlay_opacity, 0.05f, 0.85f, "%.2f");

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
        const float canvas_w = std::max(64.0f, avail.x);
        const float canvas_h = std::max(64.0f, avail.y);

        const float img_aspect = (photo_tex.height > 0)
            ? (static_cast<float>(photo_tex.width) / static_cast<float>(photo_tex.height))
            : static_cast<float>(photo->aspect_ratio());

        float draw_w = canvas_w;
        float draw_h = draw_w / std::max(0.05f, img_aspect);
        if (draw_h > canvas_h) {
            draw_h = canvas_h;
            draw_w = draw_h * img_aspect;
        }
        draw_w = std::max(16.0f, draw_w);
        draw_h = std::max(16.0f, draw_h);

        const ImVec2 cursor = ImGui::GetCursorScreenPos();
        const ImVec2 img_min(cursor.x + (canvas_w - draw_w) * 0.5f, cursor.y + (canvas_h - draw_h) * 0.5f);
        const ImVec2 img_max(img_min.x + draw_w, img_min.y + draw_h);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(cursor, ImVec2(cursor.x + canvas_w, cursor.y + canvas_h), IM_COL32(18, 20, 24, 255));

        if (photo_tex.gl_id != 0) {
            dl->AddImage(static_cast<ImTextureID>(static_cast<uintptr_t>(photo_tex.gl_id)), img_min, img_max);
        }
        if (state.overlay_gl_tex != 0) {
            dl->AddImage(static_cast<ImTextureID>(static_cast<uintptr_t>(state.overlay_gl_tex)), img_min, img_max);
        }
        dl->AddRect(img_min, img_max, IM_COL32(72, 80, 96, 255), 0.0f, 0, 1.5f);

        ImGui::InvisibleButton("##photo_canvas", ImVec2(canvas_w, canvas_h));
        const ImVec2 mp = ImGui::GetMousePos();
        const bool in_image = ImGui::IsItemHovered() &&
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

            // Mouse wheel smoothly adjusts brush radius
            if (std::abs(io.MouseWheel) > 0.01f) {
                const float factor = (io.MouseWheel > 0.0f) ? 1.15f : (1.0f / 1.15f);
                state.brush_radius_px = std::clamp(state.brush_radius_px * factor, 2.0f, 120.0f);
            }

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

        // Refresh overlay texture & lightweight mask summary immediately if we painted on this frame
        if (modified) {
            photo->mask_dirty = true;
            if (photo->mask_review_state == MaskReviewState::Untouched) {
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
        ImGui::TextDisabled("Mapa %dx%d | Píxel (%d,%d) -> [%s] | Rueda: tam, Clic der: goma, Alt+Clic: cuentagotas, Enter: OK",
                            mask.width(), mask.height(), hover_mx, hover_my, cls_desc.c_str());
    } else {
        ImGui::TextDisabled("%s (%dx%d) | Base (0)=%s | Teclas: B/E/L/R/P/G/V/H/F, 1..0 clases, Enter=OK",
                            photo->name.c_str(), photo->width, photo->height, base_name.c_str());
    }

    return modified;
}

} // namespace observe::app
