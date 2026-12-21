#include "photo_layer_editor.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>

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
        case SC::Count: break;
    }
    return "Estático";
}

} // namespace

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
        ImGui::TextDisabled("Usa 'Archivo -> Añadir fotos...' o el botón '+ Añadir fotos' en el panel izquierdo.");
        return false;
    }

    // ==================== Top 2D Layer Toolbar ====================
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8.0f, 4.0f));

    if (!state.drawing_polygon) {
        if (ImGui::Button("+ Dibujar región (Polígono)")) {
            state.drawing_polygon = true;
            state.draft_polygon_uv.clear();
            status_out = "Modo dibujo 2D: clic izquierdo añade vértices, clic derecho cierra la región.";
        }
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.84f, 0.48f, 0.14f, 1.0f));
        if (ImGui::Button("Cerrar polígono") && state.draft_polygon_uv.size() >= 3) {
            SemanticRegion reg;
            reg.id = "reg-" + photo->id + "-" + std::to_string(photo->regions.size() + 1);
            reg.semantic_class = state.active_draw_class;
            reg.instance_id = state.active_instance_id;
            reg.polygon_uv = state.draft_polygon_uv;
            reg.provenance = Provenance::Manual;
            reg.confidence = 1.0;

            // Automatically register new InstanceId in the project catalog if provided
            if (!reg.instance_id.empty() && project.find_instance(reg.instance_id) == nullptr) {
                project.instances.push_back({
                    reg.instance_id,
                    reg.instance_id,
                    reg.semantic_class,
                    default_color_for(reg.semantic_class),
                    "Creado desde editor 2D"});
            }

            photo->upsert_region_safe(reg);
            state.draft_polygon_uv.clear();
            state.drawing_polygon = false;
            modified = true;
            status_out = std::string("Región creada: ") + class_label_es_utf8(reg.semantic_class) +
                         (reg.instance_id.empty() ? "" : (" #" + reg.instance_id));
        }
        ImGui::PopStyleColor();
        ImGui::SameLine();
        if (ImGui::Button("Cancelar")) {
            state.draft_polygon_uv.clear();
            state.drawing_polygon = false;
        }
    }

    ImGui::SameLine();
    ImGui::SetNextItemWidth(135.0f);
    if (ImGui::BeginCombo("Clase##drawcls", class_label_es_utf8(state.active_draw_class))) {
        for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
            const auto cls = static_cast<SemanticClass>(i);
            const bool sel = (cls == state.active_draw_class);
            const glm::vec3 c = default_color_for(cls);
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(c.r, c.g, c.b, 1.0f));
            if (ImGui::Selectable(class_label_es_utf8(cls), sel)) {
                state.active_draw_class = cls;
            }
            ImGui::PopStyleColor();
            if (sel) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }

    ImGui::SameLine();
    ImGui::SetNextItemWidth(130.0f);
    ImGui::InputTextWithHint("##instid", "ID opcional (ej. statue-01)", state.active_instance_id,
                             sizeof(state.active_instance_id));

    ImGui::SameLine();
    ImGui::SetNextItemWidth(100.0f);
    ImGui::SliderFloat("Opacidad", &state.overlay_opacity, 0.05f, 0.85f, "%.2f");

    ImGui::PopStyleVar();

    // Quick visibility toggle chips for all 9 semantic layers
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
        std::snprintf(btn_label, sizeof(btn_label), "%s##chip%zu", class_label_es_utf8(cls), i);
        if (ImGui::SmallButton(btn_label)) {
            state.layer_visible[i] = !state.layer_visible[i];
        }
        ImGui::PopStyleColor(2);
    }

    ImGui::Separator();

    // ==================== 2D Image + Vector Semantic Overlay Canvas ====================
    const LoadedTexture& tex = tex_cache.get_or_load(*photo, project_root);

    if (ImGui::BeginChild("##photo_canvas_host", ImVec2(0.0f, -24.0f), false,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float canvas_w = std::max(64.0f, avail.x);
        const float canvas_h = std::max(64.0f, avail.y);

        const float img_aspect = (tex.height > 0)
            ? (static_cast<float>(tex.width) / static_cast<float>(tex.height))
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

        if (tex.gl_id != 0) {
            dl->AddImage(static_cast<ImTextureID>(static_cast<uintptr_t>(tex.gl_id)), img_min, img_max);
        }
        dl->AddRect(img_min, img_max, IM_COL32(72, 80, 96, 255), 0.0f, 0, 1.5f);

        // Interactive canvas hit area matching full child region cleanly
        ImGui::InvisibleButton("##photo_canvas", ImVec2(canvas_w, canvas_h));
        const ImVec2 mp = ImGui::GetMousePos();
        const bool hovered = ImGui::IsItemHovered() &&
                             mp.x >= img_min.x && mp.x <= img_max.x &&
                             mp.y >= img_min.y && mp.y <= img_max.y;

        const auto uv_to_screen = [&](const glm::vec2& uv) -> ImVec2 {
            return ImVec2(img_min.x + uv.x * draw_w, img_min.y + uv.y * draw_h);
        };

        // Draw existing semantic regions
        for (std::size_t r = 0; r < photo->regions.size(); ++r) {
            const auto& reg = photo->regions[r];
            const auto cls_idx = static_cast<std::size_t>(reg.semantic_class);
            if (cls_idx >= kSemanticClassCount || !state.layer_visible[cls_idx]) continue;
            if (reg.polygon_uv.size() < 3) continue;

            glm::vec3 col = default_color_for(reg.semantic_class);
            if (!reg.instance_id.empty()) {
                if (const auto* inst = project.find_instance(reg.instance_id)) {
                    col = inst->color;
                }
            }

            std::vector<ImVec2> pts;
            pts.reserve(reg.polygon_uv.size());
            ImVec2 centroid(0.0f, 0.0f);
            for (const auto& uv : reg.polygon_uv) {
                const ImVec2 p = uv_to_screen(uv);
                pts.push_back(p);
                centroid.x += p.x;
                centroid.y += p.y;
            }
            centroid.x /= static_cast<float>(pts.size());
            centroid.y /= static_cast<float>(pts.size());

            const bool is_sel = (static_cast<int>(r) == state.selected_region_idx);
            dl->AddConvexPolyFilled(pts.data(), static_cast<int>(pts.size()),
                                    to_im_col(col, is_sel ? std::min(0.75f, state.overlay_opacity + 0.18f) : state.overlay_opacity));
            dl->AddPolyline(pts.data(), static_cast<int>(pts.size()),
                            to_im_col(col, 0.98f), ImDrawFlags_Closed, is_sel ? 3.0f : 1.8f);

            std::string badge = class_label_es_utf8(reg.semantic_class);
            if (!reg.instance_id.empty()) {
                badge += " #" + reg.instance_id;
            }
            const ImVec2 ts = ImGui::CalcTextSize(badge.c_str());
            const ImVec2 bmin(centroid.x - ts.x * 0.5f - 5.0f, centroid.y - ts.y * 0.5f - 2.0f);
            const ImVec2 bmax(centroid.x + ts.x * 0.5f + 5.0f, centroid.y + ts.y * 0.5f + 2.0f);
            dl->AddRectFilled(bmin, bmax, IM_COL32(16, 18, 22, 205), 3.0f);
            dl->AddRect(bmin, bmax, to_im_col(col, 0.95f), 3.0f);
            dl->AddText(ImVec2(bmin.x + 5.0f, bmin.y + 2.0f), IM_COL32(242, 245, 250, 255), badge.c_str());
        }

        // Interactive polygon drawing
        if (state.drawing_polygon) {
            const glm::vec3 draw_col = default_color_for(state.active_draw_class);
            if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                const glm::vec2 uv(
                    std::clamp((mp.x - img_min.x) / draw_w, 0.0f, 1.0f),
                    std::clamp((mp.y - img_min.y) / draw_h, 0.0f, 1.0f));
                state.draft_polygon_uv.push_back(uv);
            }
            if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right) && state.draft_polygon_uv.size() >= 3) {
                SemanticRegion reg;
                reg.id = "reg-" + photo->id + "-" + std::to_string(photo->regions.size() + 1);
                reg.semantic_class = state.active_draw_class;
                reg.instance_id = state.active_instance_id;
                reg.polygon_uv = state.draft_polygon_uv;
                reg.provenance = Provenance::Manual;
                reg.confidence = 1.0;

                if (!reg.instance_id.empty() && project.find_instance(reg.instance_id) == nullptr) {
                    project.instances.push_back({
                        reg.instance_id, reg.instance_id, reg.semantic_class,
                        default_color_for(reg.semantic_class), "Creado desde editor 2D"});
                }
                photo->upsert_region_safe(reg);
                state.draft_polygon_uv.clear();
                state.drawing_polygon = false;
                modified = true;
                status_out = std::string("Región guardada: ") + class_label_es_utf8(reg.semantic_class);
            }

            if (!state.draft_polygon_uv.empty()) {
                std::vector<ImVec2> pts;
                for (const auto& uv : state.draft_polygon_uv) {
                    const ImVec2 p = uv_to_screen(uv);
                    pts.push_back(p);
                    dl->AddCircleFilled(p, 4.5f, to_im_col(draw_col, 1.0f));
                }
                if (hovered) {
                    pts.push_back(mp);
                }
                if (pts.size() >= 2) {
                    dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), to_im_col(draw_col, 0.95f), 0, 2.0f);
                }
            }
        }
    }
    ImGui::EndChild();

    // Subtle footer inside 2D editor
    ImGui::TextDisabled("%s (%dx%d)  |  %zu regiones%s",
                        photo->name.c_str(), photo->width, photo->height, photo->regions.size(),
                        tex.is_placeholder ? "  |  Vista previa demo (usa '+ Fotos' para cargar fotos reales)" : "");

    return modified;
}

} // namespace observe::app
