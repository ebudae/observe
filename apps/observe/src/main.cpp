#include "asset_importers.hpp"
#include "file_dialogs.hpp"
#include "imgui_sdl2_bridge.hpp"
#include "logger.hpp"
#include "photo_layer_editor.hpp"

#include "observe/core/demo_project.hpp"
#include "observe/core/pipeline.hpp"
#include "observe/core/project.hpp"
#include "observe/core/serialization.hpp"
#include "observe/render/camera.hpp"
#include "observe/render/opengl_backend.hpp"

#include <SDL2/SDL.h>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>
#include <imgui_impl_opengl2.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace observe::core;
using namespace observe::render;
using namespace observe::app;

enum class CenterViewMode {
    Model3D,
    PhotoLayers2D
};

struct LayoutMetrics {
    float left_width = 270.0f;
    float right_width = 340.0f;
    float bottom_height = 172.0f;
    float splitter_thickness = 4.0f;
};

struct AppState {
    Project project;
    std::filesystem::path current_project_path;
    std::size_t active_group_idx = 0;
    std::size_t selected_camera_idx = 0;

    CenterViewMode center_mode = CenterViewMode::Model3D;
    LayoutMetrics layout;
    OrbitCamera camera;
    PhotoTextureCache tex_cache;
    PhotoLayerEditorState layer_editor;

    // 3D viewport layer toggles
    bool show_priors = true;
    bool show_computed = true;
    bool show_camera_thumbnails = true;
    bool show_point_cloud = true;
    bool show_models_solid = true;
    bool show_models_wireframe = true;
    bool show_grid = true;
    bool model_only_filter = false;

    // 3D interactive gizmo state (0=X, 1=Y, 2=Z, -1=none)
    int gizmo_hovered_axis = -1;
    int gizmo_active_axis = -1;
    glm::dvec3 gizmo_drag_start_pos{0.0};
    float gizmo_drag_start_t = 0.0f;
    double blur_threshold = kDefaultBlurThreshold;

    // Modals
    bool open_new_project_modal = false;
    char new_project_name[128] = "Nuevo Proyecto Fotogrametria";
    bool new_project_use_demo = false;

    bool open_new_group_modal = false;
    char new_group_name[128] = "Grupo Nuevo";

    char new_instance_id_buf[64] = "";
    char new_instance_label_buf[64] = "";

    // Bottom pane tab & logs
    int bottom_tab = 0; // 0 = Tira de Fotos, 1 = Consola
    std::string status_message = "Listo";
    std::vector<std::string> console_logs;

    void log(const std::string& msg) {
        status_message = msg;
        console_logs.push_back(msg);
        if (console_logs.size() > 200) {
            console_logs.erase(console_logs.begin());
        }
        log_message(LogLevel::Info, msg);
    }
};

const char* semantic_label_es(SemanticClass cls) {
    switch (cls) {
        case SemanticClass::Sky: return "Cielo";
        case SemanticClass::Static: return "Estático";
        case SemanticClass::Intermittent: return "Intermitente";
        case SemanticClass::Dynamic: return "Dinámico";
        case SemanticClass::Person: return "Persona";
        case SemanticClass::Tree: return "Árbol";
        case SemanticClass::Ground: return "Suelo";
        case SemanticClass::Identified: return "Con ID";
        case SemanticClass::Repetitive: return "Repetitivo";
        case SemanticClass::Reflective: return "Reflejo";
        case SemanticClass::Count: break;
    }
    return "Estático";
}

void apply_ableton_studio_theme() {
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowPadding = ImVec2(8.0f, 8.0f);
    s.FramePadding = ImVec2(7.0f, 4.0f);
    s.ItemSpacing = ImVec2(7.0f, 5.0f);
    s.ItemInnerSpacing = ImVec2(5.0f, 4.0f);
    s.WindowRounding = 0.0f; // Crisp Ableton-style tiled corners
    s.ChildRounding = 2.0f;
    s.FrameRounding = 3.0f;
    s.TabRounding = 3.0f;
    s.ScrollbarRounding = 3.0f;
    s.GrabRounding = 2.0f;
    s.WindowBorderSize = 1.0f;
    s.ChildBorderSize = 1.0f;
    s.FrameBorderSize = 0.0f;
    s.ScrollbarSize = 11.0f;
    s.WindowMinSize = ImVec2(4.0f, 4.0f); // Allow crisp 4px Ableton-style splitters without 32px clamping

    ImVec4* c = s.Colors;
    c[ImGuiCol_Text]                 = ImVec4(0.92f, 0.94f, 0.96f, 1.00f);
    c[ImGuiCol_TextDisabled]         = ImVec4(0.55f, 0.58f, 0.64f, 1.00f);
    c[ImGuiCol_WindowBg]             = ImVec4(0.14f, 0.15f, 0.17f, 1.00f);
    c[ImGuiCol_ChildBg]              = ImVec4(0.12f, 0.13f, 0.15f, 1.00f);
    c[ImGuiCol_PopupBg]              = ImVec4(0.15f, 0.16f, 0.19f, 0.98f);
    c[ImGuiCol_Border]               = ImVec4(0.24f, 0.26f, 0.30f, 1.00f);
    c[ImGuiCol_FrameBg]              = ImVec4(0.19f, 0.21f, 0.24f, 1.00f);
    c[ImGuiCol_FrameBgHovered]       = ImVec4(0.25f, 0.27f, 0.31f, 1.00f);
    c[ImGuiCol_FrameBgActive]        = ImVec4(0.30f, 0.33f, 0.38f, 1.00f);
    c[ImGuiCol_TitleBg]              = ImVec4(0.11f, 0.12f, 0.14f, 1.00f);
    c[ImGuiCol_TitleBgActive]        = ImVec4(0.13f, 0.14f, 0.17f, 1.00f);
    c[ImGuiCol_MenuBarBg]            = ImVec4(0.11f, 0.12f, 0.14f, 1.00f);
    c[ImGuiCol_ScrollbarBg]          = ImVec4(0.10f, 0.11f, 0.13f, 1.00f);
    c[ImGuiCol_ScrollbarGrab]        = ImVec4(0.28f, 0.30f, 0.35f, 1.00f);
    c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.38f, 0.41f, 0.48f, 1.00f);
    c[ImGuiCol_CheckMark]            = ImVec4(0.95f, 0.64f, 0.20f, 1.00f);
    c[ImGuiCol_SliderGrab]           = ImVec4(0.92f, 0.60f, 0.18f, 1.00f);
    c[ImGuiCol_SliderGrabActive]     = ImVec4(0.98f, 0.72f, 0.28f, 1.00f);
    c[ImGuiCol_Button]               = ImVec4(0.22f, 0.24f, 0.28f, 1.00f);
    c[ImGuiCol_ButtonHovered]        = ImVec4(0.29f, 0.32f, 0.38f, 1.00f);
    c[ImGuiCol_ButtonActive]         = ImVec4(0.88f, 0.56f, 0.16f, 1.00f);
    c[ImGuiCol_Header]               = ImVec4(0.23f, 0.26f, 0.31f, 1.00f);
    c[ImGuiCol_HeaderHovered]        = ImVec4(0.30f, 0.34f, 0.41f, 1.00f);
    c[ImGuiCol_HeaderActive]         = ImVec4(0.85f, 0.55f, 0.18f, 0.85f);
    c[ImGuiCol_Separator]            = ImVec4(0.24f, 0.26f, 0.30f, 1.00f);
    c[ImGuiCol_Tab]                  = ImVec4(0.16f, 0.17f, 0.20f, 1.00f);
    c[ImGuiCol_TabHovered]           = ImVec4(0.28f, 0.31f, 0.37f, 1.00f);
    c[ImGuiCol_TabSelected]          = ImVec4(0.24f, 0.28f, 0.34f, 1.00f);
    c[ImGuiCol_TabSelectedOverline]  = ImVec4(0.95f, 0.64f, 0.20f, 1.00f);
}

void load_crisp_windows_fonts() {
    ImGuiIO& io = ImGui::GetIO();
    const char* segoe_path = "C:\\Windows\\Fonts\\segoeui.ttf";
    std::error_code ec;
    if (std::filesystem::exists(segoe_path, ec) && !ec) {
        ImFontConfig cfg;
        cfg.OversampleH = 3;
        cfg.OversampleV = 2;
        cfg.PixelSnapH = true;
        io.Fonts->AddFontFromFileTTF(segoe_path, 16.5f, &cfg, io.Fonts->GetGlyphRangesDefault());
    } else {
        io.Fonts->AddFontDefault();
    }
}

int run_headless_smoke_test(const Project& proj) {
    PipelineRunner runner;
    runner.add_stage(std::make_unique<SemanticValidationStage>());

    PipelineContext ctx;
    ctx.project = const_cast<Project*>(&proj);
    ctx.target_group_id = proj.groups.empty() ? "" : proj.groups.back().id;

    const StageResult res = runner.run(ctx);
    std::cout << "[Observe Smoke Test] Project: " << proj.name
              << " | Groups: " << proj.groups.size()
              << " | Photos: " << proj.photos.size() << "\n";
    for (const auto& line : ctx.logs) {
        std::cout << "  " << line << "\n";
    }
    return res.success ? 0 : 1;
}

Group* resolve_editable_atomic_group(AppState& state) {
    if (state.project.groups.empty()) return nullptr;
    Group& active = state.project.groups[state.active_group_idx];
    if (active.kind == GroupKind::Atomic) {
        return &active;
    }
    // If currently viewing a Merged group, attach imported assets to its first Atomic child
    for (const auto& ch : active.merged_children) {
        if (Group* cg = state.project.find_group(ch.child_group_id)) {
            if (cg->kind == GroupKind::Atomic) return cg;
        }
    }
    for (auto& g : state.project.groups) {
        if (g.kind == GroupKind::Atomic) return &g;
    }
    return nullptr;
}

void action_open_project(AppState& state) {
    if (auto path = open_project_dialog()) {
        std::string err;
        if (auto loaded = load_project_file(*path, &err)) {
            state.project = std::move(*loaded);
            state.current_project_path = *path;
            state.project.root_directory = path->parent_path().string();
            state.active_group_idx = 0;
            state.selected_camera_idx = 0;
            state.gizmo_active_axis = -1;
            state.gizmo_hovered_axis = -1;
            state.layer_editor.cached_photo_id.clear();
            state.layer_editor.draft_polygon_uv.clear();
            state.tex_cache.clear();
            state.log("Proyecto abierto: " + path->filename().string());
        } else {
            state.log("Error al abrir proyecto: " + err);
        }
    }
}

void action_save_project(AppState& state, bool force_dialog) {
    std::filesystem::path target = state.current_project_path;
    if (force_dialog || target.empty()) {
        const std::string def_name = state.project.id + ".observe.json";
        auto picked = save_project_dialog(def_name);
        if (!picked) return;
        target = *picked;
    }
    std::string err;
    if (save_project_file(state.project, target, &err)) {
        state.current_project_path = target;
        state.project.root_directory = target.parent_path().string();
        state.log("Proyecto guardado: " + target.string());
    } else {
        state.log("Error al guardar: " + err);
    }
}

void import_photo_files_into_group(AppState& state,
                                   Group* target_group,
                                   const std::vector<std::filesystem::path>& files) {
    if (!target_group || files.empty()) return;

    const std::size_t n = files.size();

    for (std::size_t i = 0; i < n; ++i) {
        const auto& fp = files[i];
        Photo ph;
        ph.id = "photo-" + std::to_string(state.project.photos.size() + 1);
        ph.name = fp.filename().string();
        ph.file_path = fp.string();
        ph.capture_session_id = "session-" + target_group->id;
        ph.additive_mode = AdditiveMode::FillAndRefine;
        ph.integrated_in_model = false; // Pending additive update (Rule R-09)
        // Rule R-03: Priors are optional — imported photos start without a fake auto-generated pose.
        ph.prior_pose = std::nullopt;

        int w = 1920, h = 1080;
        if (probe_photo_dimensions(fp, w, h)) {
            ph.width = w;
            ph.height = h;
        }

        // Automatically read JPEG EXIF (phone make/model/focal/orientation) & bind shared CameraProfile (Rule R-10)
        const ExifMetadata exif = read_jpeg_exif_file(fp);
        if (exif.orientation == 6 || exif.orientation == 8) {
            std::swap(ph.width, ph.height);
        }
        CameraProfile& cam_prof = state.project.find_or_create_camera_profile_from_exif(exif, ph.width, ph.height);
        ph.camera_profile_id = cam_prof.id;
        ph.intrinsics = cam_prof.intrinsics;

        target_group->photo_ids.push_back(ph.id);
        state.project.photos.push_back(std::move(ph));
    }

    state.project.mark_dependents_dirty(target_group->id);
    const auto pending = state.project.pending_additive_photos(target_group->id);
    std::string cam_summary;
    if (!state.project.photos.empty()) {
        if (const auto* cp = state.project.find_camera_profile(state.project.photos.back().camera_profile_id)) {
            char fbuf[96];
            std::snprintf(fbuf, sizeof(fbuf), " | Perfil: %s (%.1fmm, FOV %.1f deg)",
                          cp->make_model.c_str(), cp->focal_mm, cp->intrinsics.fov_y_deg);
            cam_summary = fbuf;
        }
    }
    state.log("Añadidas " + std::to_string(files.size()) + " foto(s) sin pose previa a '" + target_group->name +
              "' (" + std::to_string(pending.size()) + " pendientes)" + cam_summary);
}

int hit_test_translation_gizmo(const OrbitCamera& camera,
                               const ViewportRect& vp,
                               const glm::vec3& origin,
                               float gizmo_len,
                               float mouse_x,
                               float mouse_y) {
    const Ray3D ray = camera.screen_to_ray(mouse_x, mouse_y, vp);
    const glm::vec3 dirs[3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    int best_axis = -1;
    float best_dist = gizmo_len * 0.18f;

    for (int a = 0; a < 3; ++a) {
        float dist = 1e9f;
        const float t = ray_closest_axis_param(ray, origin, dirs[a], &dist);
        if (t >= 0.05f && t <= gizmo_len * 1.15f && dist < best_dist) {
            best_dist = dist;
            best_axis = a;
        }
    }
    return best_axis;
}

int pick_camera_in_viewport(const OrbitCamera& camera,
                            const ViewportRect& vp,
                            const ResolvedGroupScene& scene,
                            float mouse_x,
                            float mouse_y) {
    const Ray3D ray = camera.screen_to_ray(mouse_x, mouse_y, vp);
    int best_idx = -1;
    float best_ray_t = 1e9f;
    const float hit_radius = std::clamp(camera.distance * 0.05f, 0.35f, 1.2f);

    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
        const auto& cam = scene.cameras[i];
        const auto& pose_opt = cam.world_prior_pose.has_value() ? cam.world_prior_pose : cam.world_computed_pose;
        if (!pose_opt.has_value()) continue;

        float ray_t = 1e9f;
        const float dist = ray_distance_to_point(ray, glm::vec3(pose_opt->position), &ray_t);
        if (dist <= hit_radius && ray_t < best_ray_t) {
            best_ray_t = ray_t;
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}

void action_add_photos(AppState& state) {
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Crea un grupo antes de añadir fotos.");
        return;
    }
    const auto files = open_photos_dialog();
    import_photo_files_into_group(state, target_group, files);
}

void action_add_photo_folder(AppState& state) {
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Crea un grupo antes de importar una carpeta.");
        return;
    }
    auto folder = open_folder_dialog();
    if (!folder) return;

    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(*folder, ec)) {
        if (ec || !entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tga") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        state.log("No se encontraron imágenes (.jpg/.png) en " + folder->string());
        return;
    }
    target_group->folder_path = folder->string();
    import_photo_files_into_group(state, target_group, files);
}

void action_import_model(AppState& state) {
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Crea un grupo atómico antes de importar un modelo 3D.");
        return;
    }

    auto picked = open_model_dialog();
    if (!picked) return;

    std::string err;
    auto imported = import_3d_model_file(*picked, ModelLayer::StaticMain, &err);
    if (!imported) {
        state.log("No se pudo importar el modelo: " + err);
        return;
    }

    imported->model.id = "mdl-" + std::to_string(target_group->models.size() + 1) + "-" + picked->stem().string();
    target_group->models.push_back(imported->model);

    // Also add sampled geometry points to the group's environment if it's a point cloud or empty environment
    if (imported->triangle_count == 0 || target_group->environment.points.empty()) {
        for (const auto& ep : imported->extracted_points) {
            target_group->environment.points.push_back(ep);
        }
    }

    // Auto-frame orbit camera around imported model bounding box
    const glm::vec3 center = (imported->bbox_min + imported->bbox_max) * 0.5f;
    const float radius = std::max(1.0f, glm::length(imported->bbox_max - imported->bbox_min) * 0.5f);
    state.camera.target = center;
    state.camera.distance = std::clamp(radius * 2.4f, 2.5f, 120.0f);

    state.project.mark_dependents_dirty(target_group->id);
    state.log("Modelo importado en '" + target_group->name + "': " + imported->model.name +
              " (" + std::to_string(imported->model.preview.vertices.size()) + " verts, " +
              std::to_string(imported->triangle_count) + " tris)");
}

void action_run_validation_pipeline(AppState& state) {
    if (state.project.groups.empty()) return;
    PipelineRunner runner;
    runner.add_stage(std::make_unique<SemanticValidationStage>());

    PipelineContext ctx;
    ctx.project = &state.project;
    ctx.target_group_id = state.project.groups[state.active_group_idx].id;

    const StageResult res = runner.run(ctx);
    for (const auto& l : ctx.logs) {
        state.log("[Pipeline] " + l);
    }
    state.bottom_tab = 1; // Switch bottom tab to Console to show report
    if (!res.success) {
        state.log("[Pipeline ERROR] " + res.message);
    }
}

void move_selected_prior(AppState& state,
                         const ResolvedGroupScene& scene,
                         const glm::dvec3& delta_pos,
                         double delta_yaw_deg,
                         double delta_pitch_deg) {
    if (scene.cameras.empty()) return;
    const auto idx = std::min(state.selected_camera_idx, scene.cameras.size() - 1);
    const auto& selected = scene.cameras[idx];

    Photo* photo = state.project.find_photo(selected.photo_id);
    if (!photo) return;

    CameraPose pose = photo->prior_pose.value_or(
        photo->computed_pose.value_or(CameraPose::look_at({0.0, 1.7, 5.0}, {0.0, 1.5, 0.0})));

    pose.position += delta_pos;
    if (std::abs(delta_yaw_deg) > 1e-6) {
        const glm::dquat q_yaw = glm::angleAxis(glm::radians(delta_yaw_deg), glm::dvec3(0.0, 1.0, 0.0));
        pose.orientation = glm::normalize(q_yaw * pose.orientation);
    }
    if (std::abs(delta_pitch_deg) > 1e-6) {
        const glm::dquat q_pitch = glm::angleAxis(glm::radians(delta_pitch_deg), pose.right());
        pose.orientation = glm::normalize(q_pitch * pose.orientation);
    }
    pose.provenance = Provenance::Manual;
    pose.confidence = 1.0;

    photo->set_prior_pose_safe(pose);
    state.project.mark_dependents_dirty(selected.source_group_id);
}

void draw_vertical_splitter(const char* id, float x, float y, float h, float thickness, float& value, float min_v, float max_v, bool invert) {
    ImGui::SetNextWindowPos(ImVec2(x, y));
    ImGui::SetNextWindowSize(ImVec2(thickness, h));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(1.0f, 1.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.08f, 0.09f, 0.11f, 1.0f));

    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings;
    if (ImGui::Begin(id, nullptr, flags)) {
        ImGui::InvisibleButton("##vsplit", ImVec2(thickness, h));
        const bool hot = ImGui::IsItemHovered() || ImGui::IsItemActive();
        if (hot) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(x, y), ImVec2(x + thickness, y + h), IM_COL32(230, 152, 48, 220));
        }
        if (ImGui::IsItemActive()) {
            const float dx = ImGui::GetIO().MouseDelta.x;
            value = std::clamp(value + (invert ? -dx : dx), min_v, max_v);
        }
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
}

void draw_horizontal_splitter(const char* id, float x, float y, float w, float thickness, float& bottom_h, float min_v, float max_v) {
    ImGui::SetNextWindowPos(ImVec2(x, y));
    ImGui::SetNextWindowSize(ImVec2(w, thickness));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(1.0f, 1.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.08f, 0.09f, 0.11f, 1.0f));

    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings;
    if (ImGui::Begin(id, nullptr, flags)) {
        ImGui::InvisibleButton("##hsplit", ImVec2(w, thickness));
        const bool hot = ImGui::IsItemHovered() || ImGui::IsItemActive();
        if (hot) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(x, y), ImVec2(x + w, y + thickness), IM_COL32(230, 152, 48, 220));
        }
        if (ImGui::IsItemActive()) {
            bottom_h = std::clamp(bottom_h - ImGui::GetIO().MouseDelta.y, min_v, max_v);
        }
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
}

} // namespace

int main(int argc, char* argv[]) {
    std::filesystem::path log_path = "observe.log";
    if (argc > 0 && argv[0] != nullptr) {
        std::error_code ec;
        const auto exe_dir = std::filesystem::weakly_canonical(argv[0], ec).parent_path();
        if (!ec && !exe_dir.empty()) {
            log_path = exe_dir / "observe.log";
        }
    }
    init_logging(log_path);

    AppState state;
    bool smoke_test = false;
    bool ui_test = false;
    std::filesystem::path project_to_load;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke-test") {
            smoke_test = true;
        } else if (arg == "--test-ui") {
            ui_test = true;
        } else if (arg == "--project" && i + 1 < argc) {
            project_to_load = argv[++i];
        }
    }

    if (!project_to_load.empty()) {
        std::string err;
        if (auto loaded = load_project_file(project_to_load, &err)) {
            state.project = std::move(*loaded);
            state.current_project_path = project_to_load;
            state.project.root_directory = project_to_load.parent_path().string();
            state.active_group_idx = 0;
            state.log("Proyecto cargado desde CLI: " + project_to_load.string());
        } else {
            std::cerr << "Failed to load project: " << err << "\n";
            return 1;
        }
    } else {
        state.project = create_demo_project();
        state.active_group_idx = 0;
        state.log("Demo cargada: Plaza del Reloj (grupos Plaza Norte y Plaza Sur).");
    }

    if (smoke_test) {
        const int rc = run_headless_smoke_test(state.project);
        shutdown_logging();
        return rc;
    }

    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);

    int win_w = 1480;
    int win_h = 900;
    SDL_Window* window = SDL_CreateWindow(
        "Observe 0.1 — Fotogrametría Guiada por Semántica y Priors",
        SDL_WINDOWPOS_CENTERED,
        SDL_WINDOWPOS_CENTERED,
        win_w,
        win_h,
        SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);

    if (!window) {
        std::cerr << "SDL_CreateWindow failed: " << SDL_GetError() << "\n";
        SDL_Quit();
        return 1;
    }

    SDL_GLContext gl_ctx = SDL_GL_CreateContext(window);
    if (!gl_ctx) {
        std::cerr << "SDL_GL_CreateContext failed: " << SDL_GetError() << "\n";
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    SDL_GL_SetSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr; // Fixed Ableton-style layout managed programmatically
    apply_ableton_studio_theme();
    load_crisp_windows_fonts();

    ImGuiSdl2Bridge imgui_bridge;
    if (!imgui_bridge.init(window)) {
        std::cerr << "Failed to initialize Dear ImGui bridge\n";
        SDL_GL_DeleteContext(gl_ctx);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    OpenGLRenderBackend renderer;

    bool running = true;
    bool vp_orbit_dragging = false;
    bool vp_pan_dragging = false;
    ViewportRect center_3d_rect{0, 0, 1, 1};
    int frame_counter = 0;

    while (running) {
        ++frame_counter;
        if (ui_test) {
            if (frame_counter == 2) {
                state.log("[UI-Test] Switching to PhotoLayers2D on photo index 1");
                state.selected_camera_idx = 1;
                state.center_mode = CenterViewMode::PhotoLayers2D;
            } else if (frame_counter == 4) {
                state.log("[UI-Test] Switching to photo index 2 in PhotoLayers2D");
                state.selected_camera_idx = 2;
            } else if (frame_counter == 5) {
                state.log("[UI-Test] Simulating hot project reload (JSON roundtrip)");
                const std::string json = serialize_project_to_json(state.project);
                if (auto reloaded = deserialize_project_from_json(json)) {
                    state.project = std::move(*reloaded);
                    state.active_group_idx = 0;
                    state.selected_camera_idx = 0;
                    state.layer_editor.cached_photo_id.clear();
                    state.tex_cache.clear();
                }
            } else if (frame_counter == 6) {
                state.log("[UI-Test] Switching back to Model3D");
                state.center_mode = CenterViewMode::Model3D;
            } else if (frame_counter >= 8) {
                state.log("[UI-Test] Completed 8 frames cleanly.");
                running = false;
            }
        }
        std::string resolve_err;
        std::optional<ResolvedGroupScene> resolved_opt;
        Photo* selected_photo = nullptr;
        std::string selected_photo_group_id;

        auto refresh_resolved_scene = [&]() {
            resolved_opt.reset();
            selected_photo = nullptr;
            selected_photo_group_id.clear();
            if (!state.project.groups.empty()) {
                state.active_group_idx %= state.project.groups.size();
                resolved_opt = state.project.resolve_group_scene(state.project.groups[state.active_group_idx].id, &resolve_err);
                if (resolved_opt && !resolved_opt->cameras.empty()) {
                    state.selected_camera_idx %= resolved_opt->cameras.size();
                    const auto& cam = resolved_opt->cameras[state.selected_camera_idx];
                    selected_photo = state.project.find_photo(cam.photo_id);
                    selected_photo_group_id = cam.source_group_id;
                } else {
                    state.selected_camera_idx = 0;
                }
            } else {
                state.active_group_idx = 0;
                state.selected_camera_idx = 0;
            }
        };

        refresh_resolved_scene();

        // ==================== SDL Events ====================
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            imgui_bridge.process_event(ev);

            if (ev.type == SDL_QUIT) {
                running = false;
                continue;
            }
            if (ev.type == SDL_WINDOWEVENT && ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                win_w = ev.window.data1;
                win_h = ev.window.data2;
                continue;
            }

            const ImGuiIO& io = ImGui::GetIO();
            const bool in_3d_rect =
                state.center_mode == CenterViewMode::Model3D &&
                !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId) &&
                ev.type != SDL_KEYDOWN &&
                ((ev.type == SDL_MOUSEBUTTONDOWN || ev.type == SDL_MOUSEWHEEL || ev.type == SDL_MOUSEMOTION)
                    ? (io.MousePos.x >= static_cast<float>(center_3d_rect.x) &&
                       io.MousePos.x <= static_cast<float>(center_3d_rect.x + center_3d_rect.width) &&
                       io.MousePos.y >= static_cast<float>(center_3d_rect.y) &&
                       io.MousePos.y <= static_cast<float>(center_3d_rect.y + center_3d_rect.height))
                    : false);

            const float gizmo_len = std::clamp(state.camera.distance * 0.14f, 0.55f, 3.0f);
            Photo* cur_sel_photo = nullptr;
            std::string cur_sel_grp;
            if (resolved_opt && !resolved_opt->cameras.empty()) {
                const auto idx = std::min(state.selected_camera_idx, resolved_opt->cameras.size() - 1);
                cur_sel_photo = state.project.find_photo(resolved_opt->cameras[idx].photo_id);
                cur_sel_grp = resolved_opt->cameras[idx].source_group_id;
            }

            if (ev.type == SDL_MOUSEBUTTONDOWN && in_3d_rect) {
                const bool shift_held = (SDL_GetModState() & KMOD_SHIFT) != 0;
                const float mx = static_cast<float>(ev.button.x);
                const float my = static_cast<float>(ev.button.y);

                if (ev.button.button == SDL_BUTTON_LEFT && !shift_held && cur_sel_photo &&
                    cur_sel_photo->prior_pose.has_value() && state.show_priors) {
                    const glm::vec3 g_orig = glm::vec3(cur_sel_photo->prior_pose->position);
                    const int hit_axis = hit_test_translation_gizmo(state.camera, center_3d_rect, g_orig, gizmo_len, mx, my);
                    if (hit_axis >= 0) {
                        const glm::vec3 dirs[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                        const Ray3D ray = state.camera.screen_to_ray(mx, my, center_3d_rect);
                        state.gizmo_active_axis = hit_axis;
                        state.gizmo_hovered_axis = hit_axis;
                        state.gizmo_drag_start_pos = cur_sel_photo->prior_pose->position;
                        state.gizmo_drag_start_t = ray_closest_axis_param(ray, g_orig, dirs[hit_axis]);
                        continue;
                    }
                }

                if (ev.button.button == SDL_BUTTON_LEFT && !shift_held && resolved_opt) {
                    const int picked = pick_camera_in_viewport(state.camera, center_3d_rect, *resolved_opt, mx, my);
                    if (picked >= 0) {
                        state.selected_camera_idx = static_cast<std::size_t>(picked);
                        state.log("Cámara seleccionada en 3D: " + resolved_opt->cameras[picked].photo_name);
                        continue;
                    }
                }

                if (ev.button.button == SDL_BUTTON_MIDDLE || (ev.button.button == SDL_BUTTON_LEFT && shift_held)) {
                    vp_pan_dragging = true;
                } else if (ev.button.button == SDL_BUTTON_LEFT || ev.button.button == SDL_BUTTON_RIGHT) {
                    vp_orbit_dragging = true;
                }
            } else if (ev.type == SDL_MOUSEBUTTONUP) {
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    if (state.gizmo_active_axis >= 0 && cur_sel_photo) {
                        state.project.mark_chunks_dirty_for_photo(cur_sel_grp, cur_sel_photo->id);
                        state.project.mark_dependents_dirty(cur_sel_grp);
                    }
                    state.gizmo_active_axis = -1;
                }
                if (ev.button.button == SDL_BUTTON_LEFT || ev.button.button == SDL_BUTTON_RIGHT) vp_orbit_dragging = false;
                if (ev.button.button == SDL_BUTTON_MIDDLE || ev.button.button == SDL_BUTTON_LEFT) vp_pan_dragging = false;
            } else if (ev.type == SDL_MOUSEMOTION) {
                const float mx = static_cast<float>(ev.motion.x);
                const float my = static_cast<float>(ev.motion.y);

                if (state.gizmo_active_axis >= 0 && cur_sel_photo && cur_sel_photo->prior_pose.has_value()) {
                    const glm::vec3 dirs[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                    const Ray3D ray = state.camera.screen_to_ray(mx, my, center_3d_rect);
                    const float cur_t = ray_closest_axis_param(ray, glm::vec3(state.gizmo_drag_start_pos), dirs[state.gizmo_active_axis]);
                    const double delta = static_cast<double>(cur_t - state.gizmo_drag_start_t);
                    cur_sel_photo->prior_pose->position = state.gizmo_drag_start_pos + glm::dvec3(dirs[state.gizmo_active_axis]) * delta;
                    cur_sel_photo->prior_pose->provenance = Provenance::Manual;
                } else if (vp_pan_dragging) {
                    state.camera.pan(static_cast<float>(ev.motion.xrel), static_cast<float>(ev.motion.yrel));
                } else if (vp_orbit_dragging) {
                    state.camera.orbit(static_cast<float>(ev.motion.xrel), static_cast<float>(ev.motion.yrel));
                } else if (in_3d_rect && cur_sel_photo && cur_sel_photo->prior_pose.has_value() && state.show_priors) {
                    state.gizmo_hovered_axis = hit_test_translation_gizmo(
                        state.camera, center_3d_rect, glm::vec3(cur_sel_photo->prior_pose->position), gizmo_len, mx, my);
                } else {
                    state.gizmo_hovered_axis = -1;
                }
            } else if (ev.type == SDL_MOUSEWHEEL && in_3d_rect) {
                state.camera.zoom(static_cast<float>(ev.wheel.y));
            } else if (ev.type == SDL_KEYDOWN && !io.WantTextInput &&
                       !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
                const SDL_Keycode key = ev.key.keysym.sym;
                const bool ctrl = (SDL_GetModState() & KMOD_CTRL) != 0;
                const double step = 0.25;
                const double rot_step = 5.0;

                if (ctrl && key == SDLK_s) {
                    action_save_project(state, false);
                } else if (ctrl && key == SDLK_o) {
                    action_open_project(state);
                    refresh_resolved_scene();
                } else if (ctrl && key == SDLK_n) {
                    state.open_new_project_modal = true;
                } else if (key == SDLK_r && state.center_mode == CenterViewMode::Model3D) {
                    state.camera.reset();
                } else if (key == SDLK_m) {
                    state.model_only_filter = !state.model_only_filter;
                } else if (key == SDLK_LEFTBRACKET && resolved_opt && !resolved_opt->cameras.empty()) {
                    state.selected_camera_idx = (state.selected_camera_idx + resolved_opt->cameras.size() - 1) %
                                                resolved_opt->cameras.size();
                } else if (key == SDLK_RIGHTBRACKET && resolved_opt && !resolved_opt->cameras.empty()) {
                    state.selected_camera_idx = (state.selected_camera_idx + 1) % resolved_opt->cameras.size();
                } else if (state.center_mode == CenterViewMode::Model3D && resolved_opt) {
                    if (key == SDLK_w) move_selected_prior(state, *resolved_opt, {0.0, 0.0, -step}, 0.0, 0.0);
                    else if (key == SDLK_s) move_selected_prior(state, *resolved_opt, {0.0, 0.0, step}, 0.0, 0.0);
                    else if (key == SDLK_a) move_selected_prior(state, *resolved_opt, {-step, 0.0, 0.0}, 0.0, 0.0);
                    else if (key == SDLK_d) move_selected_prior(state, *resolved_opt, {step, 0.0, 0.0}, 0.0, 0.0);
                    else if (key == SDLK_q) move_selected_prior(state, *resolved_opt, {0.0, -step, 0.0}, 0.0, 0.0);
                    else if (key == SDLK_e) move_selected_prior(state, *resolved_opt, {0.0, step, 0.0}, 0.0, 0.0);
                    else if (key == SDLK_j) move_selected_prior(state, *resolved_opt, {0.0, 0.0, 0.0}, rot_step, 0.0);
                    else if (key == SDLK_l) move_selected_prior(state, *resolved_opt, {0.0, 0.0, 0.0}, -rot_step, 0.0);
                    else if (key == SDLK_i) move_selected_prior(state, *resolved_opt, {0.0, 0.0, 0.0}, 0.0, rot_step);
                    else if (key == SDLK_k) move_selected_prior(state, *resolved_opt, {0.0, 0.0, 0.0}, 0.0, -rot_step);
                }
            }
        }

        // Re-resolve active group after input updates
        refresh_resolved_scene();

        // ==================== Compute Fixed Ableton-Style Tiled Geometry ====================
        int draw_w = win_w;
        int draw_h = win_h;
        SDL_GL_GetDrawableSize(window, &draw_w, &draw_h);
        SDL_GetWindowSize(window, &win_w, &win_h);

        const float W = static_cast<float>(std::max(640, win_w));
        const float H = static_cast<float>(std::max(420, win_h));
        const float scale_x = static_cast<float>(draw_w) / W;
        const float scale_y = static_cast<float>(draw_h) / H;

        // ==================== Begin Dear ImGui Frame ====================
        state.tex_cache.begin_frame(32); // Upload ready background-decoded thumbnails (zero main-thread JPEG I/O)
        imgui_bridge.new_frame(window);

        float menu_h = 26.0f;
        if (ImGui::BeginMainMenuBar()) {
            menu_h = ImGui::GetWindowSize().y;

            if (ImGui::BeginMenu("Archivo")) {
                if (ImGui::MenuItem("Nuevo proyecto...", "Ctrl+N")) {
                    state.open_new_project_modal = true;
                }
                if (ImGui::MenuItem("Abrir proyecto (.observe.json)...", "Ctrl+O")) {
                    action_open_project(state);
                }
                if (ImGui::MenuItem("Guardar proyecto", "Ctrl+S")) {
                    action_save_project(state, false);
                }
                if (ImGui::MenuItem("Guardar proyecto como...")) {
                    action_save_project(state, true);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Añadir fotos al grupo activo...")) {
                    action_add_photos(state);
                }
                if (ImGui::MenuItem("Importar carpeta completa de fotos...")) {
                    action_add_photo_folder(state);
                }
                if (ImGui::MenuItem("Importar modelo 3D (.obj/.ply/.gltf/.fbx)...")) {
                    action_import_model(state);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Cargar proyecto Demo (Plaza del Reloj)")) {
                    state.project = create_demo_project();
                    state.current_project_path.clear();
                    state.active_group_idx = 0;
                    state.selected_camera_idx = 0;
                    state.gizmo_active_axis = -1;
                    state.gizmo_hovered_axis = -1;
                    state.layer_editor.cached_photo_id.clear();
                    state.layer_editor.draft_polygon_uv.clear();
                    state.tex_cache.clear();
                    state.camera.reset();
                    state.log("Proyecto Demo recargado.");
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Salir", "Alt+F4")) {
                    running = false;
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Grupos")) {
                if (ImGui::MenuItem("Nuevo grupo...")) {
                    state.open_new_group_modal = true;
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Vista")) {
                if (ImGui::MenuItem("Modelo 3D y Entorno", nullptr, state.center_mode == CenterViewMode::Model3D)) {
                    state.center_mode = CenterViewMode::Model3D;
                }
                if (ImGui::MenuItem("Capas de la Foto (2D)", nullptr, state.center_mode == CenterViewMode::PhotoLayers2D)) {
                    state.center_mode = CenterViewMode::PhotoLayers2D;
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Restablecer cámara 3D", "R")) {
                    state.camera.reset();
                }
                if (ImGui::MenuItem("Restablecer proporciones de paneles")) {
                    state.layout = LayoutMetrics{};
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Pipeline")) {
                if (ImGui::MenuItem("Validar semántica y priors del grupo")) {
                    action_run_validation_pipeline(state);
                }
                ImGui::EndMenu();
            }

            // Quick right-aligned action buttons in the menu bar
            ImGui::Separator();
            ImGui::TextDisabled("%s", state.project.name.c_str());

            const float quick_w = 420.0f;
            if (ImGui::GetContentRegionAvail().x > quick_w) {
                ImGui::SetCursorPosX(ImGui::GetWindowWidth() - quick_w);
                if (ImGui::SmallButton("+ Nuevo")) state.open_new_project_modal = true;
                ImGui::SameLine();
                if (ImGui::SmallButton("+ Carpeta")) action_add_photo_folder(state);
                ImGui::SameLine();
                if (ImGui::SmallButton("+ Fotos")) action_add_photos(state);
                ImGui::SameLine();
                if (ImGui::SmallButton("+ Modelo 3D")) action_import_model(state);
                ImGui::SameLine();
                if (ImGui::SmallButton("Guardar")) action_save_project(state, false);
            }

            ImGui::EndMainMenuBar();
        }

        // Critical: Menu actions (Open Project, Load Demo, Add Photos/Folder, Import Model)
        // may replace or reallocate state.project.photos/groups; refresh all pointers before drawing panes!
        refresh_resolved_scene();

        // Clamp splitter layout cleanly on window resize
        const float sp = state.layout.splitter_thickness;
        state.layout.left_width = std::clamp(state.layout.left_width, 200.0f, std::max(220.0f, W * 0.36f));
        state.layout.right_width = std::clamp(state.layout.right_width, 250.0f, std::max(270.0f, W * 0.40f));
        state.layout.bottom_height = std::clamp(state.layout.bottom_height, 110.0f, std::max(130.0f, (H - menu_h) * 0.45f));

        const float main_y = menu_h;
        const float main_h = std::max(180.0f, H - menu_h - state.layout.bottom_height - sp);
        const float center_x = state.layout.left_width + sp;
        const float center_w = std::max(220.0f, W - state.layout.left_width - state.layout.right_width - 2.0f * sp);
        const float right_x = center_x + center_w + sp;
        const float bottom_y = main_y + main_h + sp;

        const ImGuiWindowFlags fixed_pane_flags =
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

        // ==================== 1. LEFT FIXED PANE: GROUPS & PHOTOS ====================
        ImGui::SetNextWindowPos(ImVec2(0.0f, main_y));
        ImGui::SetNextWindowSize(ImVec2(state.layout.left_width, main_h));
        if (ImGui::Begin("##LeftPane", nullptr, fixed_pane_flags)) {
            ImGui::TextColored(ImVec4(0.95f, 0.68f, 0.24f, 1.0f), "PROYECTO Y GRUPOS");
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Grupo")) state.open_new_group_modal = true;
            ImGui::Separator();

            const float groups_h = std::max(120.0f, main_h * 0.40f);
            if (ImGui::BeginChild("##GroupsList", ImVec2(0.0f, groups_h), false)) {
                for (std::size_t i = 0; i < state.project.groups.size(); ++i) {
                    const auto& g = state.project.groups[i];
                    if (!g.visible) continue;
                    const bool selected = (i == state.active_group_idx);

                    ImGui::PushID(static_cast<int>(i));
                    const ImVec4 dot_col(g.accent_color.r, g.accent_color.g, g.accent_color.b, 1.0f);
                    ImGui::ColorButton("##gcol", dot_col, ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker, ImVec2(12.0f, 12.0f));
                    ImGui::SameLine();

                    if (ImGui::Selectable(g.name.c_str(), selected)) {
                        state.active_group_idx = i;
                        state.selected_camera_idx = 0;
                    }
                    ImGui::PopID();
                }
            }
            ImGui::EndChild();

            ImGui::Separator();
            ImGui::TextColored(ImVec4(0.38f, 0.80f, 0.98f, 1.0f), "FOTOS DEL GRUPO (%zu)",
                               resolved_opt ? resolved_opt->cameras.size() : 0);
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Añadir")) {
                action_add_photos(state);
            }
            ImGui::Separator();

            if (ImGui::BeginChild("##PhotosList", ImVec2(0.0f, 0.0f), false)) {
                if (resolved_opt) {
                    for (std::size_t i = 0; i < resolved_opt->cameras.size(); ++i) {
                        const auto& cam = resolved_opt->cameras[i];
                        const bool is_sel = (i == state.selected_camera_idx);
                        const Photo* lph = state.project.find_photo(cam.photo_id);
                        ImGui::PushID(static_cast<int>(i));
                        std::string row;
                        if (lph && lph->excluded_blurry) row += "[X] ";
                        else if (lph && lph->sharpness_score >= 0.0 && lph->sharpness_score < state.blur_threshold) row += "[!] ";
                        if (cam.world_prior_pose.has_value()) row += "[P] ";
                        row += cam.photo_name;
                        if (ImGui::Selectable(row.c_str(), is_sel, ImGuiSelectableFlags_AllowDoubleClick)) {
                            state.selected_camera_idx = i;
                            selected_photo = state.project.find_photo(cam.photo_id);
                            selected_photo_group_id = cam.source_group_id;
                            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                state.center_mode = CenterViewMode::PhotoLayers2D;
                                state.log("Abriendo Capas 2D de " + cam.photo_name);
                            }
                        }
                        ImGui::PopID();
                    }
                }
            }
            ImGui::EndChild();
        }
        ImGui::End();

        // Refresh after LeftPane (group switch, photo selection, or '+ Añadir' photo reallocation)
        refresh_resolved_scene();

        // ==================== 2. CENTER FIXED PANE: MODELO 3D <-> CAPAS DE FOTO 2D ====================
        const float center_header_h = 68.0f;
        ImGui::SetNextWindowPos(ImVec2(center_x, main_y));
        ImGui::SetNextWindowSize(ImVec2(center_w,
            state.center_mode == CenterViewMode::Model3D ? center_header_h : main_h));
        if (ImGui::Begin("##CenterPane", nullptr, fixed_pane_flags | ImGuiWindowFlags_NoScrollbar)) {
            // Mode Switcher Bar (Modelo 3D <-> Capas de la Foto 2D)
            const bool is_3d = (state.center_mode == CenterViewMode::Model3D);
            ImGui::PushStyleColor(ImGuiCol_Button, is_3d ? ImVec4(0.86f, 0.54f, 0.16f, 1.0f) : ImVec4(0.20f, 0.22f, 0.26f, 1.0f));
            if (ImGui::Button("  Modelo 3D y Entorno  ")) {
                state.center_mode = CenterViewMode::Model3D;
            }
            ImGui::PopStyleColor();

            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button, !is_3d ? ImVec4(0.22f, 0.62f, 0.86f, 1.0f) : ImVec4(0.20f, 0.22f, 0.26f, 1.0f));
            if (ImGui::Button("  Capas de la Foto (2D)  ")) {
                state.center_mode = CenterViewMode::PhotoLayers2D;
            }
            ImGui::PopStyleColor();

            ImGui::SameLine();
            ImGui::TextDisabled("|  Grupo: %s", state.project.groups.empty() ? "-" : state.project.groups[state.active_group_idx].name.c_str());

            if (is_3d) {
                // Quick 3D display toggles inside the header strip (never overlapping the 3D scene!)
                ImGui::Checkbox("Priors", &state.show_priors); ImGui::SameLine();
                ImGui::Checkbox("Calculadas", &state.show_computed); ImGui::SameLine();
                ImGui::Checkbox("Miniaturas 3D", &state.show_camera_thumbnails); ImGui::SameLine();
                ImGui::Checkbox("Puntos", &state.show_point_cloud); ImGui::SameLine();
                ImGui::Checkbox("Sólido", &state.show_models_solid); ImGui::SameLine();
                ImGui::Checkbox("Malla", &state.show_models_wireframe); ImGui::SameLine();
                ImGui::Checkbox("Rejilla", &state.show_grid); ImGui::SameLine();

                ImGui::PushStyleColor(ImGuiCol_Button, state.model_only_filter
                    ? ImVec4(0.86f, 0.45f, 0.14f, 1.0f) : ImVec4(0.20f, 0.22f, 0.26f, 1.0f));
                if (ImGui::SmallButton(state.model_only_filter ? "Solo Modelo: ON" : "Solo Modelo: OFF")) {
                    state.model_only_filter = !state.model_only_filter;
                }
                ImGui::PopStyleColor();
            } else {
                ImGui::Separator();
                if (draw_photo_layer_editor(state.project, selected_photo, state.tex_cache,
                                            state.project.root_directory, state.layer_editor, state.status_message)) {
                    if (!selected_photo_group_id.empty()) {
                        state.project.mark_dependents_dirty(selected_photo_group_id);
                    }
                    state.log(state.status_message);
                }
            }
        }
        ImGui::End();

        // Exact 3D viewport pixel rect strictly below the center header bar
        center_3d_rect.x = static_cast<int>(center_x);
        center_3d_rect.y = static_cast<int>(main_y + center_header_h);
        center_3d_rect.width = std::max(1, static_cast<int>(center_w));
        center_3d_rect.height = std::max(1, static_cast<int>(main_h - center_header_h));

        // ==================== 3. RIGHT FIXED PANE: INSPECTOR ====================
        ImGui::SetNextWindowPos(ImVec2(right_x, main_y));
        ImGui::SetNextWindowSize(ImVec2(state.layout.right_width, main_h));
        if (ImGui::Begin("##RightInspector", nullptr, fixed_pane_flags)) {
            ImGui::TextColored(ImVec4(0.95f, 0.68f, 0.24f, 1.0f), "INSPECTOR");
            ImGui::Separator();

            if (ImGui::BeginTabBar("##InspectorTabs")) {
                // ---- Tab 1: Pose & Group Merge Transform ----
                if (ImGui::BeginTabItem("Pose")) {
                    if (selected_photo) {
                        ImGui::Text("Foto: %s", selected_photo->name.c_str());
                        ImGui::TextDisabled("Sesión: %s  (%dx%d)", selected_photo->capture_session_id.c_str(),
                                            selected_photo->width, selected_photo->height);
                        if (!selected_photo->camera_profile_id.empty()) {
                            const auto* cp = state.project.find_camera_profile(selected_photo->camera_profile_id);
                            ImGui::TextDisabled("Cámara: %s", cp ? cp->make_model.c_str() : selected_photo->camera_profile_id.c_str());
                        }
                        ImGui::TextColored(
                            selected_photo->integrated_in_model ? ImVec4(0.35f, 0.90f, 0.50f, 1.0f) : ImVec4(0.95f, 0.68f, 0.24f, 1.0f),
                            selected_photo->integrated_in_model ? "Estado: Integrada en el modelo" : "Estado: Pendiente de actualización aditiva");

                        if (selected_photo->sharpness_score >= 0.0) {
                            const bool is_blurry = selected_photo->sharpness_score < state.blur_threshold;
                            ImGui::TextColored(
                                is_blurry ? ImVec4(0.96f, 0.42f, 0.28f, 1.0f) : ImVec4(0.35f, 0.90f, 0.50f, 1.0f),
                                is_blurry ? "Nitidez: BORROSA (%.0f)" : "Nitidez: Buena (%.0f)",
                                selected_photo->sharpness_score);
                        } else {
                            ImGui::TextDisabled("Nitidez: pendiente de carga");
                        }
                        ImGui::Checkbox("Excluir foto borrosa de SfM/textura", &selected_photo->excluded_blurry);

                        int am_idx = (selected_photo->additive_mode == AdditiveMode::FillAndRefine) ? 0 : 1;
                        const char* am_items[] = {"Rellenar y mejorar detalle", "Solo rellenar huecos"};
                        if (ImGui::Combo("Modo aditivo", &am_idx, am_items, 2)) {
                            selected_photo->additive_mode = (am_idx == 0) ? AdditiveMode::FillAndRefine : AdditiveMode::FillGapsOnly;
                        }
                        ImGui::Separator();

                        ImGui::TextColored(ImVec4(0.35f, 0.85f, 1.0f, 1.0f), "Pose Previa (Prior opcional)");
                        if (!selected_photo->prior_pose.has_value()) {
                            ImGui::TextDisabled("Sin pose previa (SfM la calculará automáticamente).");
                            if (ImGui::Button("+ Colocar Prior aquí (arrastrable en 3D)")) {
                                const glm::dvec3 target(state.camera.target);
                                const glm::dvec3 eye = target + glm::normalize(glm::dvec3(state.camera.position()) - target) * 3.0;
                                selected_photo->set_prior_pose_safe(
                                    CameraPose::look_at(eye, target, Provenance::Manual, 0.8));
                                state.project.mark_chunks_dirty_for_photo(selected_photo_group_id, selected_photo->id);
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                                state.log("Prior manual colocado para " + selected_photo->name + " (arrastra las flechas X/Y/Z en 3D).");
                            }
                        } else {
                            auto& p = *selected_photo->prior_pose;
                            ImGui::TextDisabled("Origen: %s  |  Arrastra las flechas RGB en 3D", std::string(to_string(p.provenance)).c_str());

                            float pos[3] = {static_cast<float>(p.position.x),
                                            static_cast<float>(p.position.y),
                                            static_cast<float>(p.position.z)};
                            if (ImGui::DragFloat3("Posición (m)", pos, 0.05f)) {
                                p.position = {pos[0], pos[1], pos[2]};
                                p.provenance = Provenance::Manual;
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }

                            if (ImGui::SmallButton("Yaw -10°")) {
                                p.orientation = glm::normalize(glm::angleAxis(glm::radians(10.0), glm::dvec3(0, 1, 0)) * p.orientation);
                                p.provenance = Provenance::Manual;
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Yaw +10°")) {
                                p.orientation = glm::normalize(glm::angleAxis(glm::radians(-10.0), glm::dvec3(0, 1, 0)) * p.orientation);
                                p.provenance = Provenance::Manual;
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Mirar centro")) {
                                p = CameraPose::look_at(p.position, glm::dvec3(state.camera.target), Provenance::Manual, p.confidence);
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }
                            if (ImGui::SmallButton("Quitar Prior")) {
                                selected_photo->prior_pose.reset();
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }

                            float sigma_pos = static_cast<float>(p.position_sigma_m);
                            if (ImGui::SliderFloat("Sigma pos (m)", &sigma_pos, 0.05f, 5.0f)) {
                                p.position_sigma_m = sigma_pos;
                            }
                            float conf = static_cast<float>(p.confidence);
                            if (ImGui::SliderFloat("Confianza", &conf, 0.0f, 1.0f)) {
                                p.confidence = conf;
                            }
                            ImGui::TextDisabled("Atajos 3D: W/A/S/D/Q/E mover, J/L/I/K rotar");
                        }

                        ImGui::Separator();
                        ImGui::TextColored(ImVec4(0.35f, 0.92f, 0.50f, 1.0f), "Pose Calculada (SfM)");
                        if (selected_photo->computed_pose.has_value()) {
                            const auto& cp = *selected_photo->computed_pose;
                            ImGui::Text("Pos: (%.2f, %.2f, %.2f)", cp.position.x, cp.position.y, cp.position.z);
                            ImGui::Text("Error reproyección: %.2f px", cp.reprojection_error_px);
                            if (ImGui::SmallButton("Copiar Calculada -> Prior")) {
                                CameraPose copied = cp;
                                copied.provenance = Provenance::Manual;
                                selected_photo->set_prior_pose_safe(copied);
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }
                        } else {
                            ImGui::TextDisabled("Pendiente de cálculo SfM");
                        }
                    } else {
                        ImGui::TextDisabled("Selecciona una foto para inspeccionar su pose.");
                    }
                    ImGui::EndTabItem();
                }

                // ---- Tab 2: Photo Semantic Regions & InstanceId Catalog ----
                if (ImGui::BeginTabItem("Capas")) {
                    if (ImGui::Button("Abrir Editor 2D de Capas")) {
                        state.center_mode = CenterViewMode::PhotoLayers2D;
                    }
                    ImGui::Separator();

                    if (selected_photo) {
                        if (!selected_photo->bitmap_mask.empty()) {
                            const auto counts = selected_photo->bitmap_mask.count_pixels_by_label();
                            const double total_px = static_cast<double>(selected_photo->bitmap_mask.width()) *
                                                    static_cast<double>(selected_photo->bitmap_mask.height());
                            ImGui::Text("Mapa de bits (%dx%d)",
                                        selected_photo->bitmap_mask.width(), selected_photo->bitmap_mask.height());
                            if (total_px > 0.0) {
                                ImGui::TextDisabled("  0: Sin asignar - %.1f%%", (static_cast<double>(counts[0]) * 100.0) / total_px);
                                for (std::size_t cidx = 0; cidx < kSemanticClassCount; ++cidx) {
                                    if (counts[cidx + 1] == 0) continue;
                                    const auto cls = static_cast<SemanticClass>(cidx);
                                    const glm::vec3 col = default_color_for(cls);
                                    ImGui::PushID(static_cast<int>(100 + cidx));
                                    ImGui::ColorButton("##bmcol", ImVec4(col.r, col.g, col.b, 1.0f),
                                                       ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker, ImVec2(11.0f, 11.0f));
                                    ImGui::SameLine();
                                    ImGui::Text("%zu: %s (%.1f%%)", cidx + 1, semantic_label_es(cls),
                                                (static_cast<double>(counts[cidx + 1]) * 100.0) / total_px);
                                    ImGui::PopID();
                                }
                            }
                            ImGui::Separator();
                        }

                        ImGui::Text("Regiones vectoriales (%zu)", selected_photo->regions.size());
                        int erase_idx = -1;
                        for (std::size_t r = 0; r < selected_photo->regions.size(); ++r) {
                            auto& reg = selected_photo->regions[r];
                            ImGui::PushID(static_cast<int>(r));
                            const glm::vec3 c = default_color_for(reg.semantic_class);
                            ImGui::ColorButton("##rcol", ImVec4(c.r, c.g, c.b, 1.0f),
                                               ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker, ImVec2(12.0f, 12.0f));
                            ImGui::SameLine();
                            std::string title = semantic_label_es(reg.semantic_class);
                            if (!reg.instance_id.empty()) title += " #" + reg.instance_id;
                            if (ImGui::Selectable(title.c_str(), state.layer_editor.selected_region_idx == static_cast<int>(r),
                                                  0, ImVec2(ImGui::GetContentRegionAvail().x - 32.0f, 0.0f))) {
                                state.layer_editor.selected_region_idx = static_cast<int>(r);
                                state.center_mode = CenterViewMode::PhotoLayers2D;
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("X")) {
                                erase_idx = static_cast<int>(r);
                            }
                            ImGui::PopID();
                        }
                        if (erase_idx >= 0) {
                            selected_photo->regions.erase(selected_photo->regions.begin() + erase_idx);
                            state.project.mark_dependents_dirty(selected_photo_group_id);
                        }

                        ImGui::Separator();
                        ImGui::TextColored(ImVec4(0.35f, 0.90f, 0.98f, 1.0f), "Guías geométricas y caras lisas (%zu)",
                                           selected_photo->structural_constraints.size());
                        int erase_sc = -1;
                        for (std::size_t si = 0; si < selected_photo->structural_constraints.size(); ++si) {
                            auto& sc = selected_photo->structural_constraints[si];
                            ImGui::PushID(static_cast<int>(500 + si));
                            const char* tag = (sc.kind == StructuralConstraintKind::VerticalLine) ? "[V]"
                                            : (sc.kind == StructuralConstraintKind::HorizontalLine) ? "[H]"
                                            : "[LISA]";
                            ImGui::Text("%s %s", tag, sc.label.c_str());
                            ImGui::SameLine();
                            if (ImGui::SmallButton("X")) erase_sc = static_cast<int>(si);

                            if (sc.kind == StructuralConstraintKind::VerticalLine ||
                                sc.kind == StructuralConstraintKind::HorizontalLine) {
                                float len_m = static_cast<float>(sc.known_length_m);
                                ImGui::SetNextItemWidth(110.0f);
                                if (ImGui::DragFloat("Longitud (m)", &len_m, 0.05f, 0.0f, 500.0f, "%.2f")) {
                                    sc.known_length_m = len_m;
                                }
                            } else {
                                ImGui::Checkbox("Sin rugosidad (plano)", &sc.enforce_zero_roughness);
                            }
                            ImGui::PopID();
                        }
                        if (erase_sc >= 0) {
                            selected_photo->structural_constraints.erase(selected_photo->structural_constraints.begin() + erase_sc);
                        }
                    }

                    ImGui::Separator();
                    ImGui::TextColored(ImVec4(0.98f, 0.82f, 0.22f, 1.0f), "Catálogo de Objetos con ID");
                    for (const auto& inst : state.project.instances) {
                        const auto photos_with = state.project.find_photos_with_instance(inst.id);
                        ImGui::BulletText("%s (%s) - %zu fotos", inst.id.c_str(), inst.label.c_str(), photos_with.size());
                    }
                    ImGui::InputTextWithHint("##newid", "ID (ej. estatua-02)", state.new_instance_id_buf, sizeof(state.new_instance_id_buf));
                    ImGui::InputTextWithHint("##newlbl", "Nombre visible", state.new_instance_label_buf, sizeof(state.new_instance_label_buf));
                    if (ImGui::SmallButton("+ Registrar ID") && std::strlen(state.new_instance_id_buf) > 0) {
                        if (!state.project.find_instance(state.new_instance_id_buf)) {
                            state.project.instances.push_back({
                                state.new_instance_id_buf,
                                std::strlen(state.new_instance_label_buf) > 0 ? state.new_instance_label_buf : state.new_instance_id_buf,
                                SemanticClass::Identified,
                                default_color_for(SemanticClass::Identified),
                                ""});
                            state.log(std::string("ID registrado: ") + state.new_instance_id_buf);
                            state.new_instance_id_buf[0] = '\0';
                            state.new_instance_label_buf[0] = '\0';
                        }
                    }
                    ImGui::EndTabItem();
                }

                // ---- Tab 3: Models & Textures ----
                if (ImGui::BeginTabItem("Modelos")) {
                    if (ImGui::Button("+ Importar Modelo 3D (.obj/.ply/.gltf/.fbx)")) {
                        action_import_model(state);
                    }
                    ImGui::Separator();
                    if (resolved_opt) {
                        ImGui::Text("Modelos visibles (%zu)", resolved_opt->models.size());
                        for (const auto& m : resolved_opt->models) {
                            ImGui::BulletText("%s", m.asset.name.c_str());
                            ImGui::TextDisabled("   Capa: %s | %zu verts, %zu tris",
                                                std::string(to_string(m.asset.layer)).c_str(),
                                                m.asset.preview.vertices.size(),
                                                m.asset.preview.indices.size() / 3);
                            if (!m.asset.instance_id.empty()) {
                                ImGui::TextColored(ImVec4(0.98f, 0.82f, 0.22f, 1.0f), "   InstanceId: %s",
                                                   m.asset.instance_id.c_str());
                            }
                        }
                    }
                    if (!state.project.groups.empty()) {
                        const auto& grp = state.project.groups[state.active_group_idx];
                        ImGui::Separator();
                        ImGui::Text("Texturas del grupo (%zu)", grp.textures.size());
                        for (const auto& tx : grp.textures) {
                            ImGui::BulletText("%s", tx.name.c_str());
                            ImGui::TextDisabled("   %s", tx.albedo_path.c_str());
                        }
                    }
                    ImGui::EndTabItem();
                }

                // ---- Tab 4: Semantic Policy Matrix ----
                if (ImGui::BeginTabItem("Políticas")) {
                    ImGui::TextDisabled("Reglas globales de cálculo y modelo:");
                    ImGui::Separator();
                    for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
                        const auto cls = static_cast<SemanticClass>(i);
                        auto& pol = state.project.policy_matrix.policy_for(cls);
                        const glm::vec3 c = default_color_for(cls);
                        ImGui::PushID(static_cast<int>(i));
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(c.r, c.g, c.b, 1.0f));
                        const bool open = ImGui::TreeNode(semantic_label_es(cls));
                        ImGui::PopStyleColor();
                        if (open) {
                            ImGui::Checkbox("Incluir en malla 3D", &pol.include_in_mesh);
                            ImGui::Checkbox("Incluir en texturas", &pol.include_in_texture);
                            ImGui::Checkbox("Capa separada (malla)", &pol.separate_mesh_layer);
                            ImGui::Checkbox("Restringir por prior", &pol.requires_prior_gating);
                            ImGui::Checkbox("Compensar reflejos", &pol.compensate_reflections);
                            float w = static_cast<float>(pol.sfm_weight);
                            if (ImGui::SliderFloat("Peso SfM", &w, 0.0f, 2.0f, "%.2f")) {
                                pol.sfm_weight = w;
                            }
                            ImGui::TextDisabled("Intra: %s | Inter: %s",
                                                std::string(to_string(pol.sfm_intra_group)).c_str(),
                                                std::string(to_string(pol.sfm_inter_group)).c_str());
                            ImGui::TreePop();
                        }
                        ImGui::PopID();
                    }
                    ImGui::EndTabItem();
                }

                ImGui::EndTabBar();
            }
        }
        ImGui::End();

        // ==================== 4. BOTTOM FIXED PANE: PHOTO STRIP & CONSOLE (ABLETON STYLE) ====================
        ImGui::SetNextWindowPos(ImVec2(0.0f, bottom_y));
        ImGui::SetNextWindowSize(ImVec2(W, state.layout.bottom_height));
        if (ImGui::Begin("##BottomPane", nullptr, fixed_pane_flags | ImGuiWindowFlags_NoScrollbar)) {
            // Header strip with tabs + status message
            ImGui::PushStyleColor(ImGuiCol_Button, state.bottom_tab == 0 ? ImVec4(0.86f, 0.54f, 0.16f, 1.0f) : ImVec4(0.20f, 0.22f, 0.26f, 1.0f));
            if (ImGui::SmallButton("Tira de Fotos")) state.bottom_tab = 0;
            ImGui::PopStyleColor();

            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button, state.bottom_tab == 1 ? ImVec4(0.86f, 0.54f, 0.16f, 1.0f) : ImVec4(0.20f, 0.22f, 0.26f, 1.0f));
            if (ImGui::SmallButton("Consola / Pipeline")) state.bottom_tab = 1;
            ImGui::PopStyleColor();

            ImGui::SameLine();
            const std::size_t pending_thumbs = state.tex_cache.pending_thumbnail_count();
            if (pending_thumbs > 0) {
                ImGui::TextColored(ImVec4(0.35f, 0.85f, 1.0f, 1.0f), "|  Miniaturas: %zu pendientes...", pending_thumbs);
                ImGui::SameLine();
            }
            ImGui::TextDisabled("|  %s", state.status_message.c_str());
            ImGui::Separator();

            if (state.bottom_tab == 0) {
                if (ImGui::BeginChild("##PhotoStrip", ImVec2(0.0f, 0.0f), false, ImGuiWindowFlags_HorizontalScrollbar)) {
                    if (resolved_opt && !resolved_opt->cameras.empty()) {
                        const float card_w = 132.0f;
                        const float card_h = std::max(72.0f, ImGui::GetContentRegionAvail().y - 6.0f);
                        const float thumb_h = std::max(44.0f, card_h - 34.0f);

                        for (std::size_t i = 0; i < resolved_opt->cameras.size(); ++i) {
                            if (i > 0) ImGui::SameLine();
                            const auto& cam = resolved_opt->cameras[i];
                            const bool is_sel = (i == state.selected_camera_idx);

                            ImGui::PushID(static_cast<int>(i));
                            ImGui::PushStyleColor(ImGuiCol_ChildBg, is_sel ? ImVec4(0.24f, 0.22f, 0.16f, 1.0f) : ImVec4(0.15f, 0.16f, 0.19f, 1.0f));
                            ImGui::PushStyleColor(ImGuiCol_Border, is_sel ? ImVec4(0.95f, 0.68f, 0.22f, 1.0f) : ImVec4(0.25f, 0.28f, 0.33f, 1.0f));

                            Photo* mut_ph = state.project.find_photo(cam.photo_id);
                            if (ImGui::BeginChild("##card", ImVec2(card_w, card_h), true, ImGuiWindowFlags_NoScrollbar)) {
                                // Only decode/upload thumbnail if this card is actually visible in the scroll strip!
                                const bool card_visible = ImGui::IsRectVisible(ImVec2(card_w, card_h));
                                const LoadedTexture* tex = (mut_ph && card_visible)
                                    ? state.tex_cache.get_thumbnail_lazy(*mut_ph, state.project.root_directory)
                                    : nullptr;
                                if (tex && mut_ph && mut_ph->sharpness_score < 0.0 && tex->sharpness_score >= 0.0) {
                                    mut_ph->sharpness_score = tex->sharpness_score;
                                }
                                if (tex && tex->gl_id != 0) {
                                    if (ImGui::ImageButton("##thumb",
                                                           static_cast<ImTextureID>(static_cast<uintptr_t>(tex->gl_id)),
                                                           ImVec2(card_w - 22.0f, thumb_h - 6.0f))) {
                                        state.selected_camera_idx = i;
                                    }
                                    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                        state.selected_camera_idx = i;
                                        state.center_mode = CenterViewMode::PhotoLayers2D;
                                        state.log("Abriendo Capas 2D desde tira: " + cam.photo_name);
                                    }
                                } else {
                                    if (ImGui::Button("Cargando...", ImVec2(card_w - 16.0f, thumb_h))) {
                                        state.selected_camera_idx = i;
                                    }
                                }
                                ImGui::TextUnformatted(cam.photo_name.c_str());
                            }
                            ImGui::EndChild();
                            ImGui::PopStyleColor(2);
                            ImGui::PopID();
                        }
                    } else {
                        ImGui::TextDisabled("Sin fotos en este grupo. Pulsa '+ Fotos' en el menú superior para importar.");
                    }
                }
                ImGui::EndChild();
            } else {
                if (ImGui::BeginChild("##ConsoleLogs", ImVec2(0.0f, 0.0f), false)) {
                    ImGui::TextDisabled("Archivo de log: %s", current_log_file_path().string().c_str());
                    ImGui::Separator();
                    for (const auto& line : state.console_logs) {
                        ImGui::TextUnformatted(line.c_str());
                    }
                    if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY()) {
                        ImGui::SetScrollHereY(1.0f);
                    }
                }
                ImGui::EndChild();
            }
        }
        ImGui::End();

        // ==================== 5. FIXED DRAGGABLE SPLITTERS ====================
        draw_vertical_splitter("##SplitLeft", state.layout.left_width, main_y, main_h, sp,
                               state.layout.left_width, 200.0f, W * 0.36f, false);
        draw_vertical_splitter("##SplitRight", center_x + center_w, main_y, main_h, sp,
                               state.layout.right_width, 250.0f, W * 0.40f, true);
        draw_horizontal_splitter("##SplitBottom", 0.0f, main_y + main_h, W, sp,
                                 state.layout.bottom_height, 110.0f, (H - menu_h) * 0.45f);

        // ==================== 6. MODAL POPUPS ====================
        if (state.open_new_project_modal) {
            ImGui::OpenPopup("Crear Nuevo Proyecto");
            state.open_new_project_modal = false;
        }
        if (ImGui::BeginPopupModal("Crear Nuevo Proyecto", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::InputText("Nombre del proyecto", state.new_project_name, sizeof(state.new_project_name));
            ImGui::Checkbox("Iniciar con escena demo (Plaza del Reloj)", &state.new_project_use_demo);
            ImGui::Separator();
            if (ImGui::Button("Crear", ImVec2(110.0f, 0.0f))) {
                if (state.new_project_use_demo) {
                    state.project = create_demo_project();
                    state.project.name = state.new_project_name;
                    state.active_group_idx = 0;
                } else {
                    state.project = Project{};
                    state.project.id = "proj-custom";
                    state.project.name = state.new_project_name;
                    Group g;
                    g.id = "grp-01";
                    g.name = "Grupo 1";
                    g.kind = GroupKind::Atomic;
                    state.project.groups.push_back(std::move(g));
                    state.active_group_idx = 0;
                }
                state.current_project_path.clear();
                state.selected_camera_idx = 0;
                state.gizmo_active_axis = -1;
                state.gizmo_hovered_axis = -1;
                state.layer_editor.cached_photo_id.clear();
                state.layer_editor.draft_polygon_uv.clear();
                state.tex_cache.clear();
                state.camera.reset();
                state.log(std::string("Nuevo proyecto creado: ") + state.project.name);
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancelar", ImVec2(110.0f, 0.0f))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        if (state.open_new_group_modal) {
            ImGui::OpenPopup("Nuevo Grupo");
            state.open_new_group_modal = false;
        }
        if (ImGui::BeginPopupModal("Nuevo Grupo", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::InputText("Nombre del grupo", state.new_group_name, sizeof(state.new_group_name));
            ImGui::Separator();
            if (ImGui::Button("Crear Grupo", ImVec2(120.0f, 0.0f))) {
                Group g;
                g.id = "grp-" + std::to_string(state.project.groups.size() + 1);
                g.name = state.new_group_name;
                g.kind = GroupKind::Atomic;
                g.accent_color = {0.35f, 0.78f, 0.96f};
                state.project.groups.push_back(std::move(g));
                state.active_group_idx = state.project.groups.size() - 1;
                state.selected_camera_idx = 0;
                state.log("Grupo creado: " + state.project.groups.back().name);
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancelar", ImVec2(110.0f, 0.0f))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        // Refresh after modals (New Project / New Group) before 3D viewport render pass
        refresh_resolved_scene();

        // ==================== RENDER FRAME ====================
        ImGui::Render();

        renderer.begin_frame(draw_w, draw_h, {0.10f, 0.11f, 0.13f, 1.0f});

        // Render 3D Scene strictly inside the fixed Center Viewport Rect when in Model3D mode
        if (state.center_mode == CenterViewMode::Model3D && center_3d_rect.width > 8 && center_3d_rect.height > 8) {
            const ViewportRect fb_rect{
                static_cast<int>(std::round(static_cast<float>(center_3d_rect.x) * scale_x)),
                static_cast<int>(std::round(static_cast<float>(center_3d_rect.y) * scale_y)),
                std::max(1, static_cast<int>(std::round(static_cast<float>(center_3d_rect.width) * scale_x))),
                std::max(1, static_cast<int>(std::round(static_cast<float>(center_3d_rect.height) * scale_y)))
            };

            renderer.begin_viewport(fb_rect, draw_h, {0.07f, 0.09f, 0.12f, 1.0f});
            const float aspect = static_cast<float>(fb_rect.width) / static_cast<float>(fb_rect.height);
            renderer.set_camera(state.camera.view_matrix(), state.camera.projection_matrix(aspect));

            if (state.show_grid) {
                renderer.draw_grid(12.0f, 1.0f, {0.19f, 0.22f, 0.28f});
                renderer.draw_axes(glm::mat4(1.0f), 1.4f);
            }

            if (resolved_opt) {
                const auto& scene = *resolved_opt;

                if (state.show_point_cloud) {
                    std::vector<RenderPoint> gpu_points;
                    gpu_points.reserve(scene.environment_points.size());
                    for (const auto& pt : scene.environment_points) {
                        if (state.model_only_filter) {
                            const auto pol = state.project.effective_policy(pt.source_group_id, pt.semantic_class);
                            if (!pol.include_in_mesh) continue;
                        }
                        gpu_points.push_back({glm::vec3(pt.position), pt.color});
                    }
                    renderer.draw_point_cloud(gpu_points, 4.5f);
                }

                for (const auto& m : scene.models) {
                    const glm::mat4 world_m = glm::mat4(m.world_transform.to_matrix());
                    const glm::vec3 base_col = (m.asset.layer == ModelLayer::InstanceSubmesh)
                        ? glm::vec3(0.95f, 0.78f, 0.20f)
                        : glm::mix(m.source_group_color, glm::vec3(0.75f), 0.45f);
                    if (state.show_models_solid) {
                        renderer.draw_mesh_shaded(m.asset.preview.vertices, m.asset.preview.indices, world_m, base_col, 0.32f);
                    }
                    if (state.show_models_wireframe) {
                        renderer.draw_mesh_wireframe(m.asset.preview.vertices, m.asset.preview.indices, world_m, base_col);
                    }
                }

                std::vector<RenderLineVertex> links;
                for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
                    const auto& cam = scene.cameras[i];
                    const bool is_sel = (i == state.selected_camera_idx);

                    std::uint32_t thumb_tex_id = 0;
                    if (state.show_camera_thumbnails &&
                        ((state.show_priors && cam.world_prior_pose.has_value()) ||
                         (state.show_computed && cam.world_computed_pose.has_value()))) {
                        if (Photo* cph = state.project.find_photo(cam.photo_id)) {
                            if (const LoadedTexture* t = state.tex_cache.get_thumbnail_lazy(*cph, state.project.root_directory)) {
                                thumb_tex_id = t->gl_id;
                                if (cph->sharpness_score < 0.0 && t->sharpness_score >= 0.0) {
                                    cph->sharpness_score = t->sharpness_score;
                                }
                            }
                        }
                    }

                    if (state.show_priors && cam.world_prior_pose.has_value()) {
                        const glm::vec3 col = is_sel ? glm::vec3(1.0f, 0.88f, 0.22f) : glm::vec3(0.28f, 0.82f, 0.98f);
                        renderer.draw_camera_frustum(glm::mat4(cam.world_prior_pose->to_world_matrix()),
                                                     static_cast<float>(cam.fov_y_deg),
                                                     static_cast<float>(cam.aspect_ratio),
                                                     is_sel ? 0.65f : 0.48f,
                                                     col,
                                                     is_sel,
                                                     thumb_tex_id);
                        if (is_sel) {
                            const float gizmo_len = std::clamp(state.camera.distance * 0.14f, 0.55f, 3.0f);
                            renderer.draw_translation_gizmo(glm::vec3(cam.world_prior_pose->position),
                                                            gizmo_len,
                                                            state.gizmo_hovered_axis,
                                                            state.gizmo_active_axis);
                        }
                    }
                    if (state.show_computed && cam.world_computed_pose.has_value()) {
                        const glm::vec3 col = is_sel ? glm::vec3(0.35f, 1.0f, 0.45f) : glm::vec3(0.24f, 0.80f, 0.42f);
                        const std::uint32_t comp_tex = (!state.show_priors || !cam.world_prior_pose.has_value()) ? thumb_tex_id : 0;
                        renderer.draw_camera_frustum(glm::mat4(cam.world_computed_pose->to_world_matrix()),
                                                     static_cast<float>(cam.fov_y_deg),
                                                     static_cast<float>(cam.aspect_ratio),
                                                     0.44f,
                                                     col,
                                                     false,
                                                     comp_tex);
                    }
                    if (state.show_priors && state.show_computed &&
                        cam.world_prior_pose.has_value() && cam.world_computed_pose.has_value()) {
                        const glm::vec3 lc = is_sel ? glm::vec3(1.0f, 0.84f, 0.25f) : glm::vec3(0.60f, 0.63f, 0.70f);
                        links.push_back({glm::vec3(cam.world_prior_pose->position), lc});
                        links.push_back({glm::vec3(cam.world_computed_pose->position), lc});
                    }
                }
                renderer.draw_lines(links, 1.3f);
            }

            renderer.end_viewport();
        }

        // Render crisp Dear ImGui tiled panels over the full window
        ImGui_ImplOpenGL2_RenderDrawData(ImGui::GetDrawData());
        renderer.end_frame();
        SDL_GL_SwapWindow(window);
    }

    state.layer_editor.release_gpu_resources();
    state.tex_cache.shutdown();
    imgui_bridge.shutdown();
    ImGui::DestroyContext();

    SDL_GL_DeleteContext(gl_ctx);
    SDL_DestroyWindow(window);
    SDL_Quit();
    shutdown_logging();
    return 0;
}
