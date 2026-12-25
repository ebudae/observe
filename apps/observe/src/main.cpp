#include "ai_vision_engine.hpp"
#include "asset_importers.hpp"
#include "file_dialogs.hpp"
#include "imgui_sdl2_bridge.hpp"
#include "logger.hpp"
#include "patask_bridge_controller.hpp"
#include "photo_layer_editor.hpp"
#include "sfm_job_runner.hpp"
#include "studio_theme.hpp"
#include "video_importer.hpp"

#include "observe/core/demo_project.hpp"
#include "observe/core/path_utf8.hpp"
#include "observe/core/pipeline.hpp"
#include "observe/core/project.hpp"
#include "observe/core/serialization.hpp"
#include "observe/render/camera.hpp"
#include "observe/render/opengl_backend.hpp"
#include "observe/sfm/mesh_reconstructor.hpp"
#include "observe/sfm/mvs_dense.hpp"
#include "observe/sfm/sfm_engine.hpp"
#include "observe/sfm/texture_baker.hpp"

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
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace observe::core;
using namespace observe::render;
using namespace observe::app;

enum class CenterViewMode {
    Model3D,
    PhotoLayers2D
};

enum class GizmoMode {
    Translate,
    Rotate,
    Scale
};

enum class SelectionKind {
    PhotoCamera,
    GuideObject,
    Island
};

enum class PhotoFilter {
    All = 0,
    Active = 1,
    Blurry = 2,
    Excluded = 3,
    WithPrior = 4,
    Unreviewed = 5
};

struct LayoutMetrics {
    float left_width = 250.0f;
    float right_width = 335.0f;
    float bottom_height = 192.0f;
    float splitter_thickness = 4.0f;
    bool show_left = true;
    bool show_right = true;
    bool show_bottom = true;
    bool auto_portrait_checked = false;
    bool focus_mode = false;
    bool pre_focus_left = true;
    bool pre_focus_right = true;
    bool pre_focus_bottom = true;
};

void toggle_focus_mode(LayoutMetrics& l) noexcept {
    if (!l.focus_mode) {
        l.pre_focus_left = l.show_left;
        l.pre_focus_right = l.show_right;
        l.pre_focus_bottom = l.show_bottom;
        l.show_left = false;
        l.show_right = false;
        l.show_bottom = false;
        l.focus_mode = true;
    } else {
        l.show_left = l.pre_focus_left;
        l.show_right = l.pre_focus_right;
        l.show_bottom = l.pre_focus_bottom;
        if (!l.show_left && !l.show_right && !l.show_bottom) {
            l.show_right = true;
            l.show_bottom = true;
        }
        l.focus_mode = false;
    }
}

void toggle_left_pane(LayoutMetrics& l, float win_w) noexcept {
    l.focus_mode = false;
    l.show_left = !l.show_left;
    // On vertical/narrow screens (<1180px), auto-fold opposite column so the viewport stays wide!
    if (l.show_left && win_w < 1180.0f) {
        l.show_right = false;
    }
}

void toggle_right_pane(LayoutMetrics& l, float win_w) noexcept {
    l.focus_mode = false;
    l.show_right = !l.show_right;
    if (l.show_right && win_w < 1180.0f) {
        l.show_left = false;
    }
}

void toggle_bottom_pane(LayoutMetrics& l) noexcept {
    l.focus_mode = false;
    l.show_bottom = !l.show_bottom;
}

struct ProjectUndoSnapshot {
    Project project;
    std::size_t active_group_idx = 0;
    std::string label;
};

struct AppState {
    Project project;
    std::filesystem::path current_project_path;
    std::size_t active_group_idx = 0;
    std::size_t selected_camera_idx = 0;
    SelectionKind selection_kind = SelectionKind::PhotoCamera;
    std::string selected_guide_id;
    std::string selected_island_id;
    std::string stitch_island_a_id;
    std::string stitch_island_b_id;
    bool focus_islands_tab = false;

    CenterViewMode center_mode = CenterViewMode::Model3D;
    LayoutMetrics layout;
    StudioThemeState theme;
    OrbitCamera camera;
    PhotoTextureCache tex_cache;
    PhotoLayerEditorState layer_editor;
    ObservePataskBridge patask_bridge;
    SfmJobRunner sfm_runner;
    std::string sfm_job_project_id;

    // 3D viewport layer toggles
    bool show_priors = true;
    bool show_computed = true;
    bool show_camera_trajectory = true;
    bool show_camera_thumbnails = true;
    bool show_guides = true;
    bool show_island_boxes = true;
    bool show_tie_points_3d = true;
    float camera_frustum_scale = 0.28f;
    bool show_point_cloud = true;
    bool show_models_solid = true;
    bool show_mesh_texture = true;
    bool show_models_wireframe = true;
    bool show_grid = true;
    bool model_only_filter = false;
    bool hide_excluded_in_3d = true;
    float viewport_exposure = 1.0f; // Real-time 3D preview exposure boost (0.5x..3.2x for low-light scans)

    // Mesh, MVS & UV Texture quality controls (Inspector -> Modelos)
    int mvs_quality_preset = 1; // 0 = Rápido (480px/200k), 1 = Alto (640px/500k), 2 = Ultra (960px/1M), 3 = Estudio (1440px/2M)
    int mvs_max_reference_views = 72; // Smart keyframe budget (0 = all views; Observe 1.5 — 3-4x faster MVS!)
    bool mvs_coarse_to_fine = true;
    bool mvs_enable_planar_prior = true;  // ACMP 8-direction planar prior fills & flattens blank walls/paper/panels (Observe 1.6)
    bool mvs_enable_ai_depth_fill = true; // Depth Anything V2 Small (Apache-2.0) metric-calibrated hole-filling (Observe 1.3)
    bool mvs_use_crop_box_roi = false;    // 3D Reconstruction Region / Focus Box at native resolution (Observe 1.4)
    bool auto_pipeline_run_ai = true;     // Include AI ADE20K pre-segmentation in 1-Click Full Auto Pipeline (Observe 1.5)
    bool auto_pipeline_reuse_sfm = true;  // Reuse existing calibrated SfM poses if >= 2 cameras already solved
    int mesh_grid_resolution = 224;
    int mesh_taubin_iterations = 8;
    int mesh_max_hole_edges = 48;
    int mesh_qem_target_tris = 40000;
    bool mesh_clean_normals_and_shards = true;
    int texture_atlas_preset = 1; // 0 = 1024px, 1 = 2048px, 2 = 4096px
    bool texture_equalize_exposure = true;
    bool texture_bake_normal_map = true;

    // Architectural orthographic views & calibrated Camera-View photo/3D toggle (Observe 1.5)
    std::string active_view_label = "Perspectiva";
    bool camera_view_active = false;
    float camera_view_photo_alpha = 0.45f; // 0.0 = 3D model, 0.5 = 50/50 blend, 1.0 = real photo (Spacebar toggles 0 <-> 1)
    bool camera_view_hide_clutter = true;  // Hide frustums/grid/trajectory during Camera View for clean Photo <-> 3D inspection
    OrbitCamera saved_orbit_camera;
    bool camera_view_has_saved_orbit = false;

    // Tie Points, AI Vision & Video Import UI state (Observe 1.1/1.2)
    bool ai_skip_reviewed = true;
    bool focus_tie_points_tab = false;
    int dist_cp_a = 0;
    int dist_cp_b = 1;
    float dist_meters = 1.0f;
    bool open_video_import_modal = false;
    std::filesystem::path pending_video_path;
    VideoMetadata pending_video_meta;
    int video_target_frames = 150;
    float video_min_sharpness = 15.0f;
    bool video_fast_seek = true;
    int video_burst_frames = 8;
    bool video_replace_group = false;

    // Interactive 3D Crop Box & #InstanceId Sub-Mesh extraction (v1.0)
    bool crop_box_enabled = false;
    float crop_min[3] = {-3.0f, -1.0f, -3.0f};
    float crop_max[3] = {3.0f, 4.0f, 3.0f};
    int selected_extract_instance_idx = 0;

    // Project-level Undo / Redo stack (v1.0)
    std::vector<ProjectUndoSnapshot> undo_stack;
    std::vector<ProjectUndoSnapshot> redo_stack;

    // Island ICP controls (Inspector -> Islas)
    bool icp_use_current_pos = false;
    bool icp_allow_scale = true;

    // Photo triage filter & workflow options
    PhotoFilter photo_filter = PhotoFilter::All;
    bool auto_advance_on_exclude = true;
    bool scroll_to_selected_photo = false;
    std::uint64_t telemetry_tick = 0;

    // 3D interactive gizmo state (0=X, 1=Y, 2=Z, -1=none)
    GizmoMode gizmo_mode = GizmoMode::Translate;
    int gizmo_hovered_axis = -1;
    int gizmo_active_axis = -1;
    glm::dvec3 gizmo_drag_start_pos{0.0};
    glm::dquat gizmo_drag_start_rot{1.0, 0.0, 0.0, 0.0};
    glm::dvec3 gizmo_drag_start_scale{1.0, 1.0, 1.0};
    float gizmo_drag_start_t = 0.0f;
    float gizmo_drag_start_angle = 0.0f;
    float gizmo_island_prev_t = 0.0f;
    float gizmo_island_prev_angle = 0.0f;
    bool alt_rotate_dragging = false;
    double blur_threshold = kDefaultBlurThreshold;

    // Modals
    bool open_new_project_modal = false;
    char new_project_name[128] = "Nuevo Proyecto Fotogrametria";
    bool new_project_use_demo = false;

    bool open_new_group_modal = false;
    char new_group_name[128] = "Grupo Nuevo";

    bool open_merge_groups_modal = false;
    char merge_group_name[128] = "Escena Fusionada";
    std::vector<bool> merge_group_picks;

    bool open_new_guide_modal = false;
    bool open_confirm_exit_modal = false;
    std::uint64_t saved_state_hash = 0;
    bool focus_guide_inspector_tab = false;
    char new_guide_name[64] = "Mesa PC";
    char new_guide_instance_id[64] = "mesa-pc";
    int new_guide_shape = 0; // 0=Box, 1=Plane, 2=Cylinder
    float new_guide_size[3] = {1.50f, 0.75f, 0.80f};
    bool new_guide_exact_scale = false;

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

std::size_t first_visible_group_index(const Project& proj) noexcept {
    for (std::size_t i = 0; i < proj.groups.size(); ++i) {
        if (proj.groups[i].visible) return i;
    }
    return 0;
}

bool photo_matches_filter(const Photo* ph,
                          const ResolvedCamera& cam,
                          PhotoFilter filter,
                          double blur_threshold) noexcept {
    if (!ph) return filter == PhotoFilter::All;
    switch (filter) {
        case PhotoFilter::All: return true;
        case PhotoFilter::Active: return !ph->excluded_blurry;
        case PhotoFilter::Blurry: return ph->sharpness_score >= 0.0 && ph->sharpness_score < blur_threshold;
        case PhotoFilter::Excluded: return ph->excluded_blurry;
        case PhotoFilter::WithPrior: return cam.world_prior_pose.has_value();
        case PhotoFilter::Unreviewed: return !ph->excluded_blurry && ph->mask_review_state != MaskReviewState::Reviewed;
    }
    return true;
}

bool step_filtered_photo(AppState& state, const ResolvedGroupScene& scene, int dir) {
    if (scene.cameras.empty()) return false;
    const std::size_t n = scene.cameras.size();
    const std::size_t cur = std::min(state.selected_camera_idx, n - 1);
    for (std::size_t step = 1; step <= n; ++step) {
        const std::size_t cand = (dir >= 0) ? ((cur + step) % n) : ((cur + n - step) % n);
        const auto& cam = scene.cameras[cand];
        const Photo* ph = state.project.find_photo(cam.photo_id);
        if (photo_matches_filter(ph, cam, state.photo_filter, state.blur_threshold)) {
            state.selected_camera_idx = cand;
            state.selection_kind = SelectionKind::PhotoCamera;
            state.scroll_to_selected_photo = true;
            return true;
        }
    }
    return false;
}

std::optional<CameraPose> resolved_camera_view_pose(const ResolvedCamera& cam) noexcept {
    if (cam.world_computed_pose.has_value()) return cam.world_computed_pose;
    if (cam.world_prior_pose.has_value()) return cam.world_prior_pose;
    return std::nullopt;
}

float resolve_camera_view_fov_y_deg(const Project& project,
                                    const ResolvedCamera& cam,
                                    const Photo* photo) noexcept {
    if (photo && photo->width > 0 && photo->height > 0) {
        const observe::sfm::IntrinsicsMatrix K = observe::sfm::resolve_photo_intrinsics(
            project, *photo, photo->width, photo->height);
        if (K.fy > 1.0) {
            const double fov = glm::degrees(2.0 * std::atan(0.5 * static_cast<double>(photo->height) / K.fy));
            return std::clamp(static_cast<float>(fov), 10.0f, 150.0f);
        }
    }
    return std::clamp(static_cast<float>(cam.fov_y_deg), 10.0f, 150.0f);
}

struct CameraViewFit {
    float photo_x0 = 0.0f;
    float photo_y0 = 0.0f;
    float photo_x1 = 1.0f;
    float photo_y1 = 1.0f;
    float gl_proj_fov_y_deg = 50.0f;
};

// Computes exact pillarbox/letterbox rectangle and matching OpenGL vertical FOV so the 3D scene
// aligns pixel-for-pixel with the calibrated photograph inside any viewport aspect ratio (Observe 1.5).
CameraViewFit compute_camera_view_fit(const ViewportRect& vp,
                                      float photo_aspect,
                                      float cam_fov_y_deg) noexcept {
    CameraViewFit fit;
    const float vp_w = static_cast<float>(std::max(1, vp.width));
    const float vp_h = static_cast<float>(std::max(1, vp.height));
    const float va = vp_w / vp_h;
    const float pa = (photo_aspect > 0.05f && std::isfinite(photo_aspect)) ? photo_aspect : (16.0f / 9.0f);
    const float fov = std::clamp(cam_fov_y_deg, 10.0f, 150.0f);
    const float tan_half_y = std::tan(glm::radians(fov) * 0.5f);

    if (va >= pa) {
        const float draw_h = vp_h;
        const float draw_w = draw_h * pa;
        fit.photo_x0 = static_cast<float>(vp.x) + 0.5f * (vp_w - draw_w);
        fit.photo_y0 = static_cast<float>(vp.y);
        fit.photo_x1 = fit.photo_x0 + draw_w;
        fit.photo_y1 = fit.photo_y0 + draw_h;
        fit.gl_proj_fov_y_deg = fov;
    } else {
        const float draw_w = vp_w;
        const float draw_h = draw_w / pa;
        fit.photo_x0 = static_cast<float>(vp.x);
        fit.photo_y0 = static_cast<float>(vp.y) + 0.5f * (vp_h - draw_h);
        fit.photo_x1 = fit.photo_x0 + draw_w;
        fit.photo_y1 = fit.photo_y0 + draw_h;
        fit.gl_proj_fov_y_deg = std::clamp(
            glm::degrees(2.0f * std::atan(tan_half_y * (pa / va))), 10.0f, 165.0f);
    }
    return fit;
}

void frame_camera_to_active_group(AppState& state, const ResolvedGroupScene* scene) {
    if (!scene) return;
    glm::vec3 bmin(1e30f), bmax(-1e30f);
    std::size_t cnt = 0;
    for (const auto& m : scene->models) {
        const glm::mat4 wm = glm::mat4(m.world_transform.to_matrix());
        const std::size_t stride = std::max<std::size_t>(1, m.asset.preview.vertices.size() / 4000);
        for (std::size_t i = 0; i < m.asset.preview.vertices.size(); i += stride) {
            const glm::vec3 p = glm::vec3(wm * glm::vec4(m.asset.preview.vertices[i], 1.0f));
            bmin = glm::min(bmin, p);
            bmax = glm::max(bmax, p);
            ++cnt;
        }
    }
    if (cnt == 0) {
        const std::size_t stride = std::max<std::size_t>(1, scene->environment_points.size() / 4000);
        for (std::size_t i = 0; i < scene->environment_points.size(); i += stride) {
            const glm::vec3 p(scene->environment_points[i].position);
            bmin = glm::min(bmin, p);
            bmax = glm::max(bmax, p);
            ++cnt;
        }
    }
    if (cnt == 0) {
        for (const auto& cam : scene->cameras) {
            if (auto p = resolved_camera_view_pose(cam)) {
                const glm::vec3 c(p->position);
                bmin = glm::min(bmin, c);
                bmax = glm::max(bmax, c);
                ++cnt;
            }
        }
    }
    if (cnt > 0) {
        const glm::vec3 center = 0.5f * (bmin + bmax);
        const float radius = std::max(0.45f, 0.5f * glm::length(bmax - bmin));
        state.camera.target = center;
        state.camera.distance = std::clamp(radius * 2.15f, 0.8f, 120.0f);
    }
}

void exit_camera_view(AppState& state, bool restore_saved_orbit) {
    if (!state.camera_view_active) return;
    state.camera_view_active = false;
    if (restore_saved_orbit && state.camera_view_has_saved_orbit) {
        state.camera = state.saved_orbit_camera;
    }
    state.camera_view_has_saved_orbit = false;
}

void detach_camera_view_to_orbit(AppState& state, const CameraPose& pose) {
    const glm::vec3 cam_pos = glm::vec3(pose.position);
    const glm::vec3 forward = glm::normalize(glm::vec3(pose.orientation * glm::dvec3(0.0, 0.0, -1.0)));
    const float d = std::clamp(state.camera.distance, 1.5f, 8.0f);
    const glm::vec3 offset_dir = -forward;
    state.camera.target = cam_pos + forward * d;
    state.camera.distance = d;
    state.camera.pitch_deg = std::clamp(glm::degrees(std::asin(std::clamp(offset_dir.y, -1.0f, 1.0f))), -89.0f, 89.0f);
    state.camera.yaw_deg = glm::degrees(std::atan2(offset_dir.x, offset_dir.z));
    state.camera.orthographic = false;
    state.camera_view_active = false;
    state.camera_view_has_saved_orbit = false;
    state.active_view_label = "Perspectiva";
}

bool enter_camera_view(AppState& state, const ResolvedGroupScene* scene) {
    if (!scene || scene->cameras.empty()) {
        state.log("No hay cámaras en el grupo activo para ver en Vista Cámara.");
        return false;
    }
    std::size_t idx = std::min(state.selected_camera_idx, scene->cameras.size() - 1);
    if (!resolved_camera_view_pose(scene->cameras[idx]).has_value()) {
        bool found = false;
        for (std::size_t i = 0; i < scene->cameras.size(); ++i) {
            const Photo* ph = state.project.find_photo(scene->cameras[i].photo_id);
            if (state.hide_excluded_in_3d && ph && ph->excluded_blurry) continue;
            if (resolved_camera_view_pose(scene->cameras[i]).has_value()) {
                idx = i;
                found = true;
                break;
            }
        }
        if (!found) {
            state.log("Ninguna cámara tiene pose 3D todavía. Ejecuta SfM o coloca un Prior primero.");
            return false;
        }
    }
    if (!state.camera_view_active) {
        state.saved_orbit_camera = state.camera;
        state.camera_view_has_saved_orbit = true;
    }
    state.selected_camera_idx = idx;
    state.selection_kind = SelectionKind::PhotoCamera;
    state.center_mode = CenterViewMode::Model3D;
    state.camera_view_active = true;
    state.scroll_to_selected_photo = true;
    state.log("Vista Cámara: " + scene->cameras[idx].photo_name + " (Espacio alterna Foto <-> Modelo 3D | Esc sale)");
    return true;
}

void apply_camera_view_preset(AppState& state, CameraViewPreset preset) {
    exit_camera_view(state, false);
    state.center_mode = CenterViewMode::Model3D;
    state.camera.apply_preset(preset, preset != CameraViewPreset::Perspective);
    switch (preset) {
        case CameraViewPreset::Perspective:    state.active_view_label = "Perspectiva"; break;
        case CameraViewPreset::TopPlanta:      state.active_view_label = "Planta"; break;
        case CameraViewPreset::BottomInferior: state.active_view_label = "Inferior"; break;
        case CameraViewPreset::FrontAlzado:    state.active_view_label = "Alzado"; break;
        case CameraViewPreset::BackTrasero:    state.active_view_label = "Trasero"; break;
        case CameraViewPreset::RightPerfil:    state.active_view_label = "Perfil"; break;
        case CameraViewPreset::LeftIzquierdo:  state.active_view_label = "Izquierdo"; break;
    }
}

bool step_posed_camera_in_view(AppState& state, const ResolvedGroupScene& scene, int dir) {
    if (scene.cameras.empty()) return false;
    const std::size_t n = scene.cameras.size();
    const std::size_t cur = std::min(state.selected_camera_idx, n - 1);
    for (std::size_t step = 1; step <= n; ++step) {
        const std::size_t cand = (dir >= 0) ? ((cur + step) % n) : ((cur + n - step) % n);
        const auto& cam = scene.cameras[cand];
        const Photo* ph = state.project.find_photo(cam.photo_id);
        if (state.hide_excluded_in_3d && ph && ph->excluded_blurry) continue;
        if (resolved_camera_view_pose(cam).has_value()) {
            state.selected_camera_idx = cand;
            state.selection_kind = SelectionKind::PhotoCamera;
            state.scroll_to_selected_photo = true;
            return true;
        }
    }
    return false;
}

int run_headless_smoke_test(const Project& proj) {
    // Verify Orthographic architectural views (Planta / Alzado / Perfil) + picking math are finite and singularity-free (Observe 1.5)
    {
        OrbitCamera cam;
        const ViewportRect vp{0, 0, 1280, 720};
        const CameraViewPreset presets[] = {
            CameraViewPreset::Perspective,
            CameraViewPreset::TopPlanta,
            CameraViewPreset::BottomInferior,
            CameraViewPreset::FrontAlzado,
            CameraViewPreset::BackTrasero,
            CameraViewPreset::RightPerfil,
            CameraViewPreset::LeftIzquierdo
        };
        for (CameraViewPreset p : presets) {
            cam.apply_preset(p, p != CameraViewPreset::Perspective);
            const glm::mat4 V = cam.view_matrix();
            const glm::mat4 P = cam.projection_matrix(16.0f / 9.0f);
            const Ray3D ray = cam.screen_to_ray(640.0f, 360.0f, vp);
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    if (!std::isfinite(V[c][r]) || !std::isfinite(P[c][r])) {
                        std::cerr << "[Smoke Test FAIL] Non-finite camera matrix for preset " << static_cast<int>(p) << "\n";
                        return 1;
                    }
                }
            }
            if (!std::isfinite(ray.direction.x) || !std::isfinite(ray.direction.y) || !std::isfinite(ray.direction.z)) {
                std::cerr << "[Smoke Test FAIL] Non-finite screen_to_ray for preset " << static_cast<int>(p) << "\n";
                return 1;
            }
        }
        cam.apply_preset(CameraViewPreset::TopPlanta, true);
        const Ray3D top_ray = cam.screen_to_ray(640.0f, 360.0f, vp);
        if (top_ray.direction.y > -0.99f) {
            std::cerr << "[Smoke Test FAIL] TopPlanta ray must point straight down -Y\n";
            return 1;
        }
        const CameraViewFit fit_wide = compute_camera_view_fit(vp, 4.0f / 3.0f, 55.0f);
        const CameraViewFit fit_tall = compute_camera_view_fit({0, 0, 500, 900}, 16.0f / 9.0f, 55.0f);
        if (!(fit_wide.photo_x1 > fit_wide.photo_x0 && fit_tall.gl_proj_fov_y_deg > 55.0f)) {
            std::cerr << "[Smoke Test FAIL] CameraViewFit pillarbox/letterbox invariant failed\n";
            return 1;
        }
    }

    std::cout << "[Observe Smoke Test] Project: " << proj.name
              << " | Groups: " << proj.groups.size()
              << " | Photos: " << proj.photos.size() << "\n";
    if (proj.groups.empty()) {
        std::cout << "  Empty project (0 groups) loaded cleanly.\n";
        return 0;
    }

    PipelineRunner runner;
    runner.add_stage(std::make_unique<SemanticValidationStage>());

    PipelineContext ctx;
    ctx.project = const_cast<Project*>(&proj);
    ctx.target_group_id = proj.groups.back().id;

    const StageResult res = runner.run(ctx);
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

// Fast, zero-allocation O(N) structural project hash (v1.0):
// Ignores transient background sharpness_score, root_directory, dirty flags and unedited lazy bitmap_masks.
std::uint64_t compute_project_state_hash(const Project& project) {
    std::uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](std::uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    auto mix_str = [&](std::string_view s) noexcept {
        mix_u64(static_cast<std::uint64_t>(s.size()));
        for (unsigned char c : s) {
            h ^= static_cast<std::uint64_t>(c);
            h *= 1099511628211ULL;
        }
    };
    auto mix_dbl = [&](double d) noexcept {
        const double q = std::isfinite(d) ? std::round(d * 1e5) : 0.0;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &q, sizeof(bits));
        mix_u64(bits);
    };
    auto mix_pose = [&](const std::optional<CameraPose>& p) noexcept {
        mix_u64(p.has_value() ? 1ULL : 0ULL);
        if (!p) return;
        mix_dbl(p->position.x); mix_dbl(p->position.y); mix_dbl(p->position.z);
        mix_dbl(p->orientation.w); mix_dbl(p->orientation.x); mix_dbl(p->orientation.y); mix_dbl(p->orientation.z);
        mix_u64(static_cast<std::uint64_t>(p->provenance));
        mix_dbl(p->confidence);
        mix_dbl(p->position_sigma_m);
    };

    mix_str(project.id);
    mix_str(project.name);
    mix_u64(static_cast<std::uint64_t>(project.default_unassigned_class));

    for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
        const auto& pol = project.policy_matrix.policy_for(static_cast<SemanticClass>(i));
        mix_u64((pol.include_in_mesh ? 1ULL : 0ULL) | (pol.include_in_texture ? 2ULL : 0ULL) |
                (pol.separate_mesh_layer ? 4ULL : 0ULL) | (pol.requires_prior_gating ? 8ULL : 0ULL) |
                (pol.compensate_reflections ? 16ULL : 0ULL));
        mix_dbl(pol.sfm_weight);
    }

    mix_u64(project.camera_profiles.size());
    for (const auto& cp : project.camera_profiles) {
        mix_str(cp.id); mix_str(cp.make_model);
        mix_dbl(cp.intrinsics.focal_length_px); mix_dbl(cp.intrinsics.k1); mix_dbl(cp.intrinsics.k2);
    }

    mix_u64(project.instances.size());
    for (const auto& inst : project.instances) {
        mix_str(inst.id); mix_str(inst.label);
        mix_u64(static_cast<std::uint64_t>(inst.semantic_class));
    }

    mix_u64(project.photos.size());
    for (const auto& ph : project.photos) {
        mix_str(ph.id); mix_str(ph.name); mix_str(ph.file_path);
        mix_str(ph.camera_profile_id);
        mix_u64((ph.excluded_blurry ? 1ULL : 0ULL) | (ph.integrated_in_model ? 2ULL : 0ULL) |
                (static_cast<std::uint64_t>(ph.additive_mode) << 2) |
                (static_cast<std::uint64_t>(ph.mask_review_state) << 4) |
                (static_cast<std::uint64_t>(ph.mask_class_bitmask) << 8));
        mix_str(ph.class_mask_file_path);
        mix_pose(ph.prior_pose);
        mix_pose(ph.computed_pose);
        mix_u64(ph.regions.size());
        for (const auto& r : ph.regions) {
            mix_str(r.id); mix_str(r.instance_id);
            mix_u64(static_cast<std::uint64_t>(r.semantic_class));
            mix_u64(r.polygon_uv.size());
        }
        mix_u64(ph.structural_constraints.size());
        for (const auto& sc : ph.structural_constraints) {
            mix_str(sc.id); mix_u64(static_cast<std::uint64_t>(sc.kind));
            mix_dbl(sc.known_length_m);
            mix_u64(sc.enforce_zero_roughness ? 1ULL : 0ULL);
            mix_u64(sc.points_uv.size());
        }
    }

    mix_u64(project.groups.size());
    for (const auto& g : project.groups) {
        mix_str(g.id); mix_str(g.name);
        mix_u64(static_cast<std::uint64_t>(g.kind) | (g.visible ? 4ULL : 0ULL));
        mix_u64(g.photo_ids.size());
        mix_u64(g.environment.points.size());
        if (!g.environment.points.empty()) {
            const auto& p0 = g.environment.points.front().position;
            const auto& p1 = g.environment.points.back().position;
            mix_dbl(p0.x); mix_dbl(p0.y); mix_dbl(p0.z);
            mix_dbl(p1.x); mix_dbl(p1.y); mix_dbl(p1.z);
        }
        mix_u64(g.environment.islands.size());
        for (const auto& isl : g.environment.islands) {
            mix_str(isl.id); mix_u64(isl.photo_ids.size()); mix_u64(isl.visible ? 1ULL : 0ULL);
            mix_dbl(isl.bbox_min.x); mix_dbl(isl.bbox_max.z);
        }
        mix_u64(g.environment.guide_objects.size());
        for (const auto& gd : g.environment.guide_objects) {
            mix_str(gd.id); mix_str(gd.name); mix_str(gd.instance_id);
            mix_u64(static_cast<std::uint64_t>(gd.shape) | (gd.visible ? 8ULL : 0ULL) | (gd.exact_metric_scale ? 16ULL : 0ULL));
            mix_dbl(gd.transform.position.x); mix_dbl(gd.transform.position.y); mix_dbl(gd.transform.position.z);
            mix_dbl(gd.transform.scale.x); mix_dbl(gd.transform.scale.y); mix_dbl(gd.transform.scale.z);
            mix_dbl(gd.transform.rotation.w); mix_dbl(gd.transform.rotation.y);
        }
        mix_u64(g.models.size());
        for (const auto& m : g.models) {
            mix_str(m.id); mix_str(m.name); mix_str(m.instance_id);
            mix_str(m.preview.texture_path);
            mix_str(m.preview.normal_texture_path);
            mix_u64(m.preview.vertices.size());
            mix_u64(m.preview.indices.size());
            mix_u64(m.preview.uvs.size());
        }
        mix_u64(g.merged_children.size());
        for (const auto& ch : g.merged_children) {
            mix_str(ch.child_group_id);
            mix_dbl(ch.transform.position.x); mix_dbl(ch.transform.position.y); mix_dbl(ch.transform.position.z);
            mix_dbl(ch.transform.rotation.w); mix_dbl(ch.transform.rotation.y);
            mix_dbl(ch.transform.scale.x);
        }
    }
    mix_u64(project.control_points.size());
    for (const auto& cp : project.control_points) {
        mix_str(cp.id); mix_str(cp.name);
        mix_u64(cp.observations.size());
        for (const auto& obs : cp.observations) {
            mix_str(obs.photo_id);
            mix_dbl(obs.uv.x); mix_dbl(obs.uv.y);
        }
        mix_u64(cp.world_position.has_value() ? 1ULL : 0ULL);
        if (cp.world_position.has_value()) {
            mix_dbl(cp.world_position->x); mix_dbl(cp.world_position->y); mix_dbl(cp.world_position->z);
        }
    }
    mix_u64(project.distance_constraints.size());
    for (const auto& dc : project.distance_constraints) {
        mix_str(dc.cp_a_id); mix_str(dc.cp_b_id); mix_dbl(dc.distance_m);
    }
    return h;
}

bool has_unsaved_changes(const AppState& state) {
    if (state.sfm_runner.is_running()) return true;
    for (const auto& ph : state.project.photos) {
        if (ph.mask_dirty) return true;
    }
    return compute_project_state_hash(state.project) != state.saved_state_hash;
}

void mark_project_saved_baseline(AppState& state) {
    state.saved_state_hash = compute_project_state_hash(state.project);
}

void push_project_undo(AppState& state, std::string label) {
    ProjectUndoSnapshot snap;
    snap.project = state.project;
    // Strip heavy lazy bitmap_mask buffers from project-level undo (Capas 2D has its own 25-step undo!)
    for (auto& ph : snap.project.photos) {
        if (!ph.mask_dirty) ph.bitmap_mask = SemanticBitmapMask{};
    }
    snap.active_group_idx = state.active_group_idx;
    snap.label = std::move(label);
    state.undo_stack.push_back(std::move(snap));
    if (state.undo_stack.size() > 8) {
        state.undo_stack.erase(state.undo_stack.begin());
    }
    state.redo_stack.clear();
}

bool action_undo_project(AppState& state) {
    if (state.undo_stack.empty() || state.sfm_runner.is_running()) return false;
    ProjectUndoSnapshot cur;
    cur.project = state.project;
    cur.active_group_idx = state.active_group_idx;
    cur.label = state.undo_stack.back().label;
    state.redo_stack.push_back(std::move(cur));
    if (state.redo_stack.size() > 8) state.redo_stack.erase(state.redo_stack.begin());

    auto prev = std::move(state.undo_stack.back());
    state.undo_stack.pop_back();
    state.project = std::move(prev.project);
    state.active_group_idx = state.project.groups.empty() ? 0 : (prev.active_group_idx % state.project.groups.size());
    state.selected_guide_id.clear();
    state.selected_island_id.clear();
    state.gizmo_active_axis = -1;
    state.gizmo_hovered_axis = -1;
    state.layer_editor.cached_photo_id.clear();
    state.log("Deshacer: " + prev.label);
    return true;
}

bool action_redo_project(AppState& state) {
    if (state.redo_stack.empty() || state.sfm_runner.is_running()) return false;
    ProjectUndoSnapshot cur;
    cur.project = state.project;
    cur.active_group_idx = state.active_group_idx;
    cur.label = state.redo_stack.back().label;
    state.undo_stack.push_back(std::move(cur));
    if (state.undo_stack.size() > 8) state.undo_stack.erase(state.undo_stack.begin());

    auto next = std::move(state.redo_stack.back());
    state.redo_stack.pop_back();
    state.project = std::move(next.project);
    state.active_group_idx = state.project.groups.empty() ? 0 : (next.active_group_idx % state.project.groups.size());
    state.selected_guide_id.clear();
    state.selected_island_id.clear();
    state.gizmo_active_axis = -1;
    state.gizmo_hovered_axis = -1;
    state.layer_editor.cached_photo_id.clear();
    state.log("Rehacer: " + next.label);
    return true;
}

void fit_crop_box_to_active_group(AppState& state) {
    Group* grp = resolve_editable_atomic_group(state);
    if (!grp) return;
    glm::vec3 bmin(1e30f), bmax(-1e30f);
    std::size_t cnt = 0;
    for (const auto& m : grp->models) {
        const std::size_t stride = std::max<std::size_t>(1, m.preview.vertices.size() / 6000);
        for (std::size_t i = 0; i < m.preview.vertices.size(); i += stride) {
            bmin = glm::min(bmin, m.preview.vertices[i]);
            bmax = glm::max(bmax, m.preview.vertices[i]);
            ++cnt;
        }
    }
    if (cnt == 0) {
        const std::size_t stride = std::max<std::size_t>(1, grp->environment.points.size() / 6000);
        for (std::size_t i = 0; i < grp->environment.points.size(); i += stride) {
            const glm::vec3 p(grp->environment.points[i].position);
            bmin = glm::min(bmin, p);
            bmax = glm::max(bmax, p);
            ++cnt;
        }
    }
    if (cnt > 0) {
        const glm::vec3 pad = glm::max((bmax - bmin) * 0.04f, glm::vec3(0.10f));
        bmin -= pad;
        bmax += pad;
        state.crop_min[0] = bmin.x; state.crop_min[1] = bmin.y; state.crop_min[2] = bmin.z;
        state.crop_max[0] = bmax.x; state.crop_max[1] = bmax.y; state.crop_max[2] = bmax.z;
    }
}

void action_apply_crop_box(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Espera a que termine el cálculo en curso antes de recortar.");
        return;
    }
    Group* grp = resolve_editable_atomic_group(state);
    if (!grp) return;
    push_project_undo(state, "Recorte 3D (Crop Box)");
    const glm::vec3 bmin(state.crop_min[0], state.crop_min[1], state.crop_min[2]);
    const glm::vec3 bmax(state.crop_max[0], state.crop_max[1], state.crop_max[2]);

    std::size_t kept_tris = 0;
    for (auto& m : grp->models) {
        const auto cr = observe::sfm::crop_mesh_and_points_to_aabb(&m.preview, nullptr, bmin, bmax);
        kept_tris += cr.kept_triangles;
    }
    const auto cr_pts = observe::sfm::crop_mesh_and_points_to_aabb(nullptr, &grp->environment.points, bmin, bmax);
    state.project.mark_dependents_dirty(grp->id);
    state.log("Caja de Recorte aplicada: conservados " + std::to_string(kept_tris) +
              " triángulos y " + std::to_string(cr_pts.kept_points) + " puntos 3D (Ctrl+Z deshace).");
}

void apply_loaded_project_view_defaults(AppState& state) {
    bool has_reconstructed_mesh = false;
    glm::vec3 bmin(1e9f), bmax(-1e9f);
    std::size_t sample_cnt = 0;

    if (!state.project.groups.empty()) {
        const auto& grp = state.project.groups[state.active_group_idx % state.project.groups.size()];
        for (const auto& m : grp.models) {
            if (!m.preview.vertices.empty() && m.preview.indices.size() >= 3) {
                has_reconstructed_mesh = true;
                const std::size_t stride = std::max<std::size_t>(1, m.preview.vertices.size() / 4000);
                for (std::size_t i = 0; i < m.preview.vertices.size(); i += stride) {
                    bmin = glm::min(bmin, m.preview.vertices[i]);
                    bmax = glm::max(bmax, m.preview.vertices[i]);
                    ++sample_cnt;
                }
            }
        }
        if (sample_cnt == 0 && !grp.environment.points.empty()) {
            const std::size_t stride = std::max<std::size_t>(1, grp.environment.points.size() / 4000);
            for (std::size_t i = 0; i < grp.environment.points.size(); i += stride) {
                const glm::vec3 p(grp.environment.points[i].position);
                bmin = glm::min(bmin, p);
                bmax = glm::max(bmax, p);
                ++sample_cnt;
            }
        }
    }

    if (has_reconstructed_mesh) {
        // Show crisp solid/textured surface immediately without 100k dots or cyan wireframe clutter
        state.show_models_solid = true;
        state.show_mesh_texture = true;
        state.show_models_wireframe = false;
        state.show_point_cloud = false;
    } else {
        state.show_point_cloud = true;
        state.show_models_solid = true;
        state.show_models_wireframe = true;
    }

    if (sample_cnt > 0) {
        const glm::vec3 center = 0.5f * (bmin + bmax);
        const float radius = std::max(0.8f, glm::length(bmax - bmin) * 0.45f);
        state.camera.target = center;
        state.camera.distance = std::clamp(radius * 1.9f, 2.2f, 80.0f);
    }
}

void action_open_project(AppState& state) {
    if (auto path = open_project_dialog()) {
        std::string err;
        if (auto loaded = load_project_file(*path, &err)) {
            state.sfm_runner.request_cancel();
            state.sfm_job_project_id.clear();
            state.project = std::move(*loaded);
            state.current_project_path = *path;
            state.project.root_directory = path_to_utf8(path->parent_path());
            state.active_group_idx = first_visible_group_index(state.project);
            state.selected_camera_idx = 0;
            state.selection_kind = SelectionKind::PhotoCamera;
            state.selected_guide_id.clear();
            state.gizmo_active_axis = -1;
            state.gizmo_hovered_axis = -1;
            state.alt_rotate_dragging = false;
            state.layer_editor.cached_photo_id.clear();
            state.layer_editor.active_photo_id.clear();
            state.layer_editor.draft_polygon_uv.clear();
            state.tex_cache.clear();
            state.tex_cache.enqueue_background_analysis(state.project.photos, path_from_utf8(state.project.root_directory));
            apply_loaded_project_view_defaults(state);
            mark_project_saved_baseline(state);
            state.log("Proyecto abierto: " + path_to_utf8(path->filename()));
        } else {
            state.log("Error al abrir proyecto: " + err);
        }
    }
}

bool action_save_project(AppState& state, bool force_dialog) {
    std::filesystem::path target = state.current_project_path;
    if (force_dialog || target.empty()) {
        const std::string def_name = state.project.id + ".observe.json";
        auto picked = save_project_dialog(def_name);
        if (!picked) return false;
        target = *picked;
    }

    // Auto-save any modified 2D panoptic bitmap masks (PNG + companion .oinst) alongside project
    const std::filesystem::path proj_dir = target.parent_path();
    std::size_t saved_masks = 0;
    for (auto& ph : state.project.photos) {
        if (!ph.bitmap_mask.empty() && ph.mask_dirty) {
            const std::string safe_id = sanitize_filename_component(ph.id);
            const std::filesystem::path rel_png = std::filesystem::path("masks") / (safe_id + "_class.png");
            const std::filesystem::path out_png = proj_dir / rel_png;
            if (save_class_mask_png(ph.bitmap_mask, out_png)) {
                ph.class_mask_file_path = path_to_utf8(rel_png);
                ph.mask_dirty = false;
                ph.sync_mask_summary();
                ++saved_masks;
            }
        }
    }

    std::string err;
    if (save_project_file(state.project, target, &err)) {
        state.current_project_path = target;
        state.project.root_directory = path_to_utf8(proj_dir);
        mark_project_saved_baseline(state);
        std::string extra = (saved_masks > 0) ? (" (+" + std::to_string(saved_masks) + " máscaras PNG)") : "";
        state.log("Proyecto guardado: " + path_to_utf8(target) + extra);
        return true;
    } else {
        state.log("Error al guardar: " + err);
        return false;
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
        ph.name = path_to_utf8(fp.filename());
        ph.file_path = path_to_utf8(fp);
        ph.capture_session_id = "session-" + target_group->id;
        ph.additive_mode = AdditiveMode::FillAndRefine;
        ph.integrated_in_model = false; // Pending additive update (Rule R-09)
        // Rule R-03: Priors are optional — imported photos start without a fake auto-generated pose.
        ph.prior_pose = std::nullopt;

        int w = 1920, h = 1080;
        const bool probed = probe_photo_dimensions(fp, w, h);
        if (probed) {
            ph.width = w;
            ph.height = h;
        }

        // Automatically read JPEG EXIF (phone make/model/focal/orientation) & bind shared CameraProfile (Rule R-10)
        const ExifMetadata exif = read_jpeg_exif_file(fp);
        if (probed && (exif.orientation == 6 || exif.orientation == 8)) {
            std::swap(ph.width, ph.height);
        }
        CameraProfile& cam_prof = state.project.find_or_create_camera_profile_from_exif(exif, ph.width, ph.height);
        ph.camera_profile_id = cam_prof.id;
        ph.intrinsics = cam_prof.intrinsics;

        target_group->photo_ids.push_back(ph.id);
        state.project.photos.push_back(std::move(ph));
    }

    state.project.mark_dependents_dirty(target_group->id);
    state.tex_cache.enqueue_background_analysis(state.project.photos, path_from_utf8(state.project.root_directory));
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

float compute_rotation_ring_angle(const OrbitCamera& camera,
                                  const ViewportRect& vp,
                                  const glm::vec3& origin,
                                  int axis,
                                  float mouse_x,
                                  float mouse_y,
                                  float fallback_angle) {
    const glm::vec3 normals[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    // Right-handed bases: cross(basis_a[a], basis_b[a]) == +normals[a] so ring drags track 1:1
    const glm::vec3 basis_a[3] = {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}};
    const glm::vec3 basis_b[3] = {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}};
    if (axis < 0 || axis > 2) return fallback_angle;

    const Ray3D ray = camera.screen_to_ray(mouse_x, mouse_y, vp);
    glm::vec3 hit{0.0f};
    if (!ray_intersect_plane(ray, origin, normals[axis], hit)) {
        return fallback_angle;
    }
    const glm::vec3 rel = hit - origin;
    const float u = glm::dot(rel, basis_a[axis]);
    const float v = glm::dot(rel, basis_b[axis]);
    if (u * u + v * v < 1e-8f) return fallback_angle;
    return std::atan2(v, u);
}

int hit_test_rotation_gizmo(const OrbitCamera& camera,
                            const ViewportRect& vp,
                            const glm::vec3& origin,
                            float radius,
                            float mouse_x,
                            float mouse_y,
                            float* out_angle = nullptr) {
    const Ray3D ray = camera.screen_to_ray(mouse_x, mouse_y, vp);
    const glm::vec3 normals[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    // Right-handed bases: cross(basis_a[a], basis_b[a]) == +normals[a] so ring drags track 1:1
    const glm::vec3 basis_a[3] = {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}};
    const glm::vec3 basis_b[3] = {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}};
    const float band = radius * 0.22f;

    int best_axis = -1;
    float best_ray_t = 1e9f;
    float best_angle = 0.0f;

    for (int a = 0; a < 3; ++a) {
        glm::vec3 hit{0.0f};
        float ray_t = 1e9f;
        if (!ray_intersect_plane(ray, origin, normals[a], hit, &ray_t)) continue;
        const glm::vec3 rel = hit - origin;
        const float r = glm::length(rel);
        if (std::abs(r - radius) <= band && ray_t < best_ray_t) {
            best_ray_t = ray_t;
            best_axis = a;
            best_angle = std::atan2(glm::dot(rel, basis_b[a]), glm::dot(rel, basis_a[a]));
        }
    }
    if (best_axis >= 0 && out_angle) {
        *out_angle = best_angle;
    }
    return best_axis;
}

ProxyGuideObject* find_guide_in_project(Project& proj,
                                        std::string_view guide_id,
                                        std::string* out_group_id = nullptr) {
    if (guide_id.empty()) return nullptr;
    for (auto& g : proj.groups) {
        for (auto& gd : g.environment.guide_objects) {
            if (gd.id == guide_id) {
                if (out_group_id) *out_group_id = g.id;
                return &gd;
            }
        }
    }
    return nullptr;
}

std::string pick_guide_in_viewport(const OrbitCamera& camera,
                                   const ViewportRect& vp,
                                   const ResolvedGroupScene& scene,
                                   float mouse_x,
                                   float mouse_y) {
    const Ray3D ray = camera.screen_to_ray(mouse_x, mouse_y, vp);
    std::string best_id;
    float best_ray_t = 1e9f;

    for (const auto& rg : scene.guides) {
        if (!rg.guide.visible) continue;
        const glm::vec3 center = glm::vec3(rg.world_transform.position);
        const float radius = std::clamp(
            static_cast<float>(glm::length(rg.world_transform.scale)) * 0.45f,
            0.35f,
            4.5f);
        float ray_t = 1e9f;
        const float dist = ray_distance_to_point(ray, center, &ray_t);
        if (dist <= radius && ray_t < best_ray_t) {
            best_ray_t = ray_t;
            best_id = rg.guide.id;
        }
    }
    return best_id;
}

void apply_free_mouse_rotation(glm::dquat& orientation, float delta_x_px, float delta_y_px) {
    const double yaw_rad = glm::radians(static_cast<double>(-delta_x_px) * 0.35);
    const double pitch_rad = glm::radians(static_cast<double>(-delta_y_px) * 0.35);
    const glm::dquat q_yaw = glm::angleAxis(yaw_rad, glm::dvec3(0.0, 1.0, 0.0));
    orientation = glm::normalize(q_yaw * orientation);
    const glm::dvec3 local_right = glm::normalize(orientation * glm::dvec3(1.0, 0.0, 0.0));
    const glm::dquat q_pitch = glm::angleAxis(pitch_rad, local_right);
    orientation = glm::normalize(q_pitch * orientation);
}

void register_instance_id_if_missing(Project& proj,
                                     const std::string& instance_id,
                                     const std::string& label,
                                     const glm::vec3& color) {
    if (instance_id.empty() || proj.find_instance(instance_id) != nullptr) return;
    proj.instances.push_back({
        instance_id,
        label.empty() ? instance_id : label,
        SemanticClass::Identified,
        color,
        "Guia 3D registrada manualmente"});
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
    target_group->folder_path = path_to_utf8(*folder);
    import_photo_files_into_group(state, target_group, files);
}

void action_open_video_import(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Espera a que termine el cálculo en curso antes de importar un vídeo.");
        return;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Crea un grupo antes de importar un vídeo.");
        return;
    }
    auto video = open_video_file_dialog();
    if (!video) return;
    state.pending_video_path = *video;
    state.pending_video_meta = probe_video_metadata(*video);
    if (state.pending_video_meta.ok && state.pending_video_meta.duration_seconds > 2.0) {
        // Recommend ~1 sharp frame every 1.2s (e.g. ~200 frames for a 4-minute desk scan), clamped [40..320]
        state.video_target_frames = std::clamp(
            static_cast<int>(std::round(state.pending_video_meta.duration_seconds / 1.2)),
            40,
            320);
    } else {
        state.video_target_frames = 150;
    }
    state.video_replace_group = false;
    state.open_video_import_modal = true;
}

bool action_decimate_active_mesh(AppState& state, int target_tris) {
    if (state.sfm_runner.is_running()) {
        state.log("Espera a que termine el cálculo en curso antes de simplificar la malla.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group || target_group->models.empty()) {
        state.log("No hay ninguna malla 3D en el grupo activo para simplificar.");
        return false;
    }
    ModelAsset* target_model = nullptr;
    for (auto it = target_group->models.rbegin(); it != target_group->models.rend(); ++it) {
        if (!it->preview.vertices.empty() && it->preview.indices.size() >= 6) {
            target_model = &(*it);
            break;
        }
    }
    if (!target_model) {
        state.log("La malla del grupo activo no contiene triángulos suficientes.");
        return false;
    }
    const std::size_t before_tris = target_model->preview.indices.size() / 3;
    const std::size_t budget = static_cast<std::size_t>(std::max(100, target_tris));
    if (before_tris <= budget) {
        state.log("La malla ya tiene " + std::to_string(before_tris) + " triángulos (<= objetivo " + std::to_string(budget) + ").");
        return true;
    }
    push_project_undo(state, "Simplificar Malla QEM");
    // Re-acquire pointer after undo snapshot (copy didn't move state.project, still safe)
    const std::size_t after_tris = observe::sfm::decimate_mesh_qem(target_model->preview, budget);
    state.project.mark_dependents_dirty(target_group->id);
    state.log("[QEM] Malla simplificada: " + std::to_string(before_tris) + " -> " +
              std::to_string(after_tris) + " triángulos (UVs y bordes preservados).");
    return true;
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

    imported->model.id = "mdl-" + std::to_string(target_group->models.size() + 1) + "-" +
                         sanitize_filename_component(path_to_utf8(picked->stem()));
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

void auto_frame_camera_to_sfm(AppState& state, const observe::sfm::SfmResult& res) {
    glm::dvec3 bmin(1e9), bmax(-1e9);
    std::size_t cnt = 0;
    for (const auto& [_, pose] : res.computed_poses) {
        bmin = glm::min(bmin, pose.position);
        bmax = glm::max(bmax, pose.position);
        ++cnt;
    }
    for (const auto& pt : res.points) {
        bmin = glm::min(bmin, pt.position);
        bmax = glm::max(bmax, pt.position);
        ++cnt;
    }
    if (cnt == 0) return;
    const glm::vec3 center = glm::vec3((bmin + bmax) * 0.5);
    const float radius = std::max(1.2f, glm::length(glm::vec3(bmax - bmin)) * 0.5f);
    state.camera.target = center;
    state.camera.distance = std::clamp(radius * 1.9f, 2.5f, 80.0f);
}

bool action_start_sfm(AppState& state, bool additive_only) {
    if (state.sfm_runner.is_running()) {
        state.log("Ya hay un cálculo SfM en curso. Pulsa 'Cancelar' para detenerlo.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Selecciona un grupo atómico antes de ejecutar SfM.");
        return false;
    }
    std::size_t active_photos = 0;
    for (const auto& pid : target_group->photo_ids) {
        if (const Photo* ph = state.project.find_photo(pid)) {
            if (!ph->excluded_blurry) ++active_photos;
        }
    }
    if (active_photos < 2) {
        state.log("SfM requiere al menos 2 fotos activas (no excluidas) en '" + target_group->name + "'.");
        return false;
    }

    observe::sfm::SfmOptions opts;
    opts.additive_only = additive_only;
    opts.enable_focal_refinement = true;
    opts.enable_distortion_refinement = true;

    state.sfm_job_project_id = state.project.id;
    const bool started = state.sfm_runner.start(
        state.project,
        target_group->id,
        path_from_utf8(state.project.root_directory),
        opts);
    if (started) {
        state.log(std::string("Iniciando SfM ") + (additive_only ? "Aditivo (R-09)" : "Completo") +
                  " sobre '" + target_group->name + "' (" + std::to_string(active_photos) + " fotos activas)...");
    }
    return started;
}

bool action_start_dense_mvs(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Ya hay un cálculo en curso. Pulsa 'Cancelar' para detenerlo.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Selecciona un grupo atómico antes de ejecutar MVS Denso.");
        return false;
    }
    std::size_t reg_photos = 0;
    for (const auto& pid : target_group->photo_ids) {
        if (const Photo* ph = state.project.find_photo(pid)) {
            if (!ph->excluded_blurry && ph->computed_pose.has_value()) ++reg_photos;
        }
    }
    if (reg_photos < 2) {
        state.log("MVS Denso requiere al menos 2 fotos colocadas por SfM. Pulsa 'Calcular SfM' primero.");
        return false;
    }

    observe::sfm::MvsDenseOptions opts;
    opts.enable_coarse_to_fine = state.mvs_coarse_to_fine;
    opts.enable_planar_prior = state.mvs_enable_planar_prior;
    opts.enable_ai_depth_fill = state.mvs_enable_ai_depth_fill;
    opts.max_reference_views = state.mvs_max_reference_views;
    if (state.mvs_quality_preset == 0) {
        opts.max_image_dim = 480;
        opts.max_output_points = 200000;
        opts.iterations = 3;
    } else if (state.mvs_quality_preset == 2) {
        opts.max_image_dim = 960;
        opts.max_output_points = 1000000;
        opts.iterations = 4;
    } else if (state.mvs_quality_preset == 3) {
        opts.max_image_dim = 1440;
        opts.max_output_points = 2000000;
        opts.iterations = 4;
    } else {
        opts.max_image_dim = 640;
        opts.max_output_points = 500000;
        opts.iterations = 3;
    }
    if (state.crop_box_enabled && state.mvs_use_crop_box_roi) {
        opts.use_roi_box = true;
        opts.max_reference_views = 0; // ROI already culls strictly to frames viewing the Focus Box
        opts.roi_min = glm::min(glm::dvec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                glm::dvec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
        opts.roi_max = glm::max(glm::dvec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                glm::dvec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
        // Optical Virtual Crop keeps ROI views compact, so automatically push native resolution (1280..1920px)!
        opts.max_image_dim = std::max(opts.max_image_dim, (state.mvs_quality_preset >= 2) ? 1920 : 1280);
    }
    state.sfm_job_project_id = state.project.id;
    const bool started = state.sfm_runner.start_dense_mvs(
        state.project,
        target_group->id,
        path_from_utf8(state.project.root_directory),
        opts);
    if (started) {
        state.log(std::string("Iniciando Nube Densa ") +
                  (opts.use_roi_box ? "(Zona 3D ROI Nativa " : "(PatchMatch MVS Semántico ") +
                  std::to_string(opts.max_image_dim) + "px) sobre '" + target_group->name +
                  "' (" + std::to_string(reg_photos) + " cámaras registradas)...");
    }
    return started;
}

bool action_start_mesh_reconstruct(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Ya hay un cálculo en curso. Pulsa 'Cancelar' para detenerlo.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Selecciona un grupo atómico antes de generar la malla 3D.");
        return false;
    }
    if (target_group->environment.points.size() < 16) {
        state.log("Se necesitan al menos 16 puntos 3D para generar malla. Ejecuta SfM o Nube Densa primero.");
        return false;
    }

    observe::sfm::MeshReconstructOptions opts;
    opts.grid_resolution = std::clamp(state.mesh_grid_resolution, 64, 512);
    opts.taubin_iterations = std::clamp(state.mesh_taubin_iterations, 0, 20);
    opts.max_hole_edges = std::clamp(state.mesh_max_hole_edges, 0, 96);
    opts.reestimate_coherent_normals = state.mesh_clean_normals_and_shards;
    opts.filter_outliers = state.mesh_clean_normals_and_shards;
    opts.remove_small_components = state.mesh_clean_normals_and_shards;
    if (state.crop_box_enabled && state.mvs_use_crop_box_roi) {
        opts.use_roi_box = true;
        opts.roi_min = glm::min(glm::dvec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                glm::dvec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
        opts.roi_max = glm::max(glm::dvec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                glm::dvec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
    }
    state.sfm_job_project_id = state.project.id;
    const bool started = state.sfm_runner.start_mesh_reconstruct(
        state.project,
        target_group->id,
        opts);
    if (started) {
        state.log("Generando Malla 3D (TSDF disperso 8x8x8 + suavizado Taubin) desde " +
                  std::to_string(target_group->environment.points.size()) + " puntos en '" + target_group->name + "'...");
    }
    return started;
}

bool action_start_texture_bake(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Ya hay un cálculo en curso. Pulsa 'Cancelar' para detenerlo.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Selecciona un grupo atómico antes de texturizar la malla 3D.");
        return false;
    }
    bool has_mesh = false;
    for (const auto& m : target_group->models) {
        if (!m.preview.vertices.empty() && m.preview.indices.size() >= 3) {
            has_mesh = true;
            break;
        }
    }
    if (!has_mesh) {
        state.log("Genera primero una Malla 3D antes de proyectar la textura UV.");
        return false;
    }
    std::size_t reg_photos = 0;
    for (const auto& pid : target_group->photo_ids) {
        if (const Photo* ph = state.project.find_photo(pid)) {
            if (!ph->excluded_blurry && ph->computed_pose.has_value()) ++reg_photos;
        }
    }
    if (reg_photos == 0) {
        state.log("Texturizar Malla UV requiere al menos 1 foto con pose calculada (SfM).");
        return false;
    }

    observe::sfm::TextureBakeOptions opts;
    opts.atlas_size = (state.texture_atlas_preset == 0) ? 1024
                    : (state.texture_atlas_preset == 2) ? 4096 : 2048;
    opts.max_photo_dim = (opts.atlas_size >= 4096) ? 2048 : 1600;
    opts.equalize_exposure = state.texture_equalize_exposure;
    opts.bake_normal_map = state.texture_bake_normal_map;

    std::filesystem::path out_dir;
    if (!state.current_project_path.empty()) {
        out_dir = state.current_project_path.parent_path();
    } else if (!state.project.root_directory.empty()) {
        out_dir = path_from_utf8(state.project.root_directory);
    } else {
        std::error_code ec;
        out_dir = std::filesystem::current_path(ec);
    }
    const std::string png_name = sanitize_filename_component(state.project.id) + "_" +
                                 sanitize_filename_component(target_group->id) + "_albedo.png";
    const std::filesystem::path out_png = out_dir / png_name;

    state.sfm_job_project_id = state.project.id;
    const bool started = state.sfm_runner.start_texture_bake(
        state.project,
        target_group->id,
        path_from_utf8(state.project.root_directory),
        out_png,
        opts);
    if (started) {
        state.log("Proyectando Textura Fotográfica UV (" + std::to_string(opts.atlas_size) + "px) desde " +
                  std::to_string(reg_photos) + " fotos en '" + target_group->name + "'...");
    }
    return started;
}

bool action_start_full_auto_pipeline(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Ya hay un cálculo en curso. Pulsa 'Cancelar' para detenerlo.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Selecciona un grupo atómico antes de lanzar el Pipeline 1-Clic.");
        return false;
    }
    std::size_t active_photos = 0;
    std::size_t already_reg = 0;
    for (const auto& pid : target_group->photo_ids) {
        if (const Photo* ph = state.project.find_photo(pid)) {
            if (!ph->excluded_blurry) {
                ++active_photos;
                if (ph->computed_pose.has_value()) ++already_reg;
            }
        }
    }
    if (active_photos < 2) {
        state.log("El Pipeline 1-Clic requiere al menos 2 fotos activas en '" + target_group->name + "'.");
        return false;
    }

    FullAutoPipelineOptions opts;
    opts.run_ai_segment = state.auto_pipeline_run_ai;
    opts.skip_reviewed_ai = state.ai_skip_reviewed;
    opts.ai_opts = state.layer_editor.ai_seg_opts;

    opts.run_sfm = !(state.auto_pipeline_reuse_sfm && already_reg >= 2);
    opts.sfm_opts.additive_only = false;
    opts.sfm_opts.enable_focal_refinement = true;
    opts.sfm_opts.enable_distortion_refinement = true;

    opts.run_mvs = true;
    opts.mvs_opts.enable_coarse_to_fine = state.mvs_coarse_to_fine;
    opts.mvs_opts.enable_planar_prior = state.mvs_enable_planar_prior;
    opts.mvs_opts.enable_ai_depth_fill = state.mvs_enable_ai_depth_fill;
    opts.mvs_opts.max_reference_views = state.mvs_max_reference_views;
    if (state.mvs_quality_preset == 0) {
        opts.mvs_opts.max_image_dim = 480;
        opts.mvs_opts.max_output_points = 200000;
        opts.mvs_opts.iterations = 3;
    } else if (state.mvs_quality_preset == 2) {
        opts.mvs_opts.max_image_dim = 960;
        opts.mvs_opts.max_output_points = 1000000;
        opts.mvs_opts.iterations = 4;
    } else if (state.mvs_quality_preset == 3) {
        opts.mvs_opts.max_image_dim = 1440;
        opts.mvs_opts.max_output_points = 2000000;
        opts.mvs_opts.iterations = 4;
    } else {
        opts.mvs_opts.max_image_dim = 640;
        opts.mvs_opts.max_output_points = 500000;
        opts.mvs_opts.iterations = 3;
    }
    if (state.crop_box_enabled && state.mvs_use_crop_box_roi) {
        opts.mvs_opts.use_roi_box = true;
        opts.mvs_opts.max_reference_views = 0;
        opts.mvs_opts.roi_min = glm::min(glm::dvec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                         glm::dvec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
        opts.mvs_opts.roi_max = glm::max(glm::dvec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                         glm::dvec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
        opts.mvs_opts.max_image_dim = std::max(opts.mvs_opts.max_image_dim, (state.mvs_quality_preset >= 2) ? 1920 : 1280);
    }

    opts.run_mesh = true;
    opts.mesh_opts.grid_resolution = std::clamp(state.mesh_grid_resolution, 64, 512);
    opts.mesh_opts.taubin_iterations = std::clamp(state.mesh_taubin_iterations, 0, 20);
    opts.mesh_opts.max_hole_edges = std::clamp(state.mesh_max_hole_edges, 0, 96);
    opts.mesh_opts.reestimate_coherent_normals = state.mesh_clean_normals_and_shards;
    opts.mesh_opts.filter_outliers = state.mesh_clean_normals_and_shards;
    opts.mesh_opts.remove_small_components = state.mesh_clean_normals_and_shards;
    if (opts.mvs_opts.use_roi_box) {
        opts.mesh_opts.use_roi_box = true;
        opts.mesh_opts.roi_min = opts.mvs_opts.roi_min;
        opts.mesh_opts.roi_max = opts.mvs_opts.roi_max;
    }

    opts.run_texture = true;
    opts.tex_opts.atlas_size = (state.texture_atlas_preset == 0) ? 1024
                             : (state.texture_atlas_preset == 2) ? 4096 : 2048;
    opts.tex_opts.max_photo_dim = (opts.tex_opts.atlas_size >= 4096) ? 2048 : 1600;
    opts.tex_opts.equalize_exposure = state.texture_equalize_exposure;
    opts.tex_opts.bake_normal_map = state.texture_bake_normal_map;

    std::filesystem::path out_dir;
    if (!state.current_project_path.empty()) {
        out_dir = state.current_project_path.parent_path();
    } else if (!state.project.root_directory.empty()) {
        out_dir = path_from_utf8(state.project.root_directory);
    } else {
        std::error_code ec;
        out_dir = std::filesystem::current_path(ec);
    }
    const std::string png_name = sanitize_filename_component(state.project.id) + "_" +
                                 sanitize_filename_component(target_group->id) + "_albedo.png";
    opts.out_atlas_png = out_dir / png_name;

    state.sfm_job_project_id = state.project.id;
    const bool started = state.sfm_runner.start_full_auto_pipeline(
        state.project,
        target_group->id,
        path_from_utf8(state.project.root_directory),
        std::move(opts));
    if (started) {
        state.log(std::string("Iniciando Pipeline 1-Clic sobre '") + target_group->name + "' (" +
                  (state.auto_pipeline_run_ai ? "IA -> " : "") +
                  (opts.run_sfm ? "SfM -> " : "(SfM existente) -> ") +
                  "MVS " + std::to_string(state.mvs_max_reference_views > 0 ? state.mvs_max_reference_views : static_cast<int>(active_photos)) +
                  " vistas -> Malla TSDF -> Textura UV)...");
    }
    return started;
}

bool action_start_ai_segment_group(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Ya hay un cálculo en curso. Pulsa 'Cancelar' para detenerlo.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group || target_group->photo_ids.empty()) {
        state.log("Añade fotos al grupo antes de ejecutar Auto-Segmentación IA.");
        return false;
    }
    state.sfm_job_project_id = state.project.id;
    const bool started = state.sfm_runner.start_ai_segment_group(
        state.project,
        target_group->id,
        path_from_utf8(state.project.root_directory),
        state.layer_editor.ai_seg_opts,
        state.ai_skip_reviewed);
    if (started) {
        const AiVisionStatus ast = AiVisionEngine::instance().status();
        state.log(std::string("Iniciando Auto-Segmentación IA (") +
                  (ast.scene_model_present ? "ADE20K ONNX" : "Heurística offline") +
                  ", Regla R-03) sobre '" + target_group->name + "'...");
    }
    return started;
}

bool action_start_ai_model_download(AppState& state) {
    if (state.sfm_runner.is_running()) {
        state.log("Espera a que termine el cálculo en curso antes de descargar modelos IA.");
        return false;
    }
    const bool started = state.sfm_runner.start_ai_model_download();
    if (started) {
        state.log("Descargando modelos IA (ADE20K 150 clases + MobileSAM, licencias MIT/Apache-2.0)...");
    }
    return started;
}

bool action_start_extract_instance(AppState& state, const std::string& instance_id) {
    if (state.sfm_runner.is_running()) {
        state.log("Ya hay un cálculo en curso. Pulsa 'Cancelar' para detenerlo.");
        return false;
    }
    if (instance_id.empty()) {
        state.log("Selecciona un #InstanceId del catálogo para extraer su sub-malla.");
        return false;
    }
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group) {
        state.log("Selecciona un grupo atómico antes de extraer una sub-malla #ID.");
        return false;
    }
    observe::sfm::MeshReconstructOptions opts;
    opts.grid_resolution = std::clamp(state.mesh_grid_resolution, 64, 160);
    opts.taubin_iterations = std::clamp(state.mesh_taubin_iterations, 0, 16);
    opts.reestimate_coherent_normals = state.mesh_clean_normals_and_shards;
    opts.filter_outliers = state.mesh_clean_normals_and_shards;
    opts.remove_small_components = state.mesh_clean_normals_and_shards;
    state.sfm_job_project_id = state.project.id;
    const bool started = state.sfm_runner.start_instance_submesh(
        state.project, target_group->id, instance_id, opts);
    if (started) {
        state.log("Extrayendo sub-malla independiente para #" + instance_id + " en '" + target_group->name + "'...");
    }
    return started;
}

void action_export_point_cloud(AppState& state) {
    Group* target_group = resolve_editable_atomic_group(state);
    if (!target_group || target_group->environment.points.empty()) {
        state.log("No hay puntos 3D en el grupo activo para exportar.");
        return;
    }
    std::unordered_set<std::string> hidden_islands;
    for (const auto& isl : target_group->environment.islands) {
        if (!isl.visible) hidden_islands.insert(isl.id);
    }
    std::vector<EnvironmentPoint> pts;
    pts.reserve(target_group->environment.points.size());
    for (const auto& pt : target_group->environment.points) {
        if (!pt.island_id.empty() && hidden_islands.count(pt.island_id)) continue;
        if (state.model_only_filter) {
            if (!state.project.effective_policy(target_group->id, pt.semantic_class).include_in_mesh) continue;
        }
        pts.push_back(pt);
    }
    if (pts.empty()) {
        state.log("No hay puntos visibles para exportar.");
        return;
    }
    const std::string def_name = sanitize_filename_component(target_group->name) + "_nube.ply";
    auto picked = save_point_cloud_ply_dialog(def_name);
    if (!picked) return;

    std::string err;
    if (observe::sfm::export_point_cloud_ply(pts, *picked, &err)) {
        state.log("Nube exportada (" + std::to_string(pts.size()) + " pts): " + path_to_utf8(*picked));
    } else {
        state.log("Error al exportar nube PLY: " + err);
    }
}

void action_export_mesh(AppState& state, const ModelAsset* explicit_model = nullptr) {
    const ModelAsset* target = explicit_model;
    std::string group_name = "malla";
    if (!target) {
        Group* target_group = resolve_editable_atomic_group(state);
        if (target_group) {
            group_name = target_group->name;
            for (const auto& m : target_group->models) {
                if (!m.preview.vertices.empty() && !m.preview.indices.empty()) {
                    target = &m;
                    break;
                }
            }
        }
    } else {
        group_name = target->name;
    }
    if (!target || target->preview.vertices.empty() || target->preview.indices.empty()) {
        state.log("No hay ninguna malla 3D generada o importada para exportar. Pulsa 'Malla 3D' primero.");
        return;
    }

    const bool has_uv_tex = (!target->preview.uvs.empty() &&
                             target->preview.uvs.size() == target->preview.vertices.size() &&
                             !target->preview.texture_path.empty());
    const std::string def_name = sanitize_filename_component(group_name) + ".glb";
    auto picked = save_mesh_dialog(def_name);
    if (!picked) return;

    std::string ext = path_to_utf8(picked->extension());
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::string err;
    const std::filesystem::path tex_root = path_from_utf8(state.project.root_directory);
    bool ok = false;
    if (ext == ".glb") {
        ok = observe::sfm::export_mesh_glb(target->preview, *picked, &err, tex_root);
    } else if (ext == ".obj") {
        ok = observe::sfm::export_mesh_obj(target->preview, *picked, &err, tex_root);
    } else {
        ok = observe::sfm::export_mesh_ply(target->preview, *picked, &err);
    }
    if (ok) {
        const std::string extra = (ext == ".glb" && has_uv_tex) ? " + textura PNG embebida"
                                : (ext == ".obj" && has_uv_tex) ? " + .MTL + .PNG" : "";
        state.log("Malla 3D exportada (" + std::to_string(target->preview.indices.size() / 3) +
                  " tris" + extra + "): " + path_to_utf8(*picked));
    } else {
        state.log("Error al exportar malla 3D: " + err);
    }
}

void move_selected_object_3d(AppState& state,
                             const ResolvedGroupScene& scene,
                             const glm::dvec3& delta_pos,
                             double delta_yaw_deg,
                             double delta_pitch_deg) {
    if (state.selection_kind == SelectionKind::GuideObject && !state.selected_guide_id.empty()) {
        std::string grp_id;
        if (ProxyGuideObject* gd = find_guide_in_project(state.project, state.selected_guide_id, &grp_id)) {
            gd->transform.position += delta_pos;
            if (std::abs(delta_yaw_deg) > 1e-6) {
                const glm::dquat q_yaw = glm::angleAxis(glm::radians(delta_yaw_deg), glm::dvec3(0.0, 1.0, 0.0));
                gd->transform.rotation = glm::normalize(q_yaw * gd->transform.rotation);
            }
            if (std::abs(delta_pitch_deg) > 1e-6) {
                const glm::dvec3 r = glm::normalize(gd->transform.rotation * glm::dvec3(1.0, 0.0, 0.0));
                const glm::dquat q_pitch = glm::angleAxis(glm::radians(delta_pitch_deg), r);
                gd->transform.rotation = glm::normalize(q_pitch * gd->transform.rotation);
            }
            gd->provenance = Provenance::Manual;
            if (!grp_id.empty()) state.project.mark_dependents_dirty(grp_id);
        }
        return;
    }

    if (scene.cameras.empty()) return;
    const auto idx = std::min(state.selected_camera_idx, scene.cameras.size() - 1);
    const auto& selected = scene.cameras[idx];

    Photo* photo = state.project.find_photo(selected.photo_id);
    if (!photo || !photo->prior_pose.has_value()) return;

    CameraPose pose = *photo->prior_pose;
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
    state.project.mark_chunks_dirty_for_photo(selected.source_group_id, photo->id);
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
        const auto exe_dir = std::filesystem::weakly_canonical(path_from_utf8(argv[0]), ec).parent_path();
        if (!ec && !exe_dir.empty()) {
            log_path = exe_dir / "observe.log";
        }
    }
    init_logging(log_path);

    AppState state;
    bool smoke_test = false;
    bool ui_test = false;
    bool run_sfm_cli = false;
    bool rebuild_mvs_cli = false;
    std::filesystem::path project_to_load;
    std::filesystem::path run_folder_path;
    std::filesystem::path run_video_path;
    int run_video_frames = 240;
    std::filesystem::path run_folder_out;
    std::filesystem::path test_ai_image_path;
    std::string run_folder_quality = "high";
    int cli_tsdf_res = 0;
    int cli_atlas_sz = 0;
    int cli_max_views = 72;
    bool cli_use_roi = false;
    glm::dvec3 cli_roi_min{0.0};
    glm::dvec3 cli_roi_max{0.0};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke-test") {
            smoke_test = true;
        } else if (arg == "--test-ui") {
            ui_test = true;
        } else if (arg == "--run-sfm") {
            run_sfm_cli = true;
        } else if (arg == "--rebuild-mvs") {
            rebuild_mvs_cli = true;
        } else if (arg == "--project") {
            if (i + 1 >= argc) {
                std::cerr << "--project requires a file path argument\n";
                shutdown_logging();
                return 1;
            }
            project_to_load = path_from_utf8(argv[++i]);
        } else if (arg == "--run-folder") {
            if (i + 1 >= argc) {
                std::cerr << "--run-folder requires a directory path\n";
                shutdown_logging();
                return 1;
            }
            run_folder_path = path_from_utf8(argv[++i]);
        } else if (arg == "--run-video") {
            if (i + 1 >= argc) {
                std::cerr << "--run-video requires a video path\n";
                shutdown_logging();
                return 1;
            }
            run_video_path = path_from_utf8(argv[++i]);
        } else if (arg == "--frames") {
            if (i + 1 < argc) run_video_frames = std::clamp(std::atoi(argv[++i]), 8, 600);
        } else if (arg == "--out") {
            if (i + 1 < argc) run_folder_out = path_from_utf8(argv[++i]);
        } else if (arg == "--quality") {
            if (i + 1 < argc) run_folder_quality = argv[++i];
        } else if (arg == "--tsdf") {
            if (i + 1 < argc) cli_tsdf_res = std::clamp(std::atoi(argv[++i]), 64, 512);
        } else if (arg == "--atlas") {
            if (i + 1 < argc) cli_atlas_sz = std::clamp(std::atoi(argv[++i]), 512, 4096);
        } else if (arg == "--max-views") {
            if (i + 1 < argc) cli_max_views = std::clamp(std::atoi(argv[++i]), 0, 1000);
        } else if (arg == "--roi") {
            if (i + 1 < argc) {
                double v[6]{};
                if (std::sscanf(argv[++i], "%lf,%lf,%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6) {
                    cli_roi_min = glm::min(glm::dvec3(v[0], v[1], v[2]), glm::dvec3(v[3], v[4], v[5]));
                    cli_roi_max = glm::max(glm::dvec3(v[0], v[1], v[2]), glm::dvec3(v[3], v[4], v[5]));
                    cli_use_roi = true;
                }
            }
        } else if (arg == "--no-ai-depth") {
            state.mvs_enable_ai_depth_fill = false;
        } else if (arg == "--test-ai") {
            if (i + 1 < argc) test_ai_image_path = path_from_utf8(argv[++i]);
        }
    }

    if (!test_ai_image_path.empty()) {
        std::cout << "[AI-Test] " << AiVisionEngine::instance().inspect_loaded_models_report();
        Photo tmp_ph;
        tmp_ph.id = "test-ai-photo";
        tmp_ph.name = path_to_utf8(test_ai_image_path.filename());
        tmp_ph.file_path = path_to_utf8(test_ai_image_path);
        int pw = 0, ph = 0;
        if (probe_photo_dimensions(test_ai_image_path, pw, ph)) {
            tmp_ph.width = pw;
            tmp_ph.height = ph;
        }
        tmp_ph.ensure_bitmap_mask(512);
        const int mw = tmp_ph.bitmap_mask.width();
        const int mh = tmp_ph.bitmap_mask.height();
        std::vector<unsigned char> rgba;
        if (!decode_photo_rgba_for_mask(tmp_ph, test_ai_image_path.parent_path(), mw, mh, rgba)) {
            std::cerr << "[AI-Test ERROR] Could not decode image: " << path_to_utf8(test_ai_image_path) << "\n";
            shutdown_logging();
            return 1;
        }
        AiSegmentOptions seg_opts;
        const AiSceneSegmentResult sres = AiVisionEngine::instance().segment_scene_rgba(
            rgba.data(), mw, mh, mw, mh, seg_opts);
        const double tot = static_cast<double>(std::max(1, mw * mh));
        std::cout << "[AI-Test ADE20K] ok=" << (sres.ok ? "true" : "false")
                  << " neural=" << (sres.used_neural_model ? "true" : "false")
                  << " backend=" << sres.backend_name
                  << " time_ms=" << sres.elapsed_ms
                  << " | Person=" << (100.0 * sres.person_px / tot) << "%"
                  << " Vehicle=" << (100.0 * sres.vehicle_px / tot) << "%"
                  << " Sky=" << (100.0 * sres.sky_px / tot) << "%"
                  << " Tree=" << (100.0 * sres.tree_px / tot) << "%"
                  << " Ground=" << (100.0 * sres.ground_px / tot) << "%"
                  << " Reflective=" << (100.0 * sres.reflective_px / tot) << "%\n";

        std::vector<AiSamPointPrompt> pts = {{static_cast<float>(mw) * 0.5f, static_cast<float>(mh) * 0.5f, true}};
        const AiSamClickResult sam1 = AiVisionEngine::instance().segment_sam_points_rgba(
            tmp_ph.id, rgba.data(), mw, mh, mw, mh, pts);
        std::cout << "[AI-Test MobileSAM click1] ok=" << (sam1.ok ? "true" : "false")
                  << " backend=" << sam1.backend_name
                  << " time_ms=" << sam1.elapsed_ms
                  << " mask_px=" << sam1.pixel_indices.size()
                  << " iou=" << sam1.iou_score
                  << (sam1.error.empty() ? "" : (" err=" + sam1.error)) << "\n";
        // Second click on same photo verifies cached embedding speed (< 25 ms!)
        pts[0] = {static_cast<float>(mw) * 0.35f, static_cast<float>(mh) * 0.65f, true};
        const AiSamClickResult sam2 = AiVisionEngine::instance().segment_sam_points_rgba(
            tmp_ph.id, rgba.data(), mw, mh, mw, mh, pts);
        std::cout << "[AI-Test MobileSAM click2 cached] ok=" << (sam2.ok ? "true" : "false")
                  << " time_ms=" << sam2.elapsed_ms
                  << " mask_px=" << sam2.pixel_indices.size()
                  << " iou=" << sam2.iou_score << "\n";

        const AiDepthResult dres = AiVisionEngine::instance().estimate_depth_rgba(
            rgba.data(), mw, mh, mw, mh);
        double top_sum = 0.0, bot_sum = 0.0;
        std::size_t top_n = 0, bot_n = 0;
        if (dres.ok && dres.rel_inv_depth.size() == static_cast<std::size_t>(mw) * static_cast<std::size_t>(mh)) {
            for (int y = 0; y < mh / 4; ++y) {
                for (int x = 0; x < mw; ++x) {
                    top_sum += dres.rel_inv_depth[static_cast<std::size_t>(y) * static_cast<std::size_t>(mw) + static_cast<std::size_t>(x)];
                    ++top_n;
                }
            }
            for (int y = (mh * 3) / 4; y < mh; ++y) {
                for (int x = 0; x < mw; ++x) {
                    bot_sum += dres.rel_inv_depth[static_cast<std::size_t>(y) * static_cast<std::size_t>(mw) + static_cast<std::size_t>(x)];
                    ++bot_n;
                }
            }
        }
        std::cout << "[AI-Test DepthAnythingV2-Small] ok=" << (dres.ok ? "true" : "false")
                  << " backend=" << dres.backend_name
                  << " time_ms=" << dres.elapsed_ms
                  << " range=[" << dres.min_val << ", " << dres.max_val << "]"
                  << " top_mean=" << (top_n ? top_sum / static_cast<double>(top_n) : 0.0)
                  << " bot_mean=" << (bot_n ? bot_sum / static_cast<double>(bot_n) : 0.0)
                  << (dres.error.empty() ? "" : (" err=" + dres.error)) << "\n";
        shutdown_logging();
        return (sres.ok && sam1.ok && sam2.ok && dres.ok) ? 0 : 1;
    }

    if (!run_video_path.empty()) {
        const auto t_v0 = std::chrono::steady_clock::now();
        const auto meta = probe_video_metadata(run_video_path);
        std::cout << "[Video CLI] Probe: ok=" << (meta.ok ? "true" : "false")
                  << " " << meta.width << "x" << meta.height
                  << " dur=" << meta.duration_seconds << "s fps=" << meta.approx_fps << "\n";
        const std::filesystem::path out_dir = run_video_path.parent_path() /
            ("video_frames_" + sanitize_filename_component(path_to_utf8(run_video_path.stem())) +
             "_" + std::to_string(run_video_frames) + "f");
        VideoImportOptions vopts;
        vopts.target_frames = run_video_frames;
        vopts.fast_seek = true;
        vopts.burst_frames = 8;
        const auto vres = extract_sharp_frames_from_video(run_video_path, out_dir, vopts);
        const double v_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_v0).count();
        if (!vres.ok || vres.extracted_files.size() < 2) {
            std::cerr << "[Video CLI ERROR] " << vres.error << "\n";
            shutdown_logging();
            return 1;
        }
        std::cout << "[Video CLI] Extracted " << vres.extracted_files.size() << " sharp frames ("
                  << vres.video_width << "x" << vres.video_height
                  << ", avg sharpness " << static_cast<int>(vres.avg_sharpness)
                  << ", " << (vres.used_hardware_decode ? "HW" : "SW")
                  << (vres.used_fast_seek ? "+Seek" : "+Seq")
                  << ", scanned " << vres.total_frames_scanned << " frames) in " << v_sec << "s -> "
                  << path_to_utf8(out_dir) << "\n";
        run_folder_path = out_dir;
    }

    if (!run_folder_path.empty()) {
        std::vector<std::filesystem::path> files;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(run_folder_path, ec)) {
            if (ec || !entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        if (files.size() < 2) {
            std::cerr << "[CLI] Need at least 2 images in " << path_to_utf8(run_folder_path) << "\n";
            shutdown_logging();
            return 1;
        }
        state.project = Project{};
        state.project.id = "proj-" + sanitize_filename_component(path_to_utf8(run_folder_path.filename()));
        state.project.name = path_to_utf8(run_folder_path.filename());
        state.project.root_directory = path_to_utf8(run_folder_path.parent_path());
        Group g;
        g.id = "grp-01";
        g.name = "Grupo 1";
        g.kind = GroupKind::Atomic;
        g.folder_path = path_to_utf8(run_folder_path);
        state.project.groups.push_back(std::move(g));
        state.active_group_idx = 0;
        import_photo_files_into_group(state, &state.project.groups[0], files);

        observe::sfm::SfmOptions sfm_opts;
        const auto sfm_res = observe::sfm::SfmEngine::reconstruct_group(
            state.project, "grp-01", path_from_utf8(state.project.root_directory), sfm_opts);
        for (const auto& l : sfm_res.logs) std::cout << "[SfM] " << l << "\n";
        if (!sfm_res.success) {
            std::cerr << "[SfM ERROR] " << sfm_res.error << "\n";
            shutdown_logging();
            return 1;
        }
        observe::sfm::apply_sfm_result_to_project(state.project, "grp-01", sfm_res, false);

        observe::sfm::MvsDenseOptions mvs_opts;
        mvs_opts.enable_ai_depth_fill = state.mvs_enable_ai_depth_fill;
        mvs_opts.max_reference_views = cli_use_roi ? 0 : cli_max_views;
        if (mvs_opts.enable_ai_depth_fill) {
            const AiVisionStatus ai_st = AiVisionEngine::instance().status();
            if (ai_st.onnx_compiled && ai_st.depth_model_present) {
                static_assert(sizeof(glm::vec3) == 3u * sizeof(float), "glm::vec3 must be 3 packed floats");
                mvs_opts.mono_depth_cb = [](const std::string& /*photo_id*/,
                                            const glm::vec3* rgb01,
                                            int w,
                                            int h,
                                            std::vector<float>& out_rel_inv_depth) -> bool {
                    if (!rgb01 || w <= 2 || h <= 2) return false;
                    AiDepthResult dres = AiVisionEngine::instance().estimate_depth_rgb_f32(
                        reinterpret_cast<const float*>(rgb01), w, h, w, h);
                    if (!dres.ok || dres.rel_inv_depth.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) {
                        return false;
                    }
                    out_rel_inv_depth = std::move(dres.rel_inv_depth);
                    return true;
                };
            }
        }
        if (run_folder_quality == "fast") {
            mvs_opts.max_image_dim = 480; mvs_opts.max_output_points = 200000; mvs_opts.iterations = 3;
        } else if (run_folder_quality == "ultra") {
            mvs_opts.max_image_dim = 960; mvs_opts.max_output_points = 1000000; mvs_opts.iterations = 4;
        } else if (run_folder_quality == "studio") {
            mvs_opts.max_image_dim = 1440; mvs_opts.max_output_points = 2000000; mvs_opts.iterations = 4;
        } else {
            mvs_opts.max_image_dim = 640; mvs_opts.max_output_points = 500000; mvs_opts.iterations = 3;
        }
        if (cli_use_roi) {
            mvs_opts.use_roi_box = true;
            mvs_opts.roi_min = cli_roi_min;
            mvs_opts.roi_max = cli_roi_max;
            mvs_opts.max_image_dim = std::max(mvs_opts.max_image_dim, (run_folder_quality == "ultra" || run_folder_quality == "studio") ? 1920 : 1280);
        }
        const auto mvs_res = observe::sfm::MvsDenseEngine::reconstruct_dense_group(
            state.project, "grp-01", path_from_utf8(state.project.root_directory), mvs_opts);
        for (const auto& l : mvs_res.logs) std::cout << "[MVS] " << l << "\n";
        if (mvs_res.success) {
            observe::sfm::apply_mvs_dense_to_project(state.project, "grp-01", mvs_res);
        }

        observe::sfm::MeshReconstructOptions mesh_opts;
        mesh_opts.grid_resolution = (cli_tsdf_res > 0) ? cli_tsdf_res
            : (run_folder_quality == "studio" ? 384 : (run_folder_quality == "ultra" ? 304 : 224));
        mesh_opts.taubin_iterations = 8;
        if (cli_use_roi) {
            mesh_opts.use_roi_box = true;
            mesh_opts.roi_min = cli_roi_min;
            mesh_opts.roi_max = cli_roi_max;
        }
        const auto mesh_res = observe::sfm::MeshReconstructor::reconstruct_group_mesh(state.project, "grp-01", mesh_opts);
        for (const auto& l : mesh_res.logs) std::cout << "[Mesh] " << l << "\n";
        if (mesh_res.success) {
            observe::sfm::apply_mesh_result_to_project(state.project, "grp-01", mesh_res);
        }

        const std::filesystem::path out_proj = run_folder_out.empty()
            ? (run_folder_path.parent_path() / (state.project.id + ".observe.json"))
            : run_folder_out;
        const std::filesystem::path abs_out_dir = std::filesystem::weakly_canonical(out_proj.parent_path(), ec);
        state.project.root_directory = path_to_utf8(abs_out_dir);
        for (auto& ph : state.project.photos) {
            std::error_code rec;
            const auto abs_ph = std::filesystem::weakly_canonical(path_from_utf8(ph.file_path), rec);
            if (!rec && std::filesystem::exists(abs_ph, rec)) {
                const auto rel_ph = std::filesystem::relative(abs_ph, abs_out_dir, rec);
                if (!rec && !rel_ph.empty() && rel_ph.native()[0] != '.') {
                    ph.file_path = path_to_utf8(rel_ph);
                } else {
                    ph.file_path = path_to_utf8(abs_ph);
                }
            }
        }

        bool textured_ok = false;
        if (mesh_res.success) {
            observe::sfm::TextureBakeOptions tex_opts;
            tex_opts.atlas_size = (cli_atlas_sz > 0) ? cli_atlas_sz
                : ((run_folder_quality == "ultra" || run_folder_quality == "studio") ? 4096 : 2048);
            const std::filesystem::path out_png = out_proj.parent_path() /
                (sanitize_filename_component(path_to_utf8(out_proj.stem())) + "_albedo.png");
            const auto tex_res = observe::sfm::MeshTextureBaker::bake_group_mesh_texture(
                state.project, "grp-01", out_proj.parent_path(), out_png, tex_opts);
            for (const auto& l : tex_res.logs) std::cout << "[Texture] " << l << "\n";
            if (tex_res.success) {
                observe::sfm::apply_texture_bake_to_project(state.project, "grp-01", tex_res);
                textured_ok = true;
            }
        }

        std::string serr;
        if (save_project_file(state.project, out_proj, &serr)) {
            std::cout << "[CLI] Saved project: " << path_to_utf8(out_proj) << "\n";
        } else {
            std::cerr << "[CLI ERROR] Save failed: " << serr << "\n";
        }
        if (mesh_res.success && !state.project.groups.empty() && !state.project.groups[0].models.empty()) {
            const auto& final_preview = state.project.groups[0].models.back().preview;
            auto out_glb = out_proj;
            out_glb.replace_extension(".glb");
            std::string perr;
            if (observe::sfm::export_mesh_glb(final_preview, out_glb, &perr, out_proj.parent_path())) {
                std::cout << "[CLI] Exported GLB" << (textured_ok ? " (embedded PNG)" : "")
                          << ": " << path_to_utf8(out_glb) << "\n";
            }
            auto out_obj = out_proj;
            out_obj.replace_extension(".obj");
            if (observe::sfm::export_mesh_obj(final_preview, out_obj, &perr, out_proj.parent_path())) {
                std::cout << "[CLI] Exported OBJ" << (textured_ok ? " (+MTL+PNG)" : "")
                          << ": " << path_to_utf8(out_obj) << "\n";
            }
            auto out_ply = out_proj;
            out_ply.replace_extension(".ply");
            if (observe::sfm::export_mesh_ply(final_preview, out_ply, &perr)) {
                std::cout << "[CLI] Exported PLY: " << path_to_utf8(out_ply) << "\n";
            }
        }
        shutdown_logging();
        return 0;
    }

    if (!project_to_load.empty()) {
        std::string err;
        if (auto loaded = load_project_file(project_to_load, &err)) {
            state.project = std::move(*loaded);
            state.current_project_path = project_to_load;
            state.project.root_directory = path_to_utf8(project_to_load.parent_path());
            state.active_group_idx = first_visible_group_index(state.project);
            apply_loaded_project_view_defaults(state);
            state.log("Proyecto cargado desde CLI: " + path_to_utf8(project_to_load));
        } else {
            std::cerr << "Failed to load project: " << err << "\n";
            shutdown_logging();
            return 1;
        }
    } else {
        state.project = create_demo_project();
        state.active_group_idx = first_visible_group_index(state.project);
        state.log("Demo cargada: Plaza del Reloj (grupos Plaza Norte y Plaza Sur).");
    }
    mark_project_saved_baseline(state);

    if (smoke_test) {
        const int rc = run_headless_smoke_test(state.project);
        shutdown_logging();
        return rc;
    }

    if (rebuild_mvs_cli) {
        if (state.project.groups.empty()) {
            std::cerr << "[MVS CLI] No groups in loaded project.\n";
            shutdown_logging();
            return 1;
        }
        const std::string gid = state.project.groups[state.active_group_idx].id;
        observe::sfm::MvsDenseOptions mvs_opts;
        mvs_opts.enable_ai_depth_fill = state.mvs_enable_ai_depth_fill;
        mvs_opts.max_reference_views = cli_use_roi ? 0 : cli_max_views;
        if (mvs_opts.enable_ai_depth_fill) {
            const AiVisionStatus ai_st = AiVisionEngine::instance().status();
            if (ai_st.onnx_compiled && ai_st.depth_model_present) {
                static_assert(sizeof(glm::vec3) == 3u * sizeof(float), "glm::vec3 must be 3 packed floats");
                mvs_opts.mono_depth_cb = [](const std::string& /*photo_id*/,
                                            const glm::vec3* rgb01,
                                            int w,
                                            int h,
                                            std::vector<float>& out_rel_inv_depth) -> bool {
                    if (!rgb01 || w <= 2 || h <= 2) return false;
                    AiDepthResult dres = AiVisionEngine::instance().estimate_depth_rgb_f32(
                        reinterpret_cast<const float*>(rgb01), w, h, w, h);
                    if (!dres.ok || dres.rel_inv_depth.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) {
                        return false;
                    }
                    out_rel_inv_depth = std::move(dres.rel_inv_depth);
                    return true;
                };
            }
        }
        if (run_folder_quality == "fast") {
            mvs_opts.max_image_dim = 480; mvs_opts.max_output_points = 200000; mvs_opts.iterations = 3;
        } else if (run_folder_quality == "ultra") {
            mvs_opts.max_image_dim = 960; mvs_opts.max_output_points = 1000000; mvs_opts.iterations = 4;
        } else if (run_folder_quality == "studio") {
            mvs_opts.max_image_dim = 1440; mvs_opts.max_output_points = 2000000; mvs_opts.iterations = 4;
        } else {
            mvs_opts.max_image_dim = 640; mvs_opts.max_output_points = 500000; mvs_opts.iterations = 3;
        }
        if (cli_use_roi) {
            mvs_opts.use_roi_box = true;
            mvs_opts.roi_min = cli_roi_min;
            mvs_opts.roi_max = cli_roi_max;
            mvs_opts.max_image_dim = std::max(mvs_opts.max_image_dim, (run_folder_quality == "ultra" || run_folder_quality == "studio") ? 1920 : 1280);
        }
        const auto mvs_res = observe::sfm::MvsDenseEngine::reconstruct_dense_group(
            state.project, gid, path_from_utf8(state.project.root_directory), mvs_opts);
        for (const auto& l : mvs_res.logs) std::cout << "[MVS] " << l << "\n";
        if (!mvs_res.success) {
            std::cerr << "[MVS ERROR] " << mvs_res.error << "\n";
            shutdown_logging();
            return 1;
        }
        observe::sfm::apply_mvs_dense_to_project(state.project, gid, mvs_res);

        observe::sfm::MeshReconstructOptions mesh_opts;
        mesh_opts.grid_resolution = (cli_tsdf_res > 0) ? cli_tsdf_res
            : (run_folder_quality == "studio" ? 384 : (run_folder_quality == "ultra" ? 304 : 224));
        mesh_opts.taubin_iterations = 8;
        if (cli_use_roi) {
            mesh_opts.use_roi_box = true;
            mesh_opts.roi_min = cli_roi_min;
            mesh_opts.roi_max = cli_roi_max;
        }
        const auto mesh_res = observe::sfm::MeshReconstructor::reconstruct_group_mesh(state.project, gid, mesh_opts);
        for (const auto& l : mesh_res.logs) std::cout << "[Mesh] " << l << "\n";
        if (mesh_res.success) {
            observe::sfm::apply_mesh_result_to_project(state.project, gid, mesh_res);
        }

        const std::filesystem::path out_proj = run_folder_out.empty() ? project_to_load : run_folder_out;
        bool textured_ok = false;
        if (mesh_res.success) {
            observe::sfm::TextureBakeOptions tex_opts;
            tex_opts.atlas_size = (cli_atlas_sz > 0) ? cli_atlas_sz
                : ((run_folder_quality == "ultra" || run_folder_quality == "studio") ? 4096 : 2048);
            const std::filesystem::path out_png = out_proj.parent_path() /
                (sanitize_filename_component(path_to_utf8(out_proj.stem())) + "_albedo.png");
            const auto tex_res = observe::sfm::MeshTextureBaker::bake_group_mesh_texture(
                state.project, gid, out_proj.parent_path(), out_png, tex_opts);
            for (const auto& l : tex_res.logs) std::cout << "[Texture] " << l << "\n";
            if (tex_res.success) {
                observe::sfm::apply_texture_bake_to_project(state.project, gid, tex_res);
                textured_ok = true;
            }
        }

        std::string serr;
        if (save_project_file(state.project, out_proj, &serr)) {
            std::cout << "[CLI] Saved project: " << path_to_utf8(out_proj) << "\n";
        } else {
            std::cerr << "[CLI ERROR] Save failed: " << serr << "\n";
        }
        if (mesh_res.success && !state.project.groups[state.active_group_idx].models.empty()) {
            const auto& final_preview = state.project.groups[state.active_group_idx].models.back().preview;
            auto out_glb = out_proj;
            out_glb.replace_extension(".glb");
            std::string perr;
            if (observe::sfm::export_mesh_glb(final_preview, out_glb, &perr, out_proj.parent_path())) {
                std::cout << "[CLI] Exported GLB" << (textured_ok ? " (embedded PNG)" : "")
                          << ": " << path_to_utf8(out_glb) << "\n";
            }
        }
        shutdown_logging();
        return 0;
    }

    if (run_sfm_cli) {
        if (state.project.groups.empty()) {
            std::cerr << "[SfM CLI] No groups in project.\n";
            shutdown_logging();
            return 1;
        }
        const std::string gid = state.project.groups[state.active_group_idx].id;
        observe::sfm::SfmOptions opts;
        const auto res = observe::sfm::SfmEngine::reconstruct_group(
            state.project, gid, path_from_utf8(state.project.root_directory), opts);
        for (const auto& l : res.logs) {
            std::cout << "[SfM] " << l << "\n";
        }
        if (!res.success) {
            std::cerr << "[SfM ERROR] " << res.error << "\n";
        }
        shutdown_logging();
        return res.success ? 0 : 1;
    }

    {
        ObservePataskBridge::ActionCallbacks cbs;
        cbs.project_new = [&](const std::string& project_name, const std::string& group_name) -> bool {
            if (state.sfm_runner.is_running()) return false;
            state.sfm_job_project_id.clear();
            state.project = Project{};
            state.project.id = "proj-" + sanitize_filename_component(project_name);
            state.project.name = project_name;
            Group g;
            g.id = "grp-01";
            g.name = group_name.empty() ? "Grupo 1" : group_name;
            g.kind = GroupKind::Atomic;
            state.project.groups.push_back(std::move(g));
            state.current_project_path.clear();
            state.active_group_idx = 0;
            state.selected_camera_idx = 0;
            state.selected_guide_id.clear();
            state.selected_island_id.clear();
            state.tex_cache.clear();
            state.log("[PaTask] Nuevo proyecto creado: " + project_name);
            return true;
        };
        cbs.import_folder = [&](const std::string& folder_path) -> int {
            Group* target_group = resolve_editable_atomic_group(state);
            if (!target_group) return 0;
            const std::filesystem::path folder = path_from_utf8(folder_path);
            std::vector<std::filesystem::path> files;
            std::error_code ec;
            for (const auto& entry : std::filesystem::directory_iterator(folder, ec)) {
                if (ec || !entry.is_regular_file()) continue;
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tga") {
                    files.push_back(entry.path());
                }
            }
            std::sort(files.begin(), files.end());
            if (files.empty()) return 0;
            target_group->folder_path = folder_path;
            import_photo_files_into_group(state, target_group, files);
            return static_cast<int>(files.size());
        };
        cbs.run_sfm = [&](bool additive) -> bool {
            return action_start_sfm(state, additive);
        };
        cbs.run_mvs = [&](int quality_preset) -> bool {
            state.mvs_quality_preset = std::clamp(quality_preset, 0, 3);
            return action_start_dense_mvs(state);
        };
        cbs.run_mesh = [&](int grid_resolution, int taubin_iterations) -> bool {
            state.mesh_grid_resolution = std::clamp(grid_resolution, 64, 384);
            state.mesh_taubin_iterations = std::clamp(taubin_iterations, 0, 16);
            return action_start_mesh_reconstruct(state);
        };
        cbs.run_texture = [&](int atlas_size) -> bool {
            state.texture_atlas_preset = (atlas_size <= 1024) ? 0 : (atlas_size >= 4096 ? 2 : 1);
            return action_start_texture_bake(state);
        };
        cbs.decimate_mesh = [&](int target_triangles) -> bool {
            state.mesh_qem_target_tris = std::clamp(target_triangles, 500, 250000);
            return action_decimate_active_mesh(state, state.mesh_qem_target_tris);
        };
        cbs.auto_segment_group = [&](bool vehicles_as_intermittent) -> bool {
            state.layer_editor.ai_seg_opts.vehicles_as_intermittent = vehicles_as_intermittent;
            return action_start_ai_segment_group(state);
        };
        cbs.extract_instance = [&](const std::string& instance_id) -> bool {
            return action_start_extract_instance(state, instance_id);
        };
        cbs.export_mesh = [&](const std::string& out_path) -> bool {
            Group* target_group = resolve_editable_atomic_group(state);
            if (!target_group || target_group->models.empty()) return false;
            const ModelAsset& mdl = target_group->models.back();
            if (mdl.preview.vertices.empty() || mdl.preview.indices.empty()) return false;
            const std::filesystem::path p = path_from_utf8(out_path);
            std::string ext = p.extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            std::string err;
            const auto tex_root = path_from_utf8(state.project.root_directory);
            const bool ok = (ext == ".glb")
                ? observe::sfm::export_mesh_glb(mdl.preview, p, &err, tex_root)
                : (ext == ".obj")
                    ? observe::sfm::export_mesh_obj(mdl.preview, p, &err, tex_root)
                    : observe::sfm::export_mesh_ply(mdl.preview, p, &err);
            state.log(ok ? ("[PaTask] Malla exportada: " + out_path) : ("[PaTask ERROR] " + err));
            return ok;
        };
        state.patask_bridge.set_action_callbacks(std::move(cbs));
    }
    if (!ui_test) {
        state.patask_bridge.start();
    }
    state.tex_cache.enqueue_background_analysis(state.project.photos, path_from_utf8(state.project.root_directory));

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
        "Observe 1.6 — Fotogrametría Studio (Planar Prior ACMP + 1-Clic + Vistas Orto + Vista Cámara)",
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
    // Apply refined desktop studio theme & load persisted user palette prefs (%APPDATA%\Observe\ui_prefs.json)
    load_studio_fonts(state.theme.fonts);
    load_studio_theme_prefs(state.theme);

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
        // Apply background-computed sharpness scores, SfM results & incoming PaTask remote commands cleanly on main thread
        state.tex_cache.drain_completed_sharpness(state.project);
        if (auto sfm_res = state.sfm_runner.take_finished_result()) {
            if (!state.sfm_job_project_id.empty() && state.sfm_job_project_id == state.project.id) {
                for (const auto& l : sfm_res->logs) {
                    state.log("[SfM] " + l);
                }
                if (sfm_res->success) {
                    observe::sfm::apply_sfm_result_to_project(state.project, sfm_res->group_id, *sfm_res, false);
                    state.show_computed = true;
                    state.show_point_cloud = true;
                    state.selected_island_id.clear();
                    if (!sfm_res->islands.empty()) {
                        state.stitch_island_a_id = sfm_res->islands[0].id;
                        if (sfm_res->islands.size() >= 2) {
                            state.stitch_island_b_id = sfm_res->islands[1].id;
                            state.focus_islands_tab = true;
                        } else {
                            state.stitch_island_b_id.clear();
                        }
                    }
                    auto_frame_camera_to_sfm(state, *sfm_res);
                    state.log(sfm_res->summary);
                } else if (sfm_res->cancelled) {
                    state.log(sfm_res->summary.empty() ? "SfM cancelado por el usuario." : sfm_res->summary);
                } else {
                    state.log("[SfM ERROR] " + sfm_res->error);
                    state.bottom_tab = 1;
                }
            }
            state.sfm_job_project_id.clear();
        }
        if (auto mvs_res = state.sfm_runner.take_finished_mvs_result()) {
            if (!state.sfm_job_project_id.empty() && state.sfm_job_project_id == state.project.id) {
                for (const auto& l : mvs_res->logs) {
                    state.log("[MVS] " + l);
                }
                if (mvs_res->success) {
                    observe::sfm::apply_mvs_dense_to_project(state.project, mvs_res->group_id, *mvs_res);
                    state.show_point_cloud = true;
                    state.log(mvs_res->summary);
                } else if (mvs_res->cancelled) {
                    state.log(mvs_res->summary.empty() ? "MVS Denso cancelado por el usuario." : mvs_res->summary);
                } else {
                    state.log("[MVS ERROR] " + mvs_res->error);
                    state.bottom_tab = 1;
                }
            }
            state.sfm_job_project_id.clear();
        }
        if (auto mesh_res = state.sfm_runner.take_finished_mesh_result()) {
            if (!state.sfm_job_project_id.empty() && state.sfm_job_project_id == state.project.id) {
                for (const auto& l : mesh_res->logs) {
                    state.log("[Malla] " + l);
                }
                if (mesh_res->success) {
                    observe::sfm::apply_mesh_result_to_project(state.project, mesh_res->group_id, *mesh_res);
                    state.show_models_solid = true;
                    state.show_models_wireframe = false; // Show clean smooth-shaded surface by default
                    state.show_point_cloud = false;      // Hide dots overlay so the solid mesh is immediately crisp (toggle 'Puntos' anytime)
                    state.log(mesh_res->summary);
                } else if (mesh_res->cancelled) {
                    state.log(mesh_res->summary.empty() ? "Generación de malla cancelada por el usuario." : mesh_res->summary);
                } else {
                    state.log("[Malla ERROR] " + mesh_res->error);
                    state.bottom_tab = 1;
                }
            }
            state.sfm_job_project_id.clear();
        }
        if (auto stitch_res = state.sfm_runner.take_finished_stitch_result()) {
            if (!state.sfm_job_project_id.empty() && state.sfm_job_project_id == state.project.id) {
                if (stitch_res->stitch.success) {
                    observe::sfm::transform_sfm_island(state.project, stitch_res->group_id, stitch_res->island_b_id,
                                                       stitch_res->stitch.scale, stitch_res->stitch.R, stitch_res->stitch.t);
                    (void)observe::sfm::merge_sfm_islands_in_place(state.project, stitch_res->group_id,
                                                                   stitch_res->island_a_id, stitch_res->island_b_id);
                    state.selected_island_id = stitch_res->island_a_id;
                    state.show_point_cloud = true;
                    state.log("[Islas] " + stitch_res->stitch.summary + " Pulsa 'Malla 3D' para unir la superficie.");
                } else {
                    state.log("[Islas] " + stitch_res->stitch.error);
                    state.bottom_tab = 1;
                }
            }
            state.sfm_job_project_id.clear();
        }
        if (auto tex_res = state.sfm_runner.take_finished_texture_result()) {
            if (!state.sfm_job_project_id.empty() && state.sfm_job_project_id == state.project.id) {
                for (const auto& l : tex_res->logs) {
                    state.log("[Textura] " + l);
                }
                if (tex_res->success) {
                    observe::sfm::apply_texture_bake_to_project(state.project, tex_res->group_id, *tex_res);
                    state.tex_cache.invalidate_mesh_texture(tex_res->textured_mesh.texture_path);
                    state.show_models_solid = true;
                    state.show_mesh_texture = true;
                    state.show_models_wireframe = false;
                    state.show_point_cloud = false;
                    state.log(tex_res->summary);
                } else if (tex_res->cancelled) {
                    state.log(tex_res->summary.empty() ? "Texturizado UV cancelado por el usuario." : tex_res->summary);
                } else {
                    state.log("[Textura ERROR] " + tex_res->error);
                    state.bottom_tab = 1;
                }
            }
            state.sfm_job_project_id.clear();
        }
        if (auto ai_res = state.sfm_runner.take_finished_ai_segment_result()) {
            if (!state.sfm_job_project_id.empty() && state.sfm_job_project_id == state.project.id) {
                if (!ai_res->updates.empty()) {
                    push_project_undo(state, "Auto-Segmentación IA Grupo");
                    for (const auto& upd : ai_res->updates) {
                        if (Photo* ph = state.project.find_photo(upd.photo_id)) {
                            if (!upd.layer_bits.empty()) {
                                ph->bitmap_mask.load_bit_tensor(
                                    upd.width, upd.height, upd.layer_bits.data(),
                                    upd.instance_bits.empty() ? nullptr : upd.instance_bits.data(),
                                    upd.instance_palette);
                            } else {
                                ph->bitmap_mask.load_class_buffer(upd.width, upd.height, upd.class_map.data());
                            }
                            ph->class_mask_file_path = upd.saved_mask_rel_path;
                            ph->mask_dirty = false;
                            if (ph->mask_review_state == MaskReviewState::Untouched) {
                                ph->mask_review_state = MaskReviewState::InProgress;
                            }
                            ph->sync_mask_summary();
                        }
                    }
                    state.layer_editor.cached_photo_id.clear(); // Force 2D overlay refresh
                    state.project.mark_dependents_dirty(ai_res->group_id);
                }
                if (ai_res->success) {
                    state.log(ai_res->summary);
                } else if (ai_res->cancelled) {
                    state.log("Auto-Segmentación IA cancelada (" + std::to_string(ai_res->photos_updated) + " fotos guardadas).");
                } else {
                    state.log("[IA ERROR] " + ai_res->error);
                    state.bottom_tab = 1;
                }
            }
            state.sfm_job_project_id.clear();
        }
        if (auto dl_res = state.sfm_runner.take_finished_ai_download_result()) {
            if (dl_res->success) {
                state.log("[IA] " + dl_res->summary);
            } else {
                state.log("[IA Descarga] " + (dl_res->error.empty() ? std::string("Cancelado") : dl_res->error));
            }
        }
        if (auto vid_job = state.sfm_runner.take_finished_video_import_result()) {
            const auto& vres = vid_job->import_res;
            if (vres.ok && !vres.extracted_files.empty()) {
                Group* tg = state.project.find_group(vid_job->group_id);
                if (!tg) tg = resolve_editable_atomic_group(state);
                if (tg) {
                    push_project_undo(state, "Importar Vídeo");
                    if (vid_job->replace_existing_photos && !tg->photo_ids.empty()) {
                        std::unordered_set<std::string> doomed(tg->photo_ids.begin(), tg->photo_ids.end());
                        state.project.photos.erase(
                            std::remove_if(state.project.photos.begin(), state.project.photos.end(),
                                           [&](const Photo& p) { return doomed.count(p.id) > 0; }),
                            state.project.photos.end());
                        tg->photo_ids.clear();
                        tg->environment.points.clear();
                        tg->environment.islands.clear();
                        tg->environment.chunks.clear();
                        tg->models.clear();
                        state.selected_camera_idx = 0;
                        state.selected_island_id.clear();
                        state.layer_editor.cached_photo_id.clear();
                        state.layer_editor.active_photo_id.clear();
                        state.layer_editor.draft_polygon_uv.clear();
                        state.tex_cache.clear();
                    }
                    tg->folder_path = path_to_utf8(vid_job->output_dir);
                    import_photo_files_into_group(state, tg, vres.extracted_files);
                    state.log("[Vídeo] Extraídos " + std::to_string(vres.extracted_files.size()) +
                              " fotogramas nítidos (" + std::to_string(vres.video_width) + "x" +
                              std::to_string(vres.video_height) + ", nitidez media " +
                              std::to_string(static_cast<int>(vres.avg_sharpness)) + ", " +
                              (vres.used_hardware_decode ? "HW" : "SW") +
                              (vres.used_fast_seek ? "+Seek" : "+Seq") + ") de " +
                              std::to_string(vres.total_frames_scanned) + " leídos.");
                }
            } else if (vres.cancelled) {
                state.log("[Vídeo] Extracción cancelada.");
            } else {
                state.log("[Vídeo ERROR] " + vres.error);
            }
        }
        if (auto full_res = state.sfm_runner.take_finished_full_auto_result()) {
            if (!state.sfm_job_project_id.empty() && state.sfm_job_project_id == state.project.id) {
                push_project_undo(state, "Pipeline 1-Clic");
                if (full_res->ai_result && !full_res->ai_result->updates.empty()) {
                    for (const auto& upd : full_res->ai_result->updates) {
                        if (Photo* ph = state.project.find_photo(upd.photo_id)) {
                            if (!upd.layer_bits.empty()) {
                                ph->bitmap_mask.load_bit_tensor(
                                    upd.width, upd.height, upd.layer_bits.data(),
                                    upd.instance_bits.empty() ? nullptr : upd.instance_bits.data(),
                                    upd.instance_palette);
                            } else {
                                ph->bitmap_mask.load_class_buffer(upd.width, upd.height, upd.class_map.data());
                            }
                            ph->class_mask_file_path = upd.saved_mask_rel_path;
                            ph->mask_dirty = false;
                            if (ph->mask_review_state == MaskReviewState::Untouched) {
                                ph->mask_review_state = MaskReviewState::InProgress;
                            }
                            ph->sync_mask_summary();
                        }
                    }
                    state.layer_editor.cached_photo_id.clear();
                }
                if (full_res->sfm_result) {
                    for (const auto& l : full_res->sfm_result->logs) state.log("[SfM] " + l);
                    if (full_res->sfm_result->success) {
                        observe::sfm::apply_sfm_result_to_project(
                            state.project, full_res->group_id, *full_res->sfm_result, full_res->sfm_additive_used);
                        state.show_computed = true;
                        state.show_point_cloud = true;
                        state.selected_island_id.clear();
                        if (!full_res->sfm_result->islands.empty()) {
                            state.stitch_island_a_id = full_res->sfm_result->islands[0].id;
                            state.stitch_island_b_id = (full_res->sfm_result->islands.size() >= 2)
                                ? full_res->sfm_result->islands[1].id : "";
                        }
                        auto_frame_camera_to_sfm(state, *full_res->sfm_result);
                    }
                }
                if (full_res->mvs_result) {
                    for (const auto& l : full_res->mvs_result->logs) state.log("[MVS] " + l);
                    if (full_res->mvs_result->success) {
                        observe::sfm::apply_mvs_dense_to_project(state.project, full_res->group_id, *full_res->mvs_result);
                        state.show_point_cloud = true;
                    }
                }
                if (full_res->mesh_result) {
                    for (const auto& l : full_res->mesh_result->logs) state.log("[Malla] " + l);
                    if (full_res->mesh_result->success) {
                        observe::sfm::apply_mesh_result_to_project(state.project, full_res->group_id, *full_res->mesh_result);
                        state.show_models_solid = true;
                        state.show_models_wireframe = false;
                        state.show_point_cloud = false;
                    }
                }
                if (full_res->texture_result) {
                    for (const auto& l : full_res->texture_result->logs) state.log("[Textura] " + l);
                    if (full_res->texture_result->success) {
                        observe::sfm::apply_texture_bake_to_project(state.project, full_res->group_id, *full_res->texture_result);
                        state.tex_cache.invalidate_mesh_texture(full_res->texture_result->textured_mesh.texture_path);
                        state.show_models_solid = true;
                        state.show_mesh_texture = true;
                        state.show_models_wireframe = false;
                        state.show_point_cloud = false;
                    }
                }
                state.project.mark_dependents_dirty(full_res->group_id);
                state.log("[1-Clic] " + full_res->summary);
                if (!full_res->error.empty()) {
                    state.log("[1-Clic ERROR] " + full_res->error);
                    state.bottom_tab = 1;
                }
            }
            state.sfm_job_project_id.clear();
        }
        bool patask_mutated = false;
        state.patask_bridge.pump_main_thread_commands(
            state.project, state.active_group_idx, state.blur_threshold,
            [&](const std::string& m) { state.log(m); }, patask_mutated);
        if ((++state.telemetry_tick % 45 == 1) || patask_mutated) {
            state.patask_bridge.update_scene_telemetry(state.project, state.active_group_idx, state.blur_threshold);
        }

        if (ui_test) {
            if (frame_counter == 2) {
                state.log("[UI-Test] Switching to PhotoLayers2D on photo index 1");
                state.selected_camera_idx = 1;
                state.center_mode = CenterViewMode::PhotoLayers2D;
                state.layer_editor.draft_polygon_uv = {{0.1f, 0.1f}, {0.3f, 0.1f}};
            } else if (frame_counter == 4) {
                state.log("[UI-Test] Switching to photo index 2 in PhotoLayers2D (verifying draft clear)");
                state.selected_camera_idx = 2;
            } else if (frame_counter == 5) {
                state.log("[UI-Test] Creating 3 3D guides & deleting middle guide (aliasing regression check)");
                if (Group* tg = resolve_editable_atomic_group(state)) {
                    for (int gi = 0; gi < 3; ++gi) {
                        ProxyGuideObject gd;
                        gd.id = "ui-guide-" + std::to_string(gi);
                        gd.name = "Guia " + std::to_string(gi);
                        gd.instance_id = "inst-ui-" + std::to_string(gi);
                        gd.shape = static_cast<ProxyGuideShape>(gi % 3);
                        tg->environment.guide_objects.push_back(gd);
                    }
                    state.selected_guide_id = "ui-guide-1";
                    state.selection_kind = SelectionKind::GuideObject;
                    state.gizmo_mode = GizmoMode::Rotate;
                    // Delete middle guide safely using copied id
                    const std::string del_id = state.selected_guide_id;
                    auto& vec = tg->environment.guide_objects;
                    vec.erase(std::remove_if(vec.begin(), vec.end(),
                        [&](const ProxyGuideObject& item) { return item.id == del_id; }), vec.end());
                    state.selected_guide_id = "ui-guide-0";
                }
            } else if (frame_counter == 6) {
                state.log("[UI-Test] Simulating hot project reload (JSON roundtrip) + PaTask snapshot");
                (void)state.patask_bridge.snapshot();
                const std::string json = serialize_project_to_json(state.project);
                if (auto reloaded = deserialize_project_from_json(json)) {
                    state.project = std::move(*reloaded);
                    state.active_group_idx = first_visible_group_index(state.project);
                    state.selected_camera_idx = 0;
                    state.selected_guide_id.clear();
                    state.selection_kind = SelectionKind::PhotoCamera;
                    state.layer_editor.cached_photo_id.clear();
                    state.layer_editor.active_photo_id.clear();
                    state.tex_cache.clear();
                }
            } else if (frame_counter == 7) {
                state.log("[UI-Test] Switching back to Model3D + testing Crop Box & Undo/Redo");
                state.center_mode = CenterViewMode::Model3D;
                fit_crop_box_to_active_group(state);
                state.crop_box_enabled = true;
                push_project_undo(state, "UI-Test Snapshot");
                (void)action_undo_project(state);
                (void)action_redo_project(state);
                state.crop_box_enabled = false;
            } else if (frame_counter == 8) {
                state.log("[UI-Test] Testing Orthographic Planta/Alzado/Perfil + Camera View photo/3D toggle");
                apply_camera_view_preset(state, CameraViewPreset::TopPlanta);
                apply_camera_view_preset(state, CameraViewPreset::FrontAlzado);
                apply_camera_view_preset(state, CameraViewPreset::RightPerfil);
                if (!state.project.groups.empty()) {
                    std::string tmp_err;
                    if (auto tmp_sc = state.project.resolve_group_scene(state.project.groups[state.active_group_idx].id, &tmp_err)) {
                        (void)enter_camera_view(state, &*tmp_sc);
                        state.camera_view_photo_alpha = 0.5f;
                    }
                }
            } else if (frame_counter == 9) {
                exit_camera_view(state, true);
                apply_camera_view_preset(state, CameraViewPreset::Perspective);
            } else if (frame_counter >= 10) {
                state.log("[UI-Test] Completed 10 frames cleanly.");
                running = false;
            }
        }
        std::string resolve_err;
        std::optional<ResolvedGroupScene> resolved_opt;
        Photo* selected_photo = nullptr;
        std::string selected_photo_group_id;
        ProxyGuideObject* selected_guide = nullptr;
        std::string selected_guide_group_id;

        auto refresh_resolved_scene = [&]() {
            resolved_opt.reset();
            selected_photo = nullptr;
            selected_photo_group_id.clear();
            selected_guide = nullptr;
            selected_guide_group_id.clear();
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
                if (!state.selected_guide_id.empty()) {
                    selected_guide = find_guide_in_project(state.project, state.selected_guide_id, &selected_guide_group_id);
                    if (!selected_guide) {
                        state.selected_guide_id.clear();
                        if (state.selection_kind == SelectionKind::GuideObject) {
                            state.selection_kind = SelectionKind::PhotoCamera;
                        }
                    }
                }
            } else {
                state.active_group_idx = 0;
                state.selected_camera_idx = 0;
                state.selected_guide_id.clear();
                state.selection_kind = SelectionKind::PhotoCamera;
            }
        };

        refresh_resolved_scene();

        // ==================== SDL Events ====================
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            imgui_bridge.process_event(ev);

            if (ev.type == SDL_QUIT) {
                if (!ui_test && has_unsaved_changes(state)) {
                    state.open_confirm_exit_modal = true;
                } else {
                    running = false;
                }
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
                !io.WantCaptureMouse &&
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
            std::string cur_guide_grp;
            ProxyGuideObject* cur_sel_guide = find_guide_in_project(state.project, state.selected_guide_id, &cur_guide_grp);

            std::string cur_island_grp;
            SfmIsland* cur_sel_island = nullptr;
            if (!state.selected_island_id.empty() && !state.project.groups.empty()) {
                auto& ag = state.project.groups[state.active_group_idx % state.project.groups.size()];
                for (auto& isl : ag.environment.islands) {
                    if (isl.id == state.selected_island_id) {
                        cur_sel_island = &isl;
                        cur_island_grp = ag.id;
                        break;
                    }
                }
            }

            const bool editing_island = (state.selection_kind == SelectionKind::Island &&
                                         cur_sel_island != nullptr && cur_sel_island->visible);
            const bool editing_guide = (!editing_island && state.selection_kind == SelectionKind::GuideObject &&
                                        cur_sel_guide != nullptr && cur_sel_guide->visible && state.show_guides);
            const bool editing_photo = (!editing_island && !editing_guide && cur_sel_photo != nullptr &&
                                        cur_sel_photo->prior_pose.has_value() && state.show_priors);
            const GizmoMode effective_gizmo_mode =
                (state.gizmo_mode == GizmoMode::Scale && !editing_guide && !editing_island) ? GizmoMode::Translate : state.gizmo_mode;
            const glm::vec3 active_gizmo_origin = editing_island
                ? glm::vec3(0.5 * (cur_sel_island->bbox_min + cur_sel_island->bbox_max))
                : (editing_guide
                    ? glm::vec3(cur_sel_guide->transform.position)
                    : (editing_photo ? glm::vec3(cur_sel_photo->prior_pose->position) : glm::vec3(0.0f)));

            if (ev.type == SDL_MOUSEBUTTONDOWN && in_3d_rect) {
                const SDL_Keymod mods = SDL_GetModState();
                const bool shift_held = (mods & KMOD_SHIFT) != 0;
                const bool alt_held = (mods & KMOD_ALT) != 0;
                const float mx = static_cast<float>(ev.button.x);
                const float my = static_cast<float>(ev.button.y);

                // In Camera View, do not accidentally pick hidden gizmos/frustums; dragging detaches into free orbit.
                if (state.camera_view_active) {
                    if (ev.button.button == SDL_BUTTON_MIDDLE || (ev.button.button == SDL_BUTTON_LEFT && shift_held)) {
                        vp_pan_dragging = true;
                    } else if (ev.button.button == SDL_BUTTON_LEFT || ev.button.button == SDL_BUTTON_RIGHT) {
                        vp_orbit_dragging = true;
                    }
                    continue;
                }

                // Alt + Left-Drag smoothly rotates the selected photo, 3D guide, or SfM island with the mouse
                if (ev.button.button == SDL_BUTTON_LEFT && alt_held && (editing_photo || editing_guide || editing_island)) {
                    state.alt_rotate_dragging = true;
                    continue;
                }

                if (ev.button.button == SDL_BUTTON_LEFT && !shift_held && (editing_photo || editing_guide || editing_island)) {
                    int hit_axis = -1;
                    float hit_angle = 0.0f;
                    if (effective_gizmo_mode == GizmoMode::Rotate) {
                        hit_axis = hit_test_rotation_gizmo(
                            state.camera, center_3d_rect, active_gizmo_origin, gizmo_len * 0.92f, mx, my, &hit_angle);
                    } else {
                        hit_axis = hit_test_translation_gizmo(
                            state.camera, center_3d_rect, active_gizmo_origin, gizmo_len, mx, my);
                    }

                    if (hit_axis >= 0) {
                        const glm::vec3 dirs[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                        const Ray3D ray = state.camera.screen_to_ray(mx, my, center_3d_rect);
                        state.gizmo_active_axis = hit_axis;
                        state.gizmo_hovered_axis = hit_axis;
                        state.gizmo_drag_start_t = ray_closest_axis_param(ray, active_gizmo_origin, dirs[hit_axis]);
                        state.gizmo_drag_start_angle = hit_angle;
                        state.gizmo_island_prev_t = state.gizmo_drag_start_t;
                        state.gizmo_island_prev_angle = hit_angle;
                        if (editing_island) {
                            state.gizmo_drag_start_pos = 0.5 * (cur_sel_island->bbox_min + cur_sel_island->bbox_max);
                        } else if (editing_guide) {
                            state.gizmo_drag_start_pos = cur_sel_guide->transform.position;
                            state.gizmo_drag_start_rot = cur_sel_guide->transform.rotation;
                            state.gizmo_drag_start_scale = cur_sel_guide->transform.scale;
                        } else {
                            state.gizmo_drag_start_pos = cur_sel_photo->prior_pose->position;
                            state.gizmo_drag_start_rot = cur_sel_photo->prior_pose->orientation;
                        }
                        continue;
                    }
                }

                if (ev.button.button == SDL_BUTTON_LEFT && !shift_held && !alt_held && resolved_opt) {
                    const int picked = pick_camera_in_viewport(state.camera, center_3d_rect, *resolved_opt, mx, my);
                    if (picked >= 0) {
                        state.selected_camera_idx = static_cast<std::size_t>(picked);
                        state.selection_kind = SelectionKind::PhotoCamera;
                        state.log("Cámara seleccionada en 3D: " + resolved_opt->cameras[picked].photo_name);
                        continue;
                    }
                    if (state.show_guides) {
                        const std::string picked_guide = pick_guide_in_viewport(state.camera, center_3d_rect, *resolved_opt, mx, my);
                        if (!picked_guide.empty()) {
                            state.selected_guide_id = picked_guide;
                            state.selection_kind = SelectionKind::GuideObject;
                            state.focus_guide_inspector_tab = true;
                            if (const ProxyGuideObject* pg = find_guide_in_project(state.project, picked_guide)) {
                                state.log("Guía 3D seleccionada: " + pg->name + " (#" + pg->instance_id + ")");
                            }
                            continue;
                        }
                    }
                }

                if (ev.button.button == SDL_BUTTON_MIDDLE || (ev.button.button == SDL_BUTTON_LEFT && shift_held)) {
                    vp_pan_dragging = true;
                } else if (ev.button.button == SDL_BUTTON_LEFT || ev.button.button == SDL_BUTTON_RIGHT) {
                    vp_orbit_dragging = true;
                }
            } else if (ev.type == SDL_MOUSEBUTTONUP) {
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    if ((state.gizmo_active_axis >= 0 || state.alt_rotate_dragging) && editing_photo && cur_sel_photo) {
                        state.project.mark_chunks_dirty_for_photo(cur_sel_grp, cur_sel_photo->id);
                        state.project.mark_dependents_dirty(cur_sel_grp);
                    } else if ((state.gizmo_active_axis >= 0 || state.alt_rotate_dragging) && editing_guide && !cur_guide_grp.empty()) {
                        state.project.mark_dependents_dirty(cur_guide_grp);
                    }
                    state.gizmo_active_axis = -1;
                    state.alt_rotate_dragging = false;
                }
                if (ev.button.button == SDL_BUTTON_LEFT || ev.button.button == SDL_BUTTON_RIGHT) vp_orbit_dragging = false;
                if (ev.button.button == SDL_BUTTON_MIDDLE || ev.button.button == SDL_BUTTON_LEFT) vp_pan_dragging = false;
            } else if (ev.type == SDL_MOUSEMOTION) {
                const float mx = static_cast<float>(ev.motion.x);
                const float my = static_cast<float>(ev.motion.y);

                if (state.alt_rotate_dragging && (editing_photo || editing_guide || editing_island)) {
                    const float dx = static_cast<float>(ev.motion.xrel);
                    const float dy = static_cast<float>(ev.motion.yrel);
                    if (editing_island) {
                        const glm::dvec3 pivot = 0.5 * (cur_sel_island->bbox_min + cur_sel_island->bbox_max);
                        const double yaw_r = glm::radians(static_cast<double>(-dx) * 0.35);
                        const double pitch_r = glm::radians(static_cast<double>(-dy) * 0.25);
                        const glm::dmat3 R = glm::mat3_cast(
                            glm::angleAxis(yaw_r, glm::dvec3(0.0, 1.0, 0.0)) *
                            glm::angleAxis(pitch_r, glm::dvec3(1.0, 0.0, 0.0)));
                        observe::sfm::transform_sfm_island(
                            state.project, cur_island_grp, cur_sel_island->id, 1.0, R, pivot - R * pivot);
                    } else if (editing_guide) {
                        apply_free_mouse_rotation(cur_sel_guide->transform.rotation, dx, dy);
                        cur_sel_guide->provenance = Provenance::Manual;
                    } else {
                        apply_free_mouse_rotation(cur_sel_photo->prior_pose->orientation, dx, dy);
                        cur_sel_photo->prior_pose->provenance = Provenance::Manual;
                    }
                } else if (state.gizmo_active_axis >= 0 && (editing_photo || editing_guide || editing_island)) {
                    const glm::vec3 dirs[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                    if (editing_island) {
                        const glm::dvec3 pivot = 0.5 * (cur_sel_island->bbox_min + cur_sel_island->bbox_max);
                        if (effective_gizmo_mode == GizmoMode::Rotate) {
                            const float cur_angle = compute_rotation_ring_angle(
                                state.camera, center_3d_rect, glm::vec3(pivot),
                                state.gizmo_active_axis, mx, my, state.gizmo_island_prev_angle);
                            const double d_rad = static_cast<double>(cur_angle - state.gizmo_island_prev_angle);
                            state.gizmo_island_prev_angle = cur_angle;
                            if (std::abs(d_rad) > 1e-6 && std::abs(d_rad) < 1.5) {
                                const glm::dmat3 R = glm::mat3_cast(glm::angleAxis(d_rad, glm::dvec3(dirs[state.gizmo_active_axis])));
                                observe::sfm::transform_sfm_island(
                                    state.project, cur_island_grp, cur_sel_island->id, 1.0, R, pivot - R * pivot);
                            }
                        } else if (effective_gizmo_mode == GizmoMode::Scale) {
                            const Ray3D ray = state.camera.screen_to_ray(mx, my, center_3d_rect);
                            const float cur_t = ray_closest_axis_param(ray, glm::vec3(pivot), dirs[state.gizmo_active_axis]);
                            const double dt = std::clamp(static_cast<double>(cur_t - state.gizmo_island_prev_t), -0.5, 0.5);
                            state.gizmo_island_prev_t = cur_t;
                            const double s = std::clamp(1.0 + dt * 0.35, 0.75, 1.35);
                            if (std::abs(s - 1.0) > 1e-5) {
                                observe::sfm::transform_sfm_island(
                                    state.project, cur_island_grp, cur_sel_island->id, s, glm::dmat3(1.0), (1.0 - s) * pivot);
                            }
                        } else {
                            const Ray3D ray = state.camera.screen_to_ray(mx, my, center_3d_rect);
                            const float cur_t = ray_closest_axis_param(ray, glm::vec3(pivot), dirs[state.gizmo_active_axis]);
                            const double dt = std::clamp(static_cast<double>(cur_t - state.gizmo_island_prev_t), -5.0, 5.0);
                            state.gizmo_island_prev_t = cur_t;
                            if (std::abs(dt) > 1e-5) {
                                observe::sfm::transform_sfm_island(
                                    state.project, cur_island_grp, cur_sel_island->id, 1.0, glm::dmat3(1.0),
                                    glm::dvec3(dirs[state.gizmo_active_axis]) * dt);
                            }
                        }
                    } else if (effective_gizmo_mode == GizmoMode::Rotate) {
                        const float cur_angle = compute_rotation_ring_angle(
                            state.camera, center_3d_rect, glm::vec3(state.gizmo_drag_start_pos),
                            state.gizmo_active_axis, mx, my, state.gizmo_drag_start_angle);
                        const double delta_rad = static_cast<double>(cur_angle - state.gizmo_drag_start_angle);
                        const glm::dquat dq = glm::angleAxis(delta_rad, glm::dvec3(dirs[state.gizmo_active_axis]));
                        const glm::dquat new_rot = glm::normalize(dq * state.gizmo_drag_start_rot);
                        if (editing_guide) {
                            cur_sel_guide->transform.rotation = new_rot;
                            cur_sel_guide->provenance = Provenance::Manual;
                        } else {
                            cur_sel_photo->prior_pose->orientation = new_rot;
                            cur_sel_photo->prior_pose->provenance = Provenance::Manual;
                        }
                    } else if (effective_gizmo_mode == GizmoMode::Scale && editing_guide) {
                        const Ray3D ray = state.camera.screen_to_ray(mx, my, center_3d_rect);
                        const float cur_t = ray_closest_axis_param(ray, glm::vec3(state.gizmo_drag_start_pos), dirs[state.gizmo_active_axis]);
                        const double delta = std::clamp(static_cast<double>(cur_t - state.gizmo_drag_start_t), -50.0, 50.0);
                        glm::dvec3 new_scale = state.gizmo_drag_start_scale;
                        new_scale[state.gizmo_active_axis] = std::max(0.05, state.gizmo_drag_start_scale[state.gizmo_active_axis] + delta);
                        cur_sel_guide->transform.scale = new_scale;
                        cur_sel_guide->provenance = Provenance::Manual;
                    } else {
                        const Ray3D ray = state.camera.screen_to_ray(mx, my, center_3d_rect);
                        const float cur_t = ray_closest_axis_param(ray, glm::vec3(state.gizmo_drag_start_pos), dirs[state.gizmo_active_axis]);
                        const double delta = std::clamp(static_cast<double>(cur_t - state.gizmo_drag_start_t), -50.0, 50.0);
                        const glm::dvec3 new_pos = state.gizmo_drag_start_pos + glm::dvec3(dirs[state.gizmo_active_axis]) * delta;
                        if (editing_guide) {
                            cur_sel_guide->transform.position = new_pos;
                            cur_sel_guide->provenance = Provenance::Manual;
                        } else {
                            cur_sel_photo->prior_pose->position = new_pos;
                            cur_sel_photo->prior_pose->provenance = Provenance::Manual;
                        }
                    }
                } else if (vp_pan_dragging) {
                    if (state.camera_view_active && (std::abs(ev.motion.xrel) + std::abs(ev.motion.yrel) > 1)) {
                        if (resolved_opt && !resolved_opt->cameras.empty()) {
                            const auto idx = std::min(state.selected_camera_idx, resolved_opt->cameras.size() - 1);
                            if (auto cp = resolved_camera_view_pose(resolved_opt->cameras[idx])) {
                                detach_camera_view_to_orbit(state, *cp);
                            } else {
                                exit_camera_view(state, false);
                            }
                        } else {
                            exit_camera_view(state, false);
                        }
                    }
                    state.camera.pan(static_cast<float>(ev.motion.xrel), static_cast<float>(ev.motion.yrel));
                } else if (vp_orbit_dragging) {
                    if (state.camera_view_active && (std::abs(ev.motion.xrel) + std::abs(ev.motion.yrel) > 1)) {
                        if (resolved_opt && !resolved_opt->cameras.empty()) {
                            const auto idx = std::min(state.selected_camera_idx, resolved_opt->cameras.size() - 1);
                            if (auto cp = resolved_camera_view_pose(resolved_opt->cameras[idx])) {
                                detach_camera_view_to_orbit(state, *cp);
                            } else {
                                exit_camera_view(state, false);
                            }
                        } else {
                            exit_camera_view(state, false);
                        }
                    }
                    state.camera.orbit(static_cast<float>(ev.motion.xrel), static_cast<float>(ev.motion.yrel));
                    state.active_view_label = state.camera.orthographic ? "Orto Libre" : "Perspectiva";
                } else if (in_3d_rect && (editing_photo || editing_guide || editing_island)) {
                    if (effective_gizmo_mode == GizmoMode::Rotate) {
                        state.gizmo_hovered_axis = hit_test_rotation_gizmo(
                            state.camera, center_3d_rect, active_gizmo_origin, gizmo_len * 0.92f, mx, my);
                    } else {
                        state.gizmo_hovered_axis = hit_test_translation_gizmo(
                            state.camera, center_3d_rect, active_gizmo_origin, gizmo_len, mx, my);
                    }
                } else {
                    state.gizmo_hovered_axis = -1;
                }
            } else if (ev.type == SDL_MOUSEWHEEL && in_3d_rect) {
                if (state.camera_view_active) {
                    // Mouse wheel smoothly adjusts Photo <-> 3D overlay blend while inside Camera View!
                    state.camera_view_photo_alpha = std::clamp(
                        state.camera_view_photo_alpha + static_cast<float>(ev.wheel.y) * 0.10f, 0.0f, 1.0f);
                } else {
                    state.camera.zoom(static_cast<float>(ev.wheel.y));
                }
            } else if (ev.type == SDL_KEYDOWN && !io.WantTextInput &&
                       !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
                const SDL_Keycode key = ev.key.keysym.sym;
                const SDL_Keymod mods = SDL_GetModState();
                const bool ctrl = (mods & KMOD_CTRL) != 0;
                const bool shift = (mods & KMOD_SHIFT) != 0;
                const bool alt = (mods & KMOD_ALT) != 0;
                const double step = shift ? 0.05 : 0.25;
                const double rot_step = shift ? 1.5 : 5.0;

                if (ctrl && key == SDLK_s) {
                    action_save_project(state, false);
                } else if (ctrl && key == SDLK_o) {
                    action_open_project(state);
                    refresh_resolved_scene();
                } else if (ctrl && key == SDLK_n) {
                    state.open_new_project_modal = true;
                } else if (ctrl && !shift && key == SDLK_z && state.center_mode == CenterViewMode::Model3D) {
                    if (action_undo_project(state)) refresh_resolved_scene();
                } else if (ctrl && (key == SDLK_y || (shift && key == SDLK_z)) && state.center_mode == CenterViewMode::Model3D) {
                    if (action_redo_project(state)) refresh_resolved_scene();
                } else if (ctrl && key == SDLK_d && state.center_mode == CenterViewMode::Model3D && cur_sel_guide) {
                    if (Group* gg = state.project.find_group(cur_guide_grp)) {
                        ProxyGuideObject dup = *cur_sel_guide;
                        dup.id = "guide-" + std::to_string(gg->environment.guide_objects.size() + 1) + "-" + std::to_string(frame_counter);
                        dup.name += " (copia)";
                        dup.instance_id += "-2";
                        dup.transform.position.x += 0.35;
                        register_instance_id_if_missing(state.project, dup.instance_id, dup.name, dup.color);
                        const std::string dup_id = dup.id;
                        gg->environment.guide_objects.push_back(std::move(dup));
                        state.selected_guide_id = dup_id;
                        state.selection_kind = SelectionKind::GuideObject;
                        state.log("Guía 3D duplicada: " + dup_id);
                    }
                } else if (key == SDLK_TAB && !ctrl && !alt) {
                    state.center_mode = (state.center_mode == CenterViewMode::Model3D)
                        ? CenterViewMode::PhotoLayers2D : CenterViewMode::Model3D;
                } else if (key == SDLK_F1 && !ctrl && !alt && !ev.key.repeat) {
                    toggle_left_pane(state.layout, static_cast<float>(win_w));
                } else if (key == SDLK_F2 && !ctrl && !alt && !ev.key.repeat) {
                    toggle_right_pane(state.layout, static_cast<float>(win_w));
                } else if (key == SDLK_F3 && !ctrl && !alt && !ev.key.repeat) {
                    toggle_bottom_pane(state.layout);
                } else if ((key == SDLK_F4 || key == SDLK_F11) && !ctrl && !alt && !ev.key.repeat) {
                    toggle_focus_mode(state.layout);
                } else if (key == SDLK_ESCAPE && !ev.key.repeat && state.camera_view_active) {
                    exit_camera_view(state, true);
                    state.log("Salida de Vista Cámara.");
                } else if (key == SDLK_SPACE && !ev.key.repeat && !ctrl && !alt &&
                           state.center_mode == CenterViewMode::Model3D && state.camera_view_active) {
                    // Instant Foto <-> Modelo 3D blink toggle in Camera View (Observe 1.5)
                    state.camera_view_photo_alpha = (state.camera_view_photo_alpha > 0.05f) ? 0.0f : 1.0f;
                } else if ((key == SDLK_LEFT || key == SDLK_LEFTBRACKET) && !ctrl && !alt && resolved_opt && !resolved_opt->cameras.empty()) {
                    if (state.camera_view_active) {
                        step_posed_camera_in_view(state, *resolved_opt, -1);
                    } else {
                        step_filtered_photo(state, *resolved_opt, -1);
                    }
                } else if ((key == SDLK_RIGHT || key == SDLK_RIGHTBRACKET) && !ctrl && !alt && resolved_opt && !resolved_opt->cameras.empty()) {
                    if (state.camera_view_active) {
                        step_posed_camera_in_view(state, *resolved_opt, +1);
                    } else {
                        step_filtered_photo(state, *resolved_opt, +1);
                    }
                } else if (key == SDLK_x && !ev.key.repeat && !ctrl && !alt && cur_sel_photo && resolved_opt) {
                    cur_sel_photo->excluded_blurry = !cur_sel_photo->excluded_blurry;
                    state.log(std::string(cur_sel_photo->excluded_blurry ? "Foto excluida (borrosa): " : "Foto restaurada: ") + cur_sel_photo->name);
                    if (cur_sel_photo->excluded_blurry && state.auto_advance_on_exclude) {
                        step_filtered_photo(state, *resolved_opt, +1);
                    }
                } else if (state.center_mode == CenterViewMode::Model3D && !alt) {
                    if (ctrl && (key == SDLK_7 || key == SDLK_KP_7)) {
                        apply_camera_view_preset(state, CameraViewPreset::BottomInferior);
                    } else if (ctrl && (key == SDLK_8 || key == SDLK_KP_1)) {
                        apply_camera_view_preset(state, CameraViewPreset::BackTrasero);
                    } else if (ctrl && (key == SDLK_9 || key == SDLK_KP_3)) {
                        apply_camera_view_preset(state, CameraViewPreset::LeftIzquierdo);
                    } else if (!ctrl) {
                        if (key == SDLK_1) state.gizmo_mode = GizmoMode::Translate;
                        else if (key == SDLK_2) state.gizmo_mode = GizmoMode::Rotate;
                        else if (key == SDLK_3) state.gizmo_mode = GizmoMode::Scale;
                        else if ((key == SDLK_5 || key == SDLK_KP_5) && !ev.key.repeat) {
                            exit_camera_view(state, false);
                            state.camera.orthographic = !state.camera.orthographic;
                            state.active_view_label = state.camera.orthographic ? "Orto Libre" : "Perspectiva";
                        } else if ((key == SDLK_7 || key == SDLK_KP_7) && !ev.key.repeat) {
                            apply_camera_view_preset(state, CameraViewPreset::TopPlanta);
                        } else if ((key == SDLK_8 || key == SDLK_KP_1) && !ev.key.repeat) {
                            apply_camera_view_preset(state, CameraViewPreset::FrontAlzado);
                        } else if ((key == SDLK_9 || key == SDLK_KP_3) && !ev.key.repeat) {
                            apply_camera_view_preset(state, CameraViewPreset::RightPerfil);
                        } else if ((key == SDLK_v || key == SDLK_0 || key == SDLK_KP_0) && !ev.key.repeat) {
                            if (state.camera_view_active) {
                                exit_camera_view(state, true);
                                state.log("Salida de Vista Cámara.");
                            } else {
                                (void)enter_camera_view(state, resolved_opt ? &*resolved_opt : nullptr);
                            }
                        } else if (key == SDLK_r || key == SDLK_HOME) {
                            exit_camera_view(state, false);
                            state.camera.reset();
                            state.active_view_label = "Perspectiva";
                        } else if (key == SDLK_m && !ev.key.repeat) state.model_only_filter = !state.model_only_filter;
                        else if (key == SDLK_c && !ev.key.repeat && cur_sel_photo) {
                            cur_sel_photo->set_prior_pose_safe(
                                CameraPose::look_at(glm::dvec3(state.camera.position()), glm::dvec3(state.camera.target), Provenance::Manual, 0.85));
                            state.selection_kind = SelectionKind::PhotoCamera;
                            state.project.mark_chunks_dirty_for_photo(cur_sel_grp, cur_sel_photo->id);
                            state.project.mark_dependents_dirty(cur_sel_grp);
                            state.log("Prior colocado desde vista 3D (C): " + cur_sel_photo->name);
                        } else if (key == SDLK_g && !ev.key.repeat && cur_sel_guide) {
                            const double gh = (!state.project.groups.empty()) ? state.project.groups[state.active_group_idx].environment.ground_plane_height : 0.0;
                            cur_sel_guide->transform.position.y = (cur_sel_guide->shape == ProxyGuideShape::Plane)
                                ? gh : (gh + cur_sel_guide->transform.scale.y * 0.5);
                            state.log("Guía apoyada en suelo (G): " + cur_sel_guide->name);
                        } else if (key == SDLK_f) {
                            exit_camera_view(state, false);
                            if (editing_guide && cur_sel_guide) {
                                state.camera.target = glm::vec3(cur_sel_guide->transform.position);
                                state.camera.distance = std::clamp(static_cast<float>(glm::length(cur_sel_guide->transform.scale)) * 2.2f, 2.0f, 40.0f);
                            } else if (cur_sel_photo && cur_sel_photo->prior_pose.has_value()) {
                                state.camera.target = glm::vec3(cur_sel_photo->prior_pose->position);
                                state.camera.distance = 4.5f;
                            } else {
                                frame_camera_to_active_group(state, resolved_opt ? &*resolved_opt : nullptr);
                            }
                        } else if (key == SDLK_DELETE) {
                            if (editing_guide && cur_sel_guide) {
                                const std::string del_id = cur_sel_guide->id;
                                if (Group* gg = state.project.find_group(cur_guide_grp)) {
                                    auto& vec = gg->environment.guide_objects;
                                    vec.erase(std::remove_if(vec.begin(), vec.end(),
                                        [&](const ProxyGuideObject& item) { return item.id == del_id; }), vec.end());
                                    state.project.mark_dependents_dirty(cur_guide_grp);
                                    state.selected_guide_id.clear();
                                    state.selection_kind = SelectionKind::PhotoCamera;
                                    state.gizmo_active_axis = -1;
                                    state.gizmo_hovered_axis = -1;
                                    state.log("Guía 3D eliminada (Supr): " + del_id);
                                }
                            } else if (cur_sel_photo && cur_sel_photo->prior_pose.has_value()) {
                                cur_sel_photo->prior_pose.reset();
                                state.project.mark_dependents_dirty(cur_sel_grp);
                                state.log("Prior eliminado (Supr): " + cur_sel_photo->name);
                            }
                        } else if (resolved_opt) {
                            if (key == SDLK_w) move_selected_object_3d(state, *resolved_opt, {0.0, 0.0, -step}, 0.0, 0.0);
                            else if (key == SDLK_s) move_selected_object_3d(state, *resolved_opt, {0.0, 0.0, step}, 0.0, 0.0);
                            else if (key == SDLK_a) move_selected_object_3d(state, *resolved_opt, {-step, 0.0, 0.0}, 0.0, 0.0);
                            else if (key == SDLK_d) move_selected_object_3d(state, *resolved_opt, {step, 0.0, 0.0}, 0.0, 0.0);
                            else if (key == SDLK_q) move_selected_object_3d(state, *resolved_opt, {0.0, -step, 0.0}, 0.0, 0.0);
                            else if (key == SDLK_e) move_selected_object_3d(state, *resolved_opt, {0.0, step, 0.0}, 0.0, 0.0);
                            else if (key == SDLK_j) move_selected_object_3d(state, *resolved_opt, {0.0, 0.0, 0.0}, rot_step, 0.0);
                            else if (key == SDLK_l) move_selected_object_3d(state, *resolved_opt, {0.0, 0.0, 0.0}, -rot_step, 0.0);
                            else if (key == SDLK_i) move_selected_object_3d(state, *resolved_opt, {0.0, 0.0, 0.0}, 0.0, rot_step);
                            else if (key == SDLK_k) move_selected_object_3d(state, *resolved_opt, {0.0, 0.0, 0.0}, 0.0, -rot_step);
                        }
                    }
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
        const float scale_x = static_cast<float>(draw_w) / static_cast<float>(std::max(1, win_w));
        const float scale_y = static_cast<float>(draw_h) / static_cast<float>(std::max(1, win_h));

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
                if (ImGui::MenuItem("Importar desde vídeo (.mp4 / .mov)...")) {
                    action_open_video_import(state);
                }
                if (ImGui::MenuItem("Importar modelo 3D (.obj/.ply/.gltf/.fbx)...")) {
                    action_import_model(state);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Exportar nube de puntos (.ply)...")) {
                    action_export_point_cloud(state);
                }
                if (ImGui::MenuItem("Exportar malla 3D (.glb / .obj / .ply)...")) {
                    action_export_mesh(state);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Cargar proyecto Demo (Plaza del Reloj)")) {
                    state.sfm_runner.request_cancel();
                    state.sfm_job_project_id.clear();
                    state.project = create_demo_project();
                    state.current_project_path.clear();
                    state.active_group_idx = 0;
                    state.selected_camera_idx = 0;
                    state.selection_kind = SelectionKind::PhotoCamera;
                    state.selected_guide_id.clear();
                    state.gizmo_active_axis = -1;
                    state.gizmo_hovered_axis = -1;
                    state.alt_rotate_dragging = false;
                    state.layer_editor.cached_photo_id.clear();
                    state.layer_editor.draft_polygon_uv.clear();
                    state.tex_cache.clear();
                    state.camera.reset();
                    mark_project_saved_baseline(state);
                    state.log("Proyecto Demo recargado.");
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Salir", "Alt+F4")) {
                    if (!ui_test && has_unsaved_changes(state)) {
                        state.open_confirm_exit_modal = true;
                    } else {
                        running = false;
                    }
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Edición")) {
                const bool busy_ed = state.sfm_runner.is_running();
                const std::string undo_lbl = state.undo_stack.empty()
                    ? "Deshacer" : ("Deshacer: " + state.undo_stack.back().label);
                const std::string redo_lbl = state.redo_stack.empty()
                    ? "Rehacer" : ("Rehacer: " + state.redo_stack.back().label);
                if (ImGui::MenuItem(undo_lbl.c_str(), "Ctrl+Z", false, !busy_ed && !state.undo_stack.empty())) {
                    action_undo_project(state);
                }
                if (ImGui::MenuItem(redo_lbl.c_str(), "Ctrl+Y", false, !busy_ed && !state.redo_stack.empty())) {
                    action_redo_project(state);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Caja de Recorte 3D (Crop Box)", nullptr, state.crop_box_enabled)) {
                    state.crop_box_enabled = !state.crop_box_enabled;
                    if (state.crop_box_enabled) fit_crop_box_to_active_group(state);
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Grupos")) {
                if (ImGui::MenuItem("Nuevo grupo...")) {
                    state.open_new_group_modal = true;
                }
                if (ImGui::MenuItem("Fusionar grupos (no destructivo)...", nullptr, false, state.project.groups.size() >= 2)) {
                    state.merge_group_picks.assign(state.project.groups.size(), false);
                    if (state.project.groups.size() >= 2) {
                        state.merge_group_picks[0] = true;
                        state.merge_group_picks[1] = true;
                    }
                    state.open_merge_groups_modal = true;
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Vista")) {
                if (ImGui::MenuItem("Modelo 3D y Entorno", nullptr, state.center_mode == CenterViewMode::Model3D)) {
                    state.center_mode = CenterViewMode::Model3D;
                }
                if (ImGui::MenuItem("Capas de la Foto (2D)", "Tab", state.center_mode == CenterViewMode::PhotoLayers2D)) {
                    state.center_mode = CenterViewMode::PhotoLayers2D;
                }
                ImGui::Separator();
                if (ImGui::BeginMenu("Paneles")) {
                    if (ImGui::MenuItem("Panel Izquierdo (Grupos y Fotos)", "F1", state.layout.show_left)) {
                        toggle_left_pane(state.layout, W);
                    }
                    if (ImGui::MenuItem("Inspector Derecho", "F2", state.layout.show_right)) {
                        toggle_right_pane(state.layout, W);
                    }
                    if (ImGui::MenuItem("Tira de Fotos y Consola", "F3", state.layout.show_bottom)) {
                        toggle_bottom_pane(state.layout);
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Modo Foco (Solo Visor)", "F4", state.layout.focus_mode)) {
                        toggle_focus_mode(state.layout);
                    }
                    if (ImGui::MenuItem("Mostrar todos los paneles")) {
                        state.layout.show_left = true;
                        state.layout.show_right = true;
                        state.layout.show_bottom = true;
                        state.layout.focus_mode = false;
                    }
                    ImGui::EndMenu();
                }
                ImGui::Separator();
                if (ImGui::BeginMenu("Tema de Interfaz")) {
                    const StudioThemePreset presets[4] = {
                        StudioThemePreset::ObsidianStudio,
                        StudioThemePreset::StudioLight,
                        StudioThemePreset::SilverViolet,
                        StudioThemePreset::FrutigerAero
                    };
                    for (StudioThemePreset p : presets) {
                        if (ImGui::MenuItem(studio_theme_name(p), nullptr, state.theme.preset == p)) {
                            state.theme.preset = p;
                            state.theme.has_custom_accent = false;
                            apply_studio_theme(state.theme);
                            save_studio_theme_prefs(state.theme);
                        }
                    }
                    ImGui::Separator();
                    float acc[3] = {state.theme.colors.accent.x, state.theme.colors.accent.y, state.theme.colors.accent.z};
                    if (ImGui::ColorEdit3("Color de acento", acc, ImGuiColorEditFlags_NoInputs)) {
                        state.theme.has_custom_accent = true;
                        state.theme.custom_accent = ImVec4(acc[0], acc[1], acc[2], 1.0f);
                        apply_studio_theme(state.theme);
                        save_studio_theme_prefs(state.theme);
                    }
                    if (state.theme.has_custom_accent && ImGui::MenuItem("Restablecer color de acento")) {
                        state.theme.has_custom_accent = false;
                        apply_studio_theme(state.theme);
                        save_studio_theme_prefs(state.theme);
                    }
                    ImGui::EndMenu();
                }
                ImGui::Separator();
                if (ImGui::BeginMenu("Vistas 3D (Planta / Alzado / Cámara)")) {
                    if (ImGui::MenuItem("Perspectiva Libre", nullptr, !state.camera_view_active && !state.camera.orthographic)) {
                        apply_camera_view_preset(state, CameraViewPreset::Perspective);
                    }
                    if (ImGui::MenuItem("Planta (Superior)", "7 / Num7", !state.camera_view_active && state.active_view_label == "Planta")) {
                        apply_camera_view_preset(state, CameraViewPreset::TopPlanta);
                    }
                    if (ImGui::MenuItem("Alzado (Frontal)", "8 / Num1", !state.camera_view_active && state.active_view_label == "Alzado")) {
                        apply_camera_view_preset(state, CameraViewPreset::FrontAlzado);
                    }
                    if (ImGui::MenuItem("Perfil (Derecho)", "9 / Num3", !state.camera_view_active && state.active_view_label == "Perfil")) {
                        apply_camera_view_preset(state, CameraViewPreset::RightPerfil);
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Alzado Trasero", "Ctrl+8")) {
                        apply_camera_view_preset(state, CameraViewPreset::BackTrasero);
                    }
                    if (ImGui::MenuItem("Perfil Izquierdo", "Ctrl+9")) {
                        apply_camera_view_preset(state, CameraViewPreset::LeftIzquierdo);
                    }
                    if (ImGui::MenuItem("Vista Inferior", "Ctrl+7")) {
                        apply_camera_view_preset(state, CameraViewPreset::BottomInferior);
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Proyección Ortográfica", "5 / Num5", state.camera.orthographic)) {
                        exit_camera_view(state, false);
                        state.camera.orthographic = !state.camera.orthographic;
                        state.active_view_label = state.camera.orthographic ? "Orto Libre" : "Perspectiva";
                    }
                    if (ImGui::MenuItem("Ir a vista de cámara seleccionada", "V / Num0", state.camera_view_active)) {
                        if (state.camera_view_active) {
                            exit_camera_view(state, true);
                        } else {
                            (void)enter_camera_view(state, resolved_opt ? &*resolved_opt : nullptr);
                        }
                    }
                    if (ImGui::MenuItem("Encuadrar escena completa", "F")) {
                        exit_camera_view(state, false);
                        frame_camera_to_active_group(state, resolved_opt ? &*resolved_opt : nullptr);
                    }
                    ImGui::EndMenu();
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Restablecer cámara 3D", "R")) {
                    exit_camera_view(state, false);
                    state.camera.reset();
                    state.active_view_label = "Perspectiva";
                }
                if (ImGui::MenuItem("Restablecer proporciones de paneles")) {
                    state.layout = LayoutMetrics{};
                }
                ImGui::EndMenu();
            }

            if (ImGui::BeginMenu("Pipeline")) {
                const bool job_busy = state.sfm_runner.is_running();
                if (ImGui::MenuItem("Reconstruir Todo (1-Clic: IA -> SfM -> MVS -> Malla -> Textura)", nullptr, false, !job_busy)) {
                    action_start_full_auto_pipeline(state);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("0. Auto-Segmentar Capas del Grupo (IA)", nullptr, false, !job_busy)) {
                    action_start_ai_segment_group(state);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("1. Calcular Poses y Entorno (SfM Completo)", nullptr, false, !job_busy)) {
                    action_start_sfm(state, false);
                }
                if (ImGui::MenuItem("   Actualizar Aditivo (Solo fotos nuevas)", nullptr, false, !job_busy)) {
                    action_start_sfm(state, true);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("2. Reconstruir Nube Densa (MVS Semántico)", nullptr, false, !job_busy)) {
                    action_start_dense_mvs(state);
                }
                if (ImGui::MenuItem("3. Generar Malla 3D Coloreada (TSDF + Suavizado)", nullptr, false, !job_busy)) {
                    action_start_mesh_reconstruct(state);
                }
                if (ImGui::MenuItem("4. Texturizar Malla 3D (Atlas UV + Ecualización)", nullptr, false, !job_busy)) {
                    action_start_texture_bake(state);
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Cancelar cálculo en curso", nullptr, false, job_busy)) {
                    state.sfm_runner.request_cancel();
                    state.log("Solicitando cancelación del cálculo...");
                }
                ImGui::Separator();
                if (ImGui::MenuItem("Validar semántica y priors del grupo")) {
                    action_run_validation_pipeline(state);
                }
                ImGui::EndMenu();
            }

            // PaTask Live Bridge menu with subtle live status LED
            const PataskBridgeSnapshot pt = state.patask_bridge.snapshot();
            const ImVec4 pt_dot = (pt.state == PataskConnState::Connected) ? state.theme.colors.success
                                : (pt.state == PataskConnState::Pairing)   ? state.theme.colors.warning
                                : (pt.state == PataskConnState::Error)     ? state.theme.colors.danger_fg
                                : state.theme.colors.text_muted;
            const ImVec2 pt_start = ImGui::GetCursorScreenPos();
            const bool pt_open = ImGui::BeginMenu("  PaTask");
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const float dy = pt_start.y + ImGui::GetFrameHeight() * 0.5f - 1.5f;
                const float dx = pt_start.x + 8.0f;
                if (pt.state != PataskConnState::Disconnected) {
                    dl->AddCircleFilled(ImVec2(dx, dy), 5.0f, ImGui::ColorConvertFloat4ToU32(ImVec4(pt_dot.x, pt_dot.y, pt_dot.z, 0.28f)));
                }
                dl->AddCircleFilled(ImVec2(dx, dy), 3.1f, ImGui::ColorConvertFloat4ToU32(pt_dot));
            }
            if (pt_open) {
                ImGui::TextColored(pt_dot, "Estado: %s", pt.status_text.c_str());
                ImGui::TextDisabled("Servidor: %s", pt.api_base_url.c_str());
                if (pt.state == PataskConnState::Pairing && !pt.user_code.empty()) {
                    ImGui::TextColored(ImVec4(0.98f, 0.82f, 0.24f, 1.0f), "Código: %s", pt.user_code.c_str());
                }
                ImGui::Separator();
                if (pt.state == PataskConnState::Disconnected || pt.state == PataskConnState::Error) {
                    if (ImGui::MenuItem("Conectar PaTask (1 clic)")) {
                        state.patask_bridge.start_pairing();
                        state.log("PaTask: iniciando emparejamiento en el navegador...");
                    }
                } else if (pt.state == PataskConnState::Pairing) {
                    if (ImGui::MenuItem("Cancelar emparejamiento")) {
                        state.patask_bridge.cancel_pairing();
                    }
                } else {
                    if (ImGui::MenuItem("Subir Snapshot (.observe.json) a PaTask")) {
                        if (state.patask_bridge.upload_project_snapshot_async(state.project)) {
                            state.log("PaTask: subiendo snapshot del proyecto...");
                        }
                    }
                    if (ImGui::MenuItem("Desconectar PaTask")) {
                        state.patask_bridge.disconnect();
                        state.log("PaTask: desconectado.");
                    }
                }
                ImGui::Separator();
                if (ImGui::BeginMenu("Servidor PaTask")) {
                    const bool is_cloud = (pt.api_base_url.find("patask.app") != std::string::npos);
                    if (ImGui::MenuItem("Cloud (https://api.patask.app)", nullptr, is_cloud)) {
                        state.patask_bridge.set_api_base_url("https://api.patask.app");
                    }
                    if (ImGui::MenuItem("Local (http://localhost:8000)", nullptr, !is_cloud)) {
                        state.patask_bridge.set_api_base_url("http://localhost:8000");
                    }
                    ImGui::EndMenu();
                }
                if (ImGui::BeginMenu("Modo de control IA")) {
                    if (ImGui::MenuItem("Suggest (requiere Aplicar IA)", nullptr, pt.control_mode == "suggest")) {
                        state.patask_bridge.set_control_mode("suggest");
                    }
                    if (ImGui::MenuItem("Assisted (ejecuta y registra)", nullptr, pt.control_mode == "assisted")) {
                        state.patask_bridge.set_control_mode("assisted");
                    }
                    if (ImGui::MenuItem("Autonomous (control directo)", nullptr, pt.control_mode == "autonomous")) {
                        state.patask_bridge.set_control_mode("autonomous");
                    }
                    ImGui::EndMenu();
                }
                if (!pt.recent_activity.empty()) {
                    ImGui::Separator();
                    ImGui::TextDisabled("Actividad reciente:");
                    const std::size_t show_n = std::min<std::size_t>(pt.recent_activity.size(), 5);
                    for (std::size_t ai = 0; ai < show_n; ++ai) {
                        const auto& act = pt.recent_activity[ai];
                        ImGui::TextColored(act.ok ? ImVec4(0.40f, 0.88f, 0.55f, 1.0f) : ImVec4(0.95f, 0.40f, 0.35f, 1.0f),
                                           "  %s: %s", act.action.c_str(), act.summary.c_str());
                    }
                }
                ImGui::EndMenu();
            }

            if (pt.pending_suggestions > 0) {
                ImGui::SameLine();
                char apply_lbl[48];
                std::snprintf(apply_lbl, sizeof(apply_lbl), "Aplicar IA (%zu)", pt.pending_suggestions);
                if (studio_pill_button(state.theme.colors, apply_lbl, true, true)) {
                    bool mut = false;
                    const int applied = state.patask_bridge.apply_pending_suggestions(
                        state.project, state.active_group_idx, state.blur_threshold,
                        [&](const std::string& m) { state.log(m); }, mut);
                    state.log("PaTask: aplicadas " + std::to_string(applied) + " propuesta(s) IA.");
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Descartar")) {
                    state.patask_bridge.dismiss_pending_suggestions();
                    state.log("PaTask: propuestas IA descartadas.");
                }
            }

            // Clean project title + right-aligned Undo/Redo vector icons & compact primary studio actions
            const bool dirty_flag = has_unsaved_changes(state);
            const float quick_w = 332.0f;
            if (ImGui::GetContentRegionAvail().x > quick_w + 130.0f) {
                ImGui::Separator();
                ImGui::TextDisabled("%s%s", state.project.name.c_str(), dirty_flag ? " *" : "");
            }

            if (ImGui::GetContentRegionAvail().x > quick_w - 20.0f) {
                ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowWidth() - quick_w));
                const bool busy_top = state.sfm_runner.is_running();
                const std::string undo_tip = state.undo_stack.empty()
                    ? "Deshacer (Ctrl+Z)" : ("Deshacer: " + state.undo_stack.back().label + " (Ctrl+Z)");
                const std::string redo_tip = state.redo_stack.empty()
                    ? "Rehacer (Ctrl+Y)" : ("Rehacer: " + state.redo_stack.back().label + " (Ctrl+Y)");
                if (studio_undo_redo_button(state.theme.colors, "##hdr_undo", false,
                                            !busy_top && !state.undo_stack.empty(), undo_tip.c_str())) {
                    action_undo_project(state);
                }
                ImGui::SameLine(0.0f, 4.0f);
                if (studio_undo_redo_button(state.theme.colors, "##hdr_redo", true,
                                            !busy_top && !state.redo_stack.empty(), redo_tip.c_str())) {
                    action_redo_project(state);
                }
                ImGui::SameLine(0.0f, 8.0f);
                if (ImGui::SmallButton("+ Carpeta")) action_add_photo_folder(state);
                ImGui::SameLine(0.0f, 4.0f);
                if (ImGui::SmallButton("+ Fotos")) action_add_photos(state);
                ImGui::SameLine(0.0f, 4.0f);
                if (ImGui::SmallButton("+ Vídeo")) action_open_video_import(state);
                ImGui::SameLine(0.0f, 5.0f);
                if (studio_pill_button(state.theme.colors, dirty_flag ? "Guardar *" : "Guardar", dirty_flag, true)) {
                    action_save_project(state, false);
                }
            }

            ImGui::EndMainMenuBar();
        }

        // Critical: Menu actions (Open Project, Load Demo, Add Photos/Folder, Import Model)
        // may replace or reallocate state.project.photos/groups; refresh all pointers before drawing panes!
        refresh_resolved_scene();

        // Auto-adapt on portrait / narrow monitors on first layout so the 3D viewport is immediately spacious
        if (!state.layout.auto_portrait_checked && W > 200.0f && H > 200.0f) {
            state.layout.auto_portrait_checked = true;
            if (W < 1180.0f || W < H) {
                state.layout.show_left = false; // Photos are already visible in Bottom Strip; open anytime via 'Izq' (F1)
            }
        }
        // If an action explicitly requests focusing an Inspector tab, ensure Inspector is open
        if (state.focus_guide_inspector_tab || state.focus_islands_tab || state.focus_tie_points_tab) {
            if (!state.layout.show_right) {
                toggle_right_pane(state.layout, W);
            }
        }

        // Clamp splitter layout cleanly on window resize, accounting for collapsible panes
        const float sp = state.layout.splitter_thickness;
        state.layout.left_width = std::clamp(state.layout.left_width, 200.0f, std::max(220.0f, W * 0.42f));
        state.layout.right_width = std::clamp(state.layout.right_width, 260.0f, std::max(280.0f, W * 0.46f));
        state.layout.bottom_height = std::clamp(state.layout.bottom_height, 110.0f, std::max(130.0f, (H - menu_h) * 0.42f));

        const float eff_left_w   = state.layout.show_left ? state.layout.left_width : 0.0f;
        const float eff_right_w  = state.layout.show_right ? state.layout.right_width : 0.0f;
        const float eff_bottom_h = state.layout.show_bottom ? state.layout.bottom_height : 0.0f;
        const float left_sp      = state.layout.show_left ? sp : 0.0f;
        const float right_sp     = state.layout.show_right ? sp : 0.0f;
        const float bottom_sp    = state.layout.show_bottom ? sp : 0.0f;

        const float main_y   = menu_h;
        const float main_h   = std::max(180.0f, H - menu_h - eff_bottom_h - bottom_sp);
        const float center_x = eff_left_w + left_sp;
        const float center_w = std::max(220.0f, W - eff_left_w - eff_right_w - left_sp - right_sp);
        const float right_x  = center_x + center_w + right_sp;
        const float bottom_y = main_y + main_h + bottom_sp;

        const ImGuiWindowFlags fixed_pane_flags =
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;

        // ==================== 1. LEFT FIXED PANE: GROUPS & PHOTOS (COLLAPSIBLE: F1) ====================
        if (state.layout.show_left) {
        ImGui::SetNextWindowPos(ImVec2(0.0f, main_y));
        ImGui::SetNextWindowSize(ImVec2(state.layout.left_width, main_h));
        if (ImGui::Begin("##LeftPane", nullptr, fixed_pane_flags)) {
            studio_section_heading(state.theme, "GRUPOS");
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Grupo")) state.open_new_group_modal = true;
            if (state.project.groups.size() >= 2) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Fusionar")) {
                    state.merge_group_picks.assign(state.project.groups.size(), false);
                    state.merge_group_picks[0] = true;
                    state.merge_group_picks[1] = true;
                    state.open_merge_groups_modal = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Fusión no destructiva de varios grupos (Regla R-04).");
                }
            }
            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 4.0f, ImGui::GetWindowWidth() - 30.0f));
            if (ImGui::SmallButton("«##hide_left")) {
                state.layout.show_left = false;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Ocultar panel izquierdo (F1)");
            ImGui::Separator();

            const float groups_h = std::max(84.0f, main_h * 0.20f);
            if (ImGui::BeginChild("##GroupsList", ImVec2(0.0f, groups_h), false)) {
                for (std::size_t i = 0; i < state.project.groups.size(); ++i) {
                    const auto& g = state.project.groups[i];
                    if (!g.visible) continue;
                    const bool selected = (i == state.active_group_idx);

                    ImGui::PushID(static_cast<int>(i));
                    const ImVec4 dot_col(g.accent_color.r, g.accent_color.g, g.accent_color.b, 1.0f);
                    ImGui::ColorButton("##gcol", dot_col, ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker, ImVec2(12.0f, 12.0f));
                    ImGui::SameLine();

                    const std::string glbl = (g.kind == GroupKind::Merged) ? ("[F] " + g.name) : g.name;
                    if (ImGui::Selectable(glbl.c_str(), selected)) {
                        state.active_group_idx = i;
                        state.selected_camera_idx = 0;
                        state.selection_kind = SelectionKind::PhotoCamera;
                    }
                    ImGui::PopID();
                }
            }
            ImGui::EndChild();

            ImGui::Separator();
            char gd_hdr[64];
            std::snprintf(gd_hdr, sizeof(gd_hdr), "GUÍAS 3D (%zu)", resolved_opt ? resolved_opt->guides.size() : 0);
            studio_section_heading(state.theme, gd_hdr);
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Guía")) state.open_new_guide_modal = true;
            ImGui::Separator();

            const float guides_h = std::max(76.0f, main_h * 0.18f);
            if (ImGui::BeginChild("##GuidesList", ImVec2(0.0f, guides_h), false)) {
                if (resolved_opt && !resolved_opt->guides.empty()) {
                    for (std::size_t gi = 0; gi < resolved_opt->guides.size(); ++gi) {
                        const auto& rg = resolved_opt->guides[gi];
                        const bool is_sel = (state.selection_kind == SelectionKind::GuideObject &&
                                             state.selected_guide_id == rg.guide.id);
                        ImGui::PushID(static_cast<int>(1000 + gi));
                        ImGui::ColorButton("##gdcol",
                                           ImVec4(rg.guide.color.r, rg.guide.color.g, rg.guide.color.b, 1.0f),
                                           ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker,
                                           ImVec2(11.0f, 11.0f));
                        ImGui::SameLine();
                        std::string label = rg.guide.name;
                        if (!rg.guide.instance_id.empty()) label += " (#" + rg.guide.instance_id + ")";
                        if (!rg.guide.visible) label = "[oculto] " + label;
                        if (ImGui::Selectable(label.c_str(), is_sel)) {
                            state.selected_guide_id = rg.guide.id;
                            state.selection_kind = SelectionKind::GuideObject;
                            state.focus_guide_inspector_tab = true;
                            state.center_mode = CenterViewMode::Model3D;
                        }
                        ImGui::PopID();
                    }
                } else {
                    ImGui::TextDisabled("Sin guías 3D. Pulsa '+ Guía' para crear bloques de referencia con ID.");
                }
            }
            ImGui::EndChild();

            ImGui::Separator();
            char ph_hdr[64];
            std::snprintf(ph_hdr, sizeof(ph_hdr), "FOTOS (%zu)", resolved_opt ? resolved_opt->cameras.size() : 0);
            studio_section_heading(state.theme, ph_hdr);
            ImGui::SameLine();
            if (ImGui::SmallButton("+ Añadir")) {
                action_add_photos(state);
            }
            ImGui::Separator();

            if (ImGui::BeginChild("##PhotosList", ImVec2(0.0f, 0.0f), false)) {
                if (resolved_opt) {
                    const float avail_w = ImGui::GetContentRegionAvail().x;
                    for (std::size_t i = 0; i < resolved_opt->cameras.size(); ++i) {
                        const auto& cam = resolved_opt->cameras[i];
                        Photo* lph = state.project.find_photo(cam.photo_id);
                        if (!photo_matches_filter(lph, cam, state.photo_filter, state.blur_threshold)) {
                            continue;
                        }
                        const bool is_sel = (state.selection_kind == SelectionKind::PhotoCamera &&
                                             i == state.selected_camera_idx);
                        const bool is_excl = (lph && lph->excluded_blurry);
                        const bool is_blur = (lph && lph->sharpness_score >= 0.0 && lph->sharpness_score < state.blur_threshold);
                        const bool is_rev = (lph && lph->mask_review_state == MaskReviewState::Reviewed);

                        ImGui::PushID(static_cast<int>(i));
                        std::string row;
                        if (is_excl) row += "[X] ";
                        else if (is_blur) row += "[!] ";
                        if (cam.world_prior_pose.has_value()) row += "[P] ";
                        if (is_rev) row += "[OK] ";
                        row += cam.photo_name.empty() ? cam.photo_id : cam.photo_name;

                        ImVec4 txt_col = state.theme.colors.text_primary;
                        if (is_excl) txt_col = state.theme.colors.text_muted;
                        else if (is_blur) txt_col = state.theme.colors.warning;
                        else if (is_rev) txt_col = state.theme.colors.success;
                        else if (cam.world_prior_pose.has_value()) txt_col = state.theme.colors.accent_secondary;

                        ImGui::PushStyleColor(ImGuiCol_Text, txt_col);
                        if (ImGui::Selectable(row.c_str(), is_sel, ImGuiSelectableFlags_AllowDoubleClick,
                                              ImVec2(std::max(60.0f, avail_w - 30.0f), 0.0f))) {
                            state.selected_camera_idx = i;
                            state.selection_kind = SelectionKind::PhotoCamera;
                            selected_photo = lph;
                            selected_photo_group_id = cam.source_group_id;
                            if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                state.center_mode = CenterViewMode::PhotoLayers2D;
                                state.log("Abriendo Capas 2D de " + cam.photo_name);
                            }
                        }
                        ImGui::PopStyleColor();
                        if (is_sel && state.scroll_to_selected_photo) {
                            ImGui::SetScrollHereY(0.5f);
                        }
                        if (lph) {
                            ImGui::SameLine();
                            const bool tog = is_excl
                                ? studio_danger_button(state.theme.colors, "+", ImVec2(0, 0), true)
                                : ImGui::SmallButton("X");
                            if (tog) {
                                lph->excluded_blurry = !lph->excluded_blurry;
                                state.log(std::string(lph->excluded_blurry ? "Excluida: " : "Restaurada: ") + lph->name);
                            }
                        }
                        ImGui::PopID();
                    }
                }
            }
            ImGui::EndChild();
        }
        ImGui::End();
        } // end if (state.layout.show_left)

        // Refresh after LeftPane (group switch, photo selection, or '+ Añadir' photo reallocation)
        refresh_resolved_scene();

        // ==================== 2. CENTER FIXED PANE: MODELO 3D <-> CAPAS DE FOTO 2D ====================
        const float center_header_h = 68.0f;
        ImGui::SetNextWindowPos(ImVec2(center_x, main_y));
        ImGui::SetNextWindowSize(ImVec2(center_w,
            state.center_mode == CenterViewMode::Model3D ? center_header_h : main_h));
        if (ImGui::Begin("##CenterPane", nullptr, fixed_pane_flags | ImGuiWindowFlags_NoScrollbar)) {
            const StudioThemeColors& tc = state.theme.colors;
            const bool compact_bar = (center_w < 740.0f);
            const bool ultra_narrow = (center_w < 540.0f);

            // Row 1: Panel toggles (1-click collapse for portrait screens) + Mode Switcher + Responsive Pipeline
            if (studio_pill_button(tc, "Izq", state.layout.show_left, true)) {
                toggle_left_pane(state.layout, W);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Mostrar/ocultar Panel Izquierdo (F1)");
            ImGui::SameLine(0.0f, 3.0f);
            if (studio_pill_button(tc, "Insp", state.layout.show_right, true)) {
                toggle_right_pane(state.layout, W);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Mostrar/ocultar Inspector Derecho (F2)");
            ImGui::SameLine(0.0f, 3.0f);
            if (studio_pill_button(tc, "Tira", state.layout.show_bottom, true)) {
                toggle_bottom_pane(state.layout);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Mostrar/ocultar Tira de Fotos (F3)");
            ImGui::SameLine(0.0f, 3.0f);
            if (studio_pill_button(tc, "Foco", state.layout.focus_mode, true)) {
                toggle_focus_mode(state.layout);
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Modo Foco: oculta todos los paneles para ver el visor al 100%% (F4)");

            ImGui::SameLine(0.0f, 8.0f);
            const bool is_3d = (state.center_mode == CenterViewMode::Model3D);
            if (studio_pill_button(tc, compact_bar ? "3D" : " Modelo 3D ", is_3d, compact_bar)) {
                state.center_mode = CenterViewMode::Model3D;
            }
            ImGui::SameLine(0.0f, 3.0f);
            if (studio_pill_button(tc, compact_bar ? "2D" : " Capas 2D ", !is_3d, compact_bar)) {
                state.center_mode = CenterViewMode::PhotoLayers2D;
            }

            ImGui::SameLine(0.0f, 8.0f);
            if (state.sfm_runner.is_running()) {
                const auto prog = state.sfm_runner.progress();
                char cancel_lbl[40];
                std::snprintf(cancel_lbl, sizeof(cancel_lbl), "Cancelar (%.0f%%)", prog.fraction * 100.0f);
                if (studio_danger_button(tc, cancel_lbl, ImVec2(0, 0), compact_bar)) {
                    state.sfm_runner.request_cancel();
                    state.log("Solicitando cancelación del cálculo...");
                }
            } else {
                const ImVec4 col_sfm = tc.success;
                const ImVec4 col_mvs = ImVec4(0.22f, 0.72f, 0.86f, 1.0f);
                const ImVec4 col_msh = ImVec4(0.64f, 0.46f, 0.92f, 1.0f);
                const ImVec4 col_tex = tc.accent;

                bool has_existing_computed = false;
                bool has_points_for_mesh = false;
                bool has_mesh_for_texture = false;
                if (resolved_opt) {
                    std::size_t comp_n = 0;
                    for (const auto& cam : resolved_opt->cameras) {
                        if (cam.world_computed_pose.has_value()) ++comp_n;
                    }
                    has_existing_computed = (comp_n >= 2);
                    has_points_for_mesh = (resolved_opt->environment_points.size() >= 16);
                    if (comp_n >= 1) {
                        for (const auto& m : resolved_opt->models) {
                            if (!m.asset.preview.vertices.empty() && m.asset.preview.indices.size() >= 3) {
                                has_mesh_for_texture = true;
                                break;
                            }
                        }
                    }
                }

                if (compact_bar) {
                    // Responsive Pipeline dropdown so ALL 4 stages stay 100% accessible on vertical screens!
                    if (studio_step_button(tc, " Reconstruir v", tc.accent, false)) {
                        ImGui::OpenPopup("##PipelineQuickPopup");
                    }
                    if (ImGui::BeginPopup("##PipelineQuickPopup")) {
                        studio_section_heading(state.theme, "Pipeline de Fotogrametría");
                        if (studio_accent_button(tc, " Reconstruir Todo (1-Clic)", ImVec2(245.0f, 0.0f))) {
                            action_start_full_auto_pipeline(state);
                            ImGui::CloseCurrentPopup();
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Ejecuta automáticamente IA -> SfM -> MVS Denso -> Malla TSDF -> Textura UV en 1 clic.");
                        }
                        ImGui::Separator();
                        if (studio_step_button(tc, " 0. Auto-Segmentar Capas (IA)", ImVec4(0.92f, 0.42f, 0.72f, 1.0f), false, ImVec2(245.0f, 0.0f))) {
                            action_start_ai_segment_group(state);
                            ImGui::CloseCurrentPopup();
                        }
                        if (studio_step_button(tc, " 1. Calcular SfM (Poses + Nube)", col_sfm, false, ImVec2(245.0f, 0.0f))) {
                            action_start_sfm(state, false);
                            ImGui::CloseCurrentPopup();
                        }
                        if (has_existing_computed) {
                            if (ImGui::Button("    + SfM Aditivo (solo fotos nuevas)", ImVec2(245.0f, 0.0f))) {
                                action_start_sfm(state, true);
                                ImGui::CloseCurrentPopup();
                            }
                            if (studio_step_button(tc, " 2. Nube Densa (MVS Piramidal)", col_mvs, false, ImVec2(245.0f, 0.0f))) {
                                action_start_dense_mvs(state);
                                ImGui::CloseCurrentPopup();
                            }
                        }
                        if (has_points_for_mesh) {
                            if (studio_step_button(tc, " 3. Generar Malla 3D (TSDF)", col_msh, false, ImVec2(245.0f, 0.0f))) {
                                action_start_mesh_reconstruct(state);
                                ImGui::CloseCurrentPopup();
                            }
                        }
                        if (has_mesh_for_texture) {
                            if (studio_step_button(tc, " 4. Texturizar (Atlas UV + Normal)", col_tex, false, ImVec2(245.0f, 0.0f))) {
                                action_start_texture_bake(state);
                                ImGui::CloseCurrentPopup();
                            }
                        }
                        ImGui::EndPopup();
                    }
                } else {
                    if (studio_accent_button(tc, " Todo (1-Clic)")) {
                        action_start_full_auto_pipeline(state);
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Pipeline automático 1-Clic: [IA -> SfM -> MVS + Depth V2 -> Malla TSDF -> Textura UV]");
                    }
                    ImGui::SameLine(0.0f, 6.0f);
                    if (studio_step_button(tc, " 1. SfM", col_sfm, false)) {
                        action_start_sfm(state, false);
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Coloca las fotos automáticamente y reconstruye la nube 3D (respeta priors manuales)");
                    }
                    if (has_existing_computed) {
                        ImGui::SameLine(0.0f, 4.0f);
                        if (ImGui::Button("+ Aditivo")) {
                            action_start_sfm(state, true);
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Registra solo fotos nuevas sobre las poses SfM ya calculadas (Regla R-09)");
                        }
                        ImGui::SameLine(0.0f, 6.0f);
                        if (studio_step_button(tc, " 2. Densa", col_mvs, false)) {
                            action_start_dense_mvs(state);
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("PatchMatch MVS Semántico Piramidal (0.5x->1.0x): genera nube 3D densa orientada con color");
                        }
                    }
                    if (has_points_for_mesh) {
                        ImGui::SameLine(0.0f, 6.0f);
                        if (studio_step_button(tc, " 3. Malla", col_msh, false)) {
                            action_start_mesh_reconstruct(state);
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Reconstruye malla 3D TSDF disperso 8x8x8 + cierre de huecos + suavizado Taubin");
                        }
                    }
                    if (has_mesh_for_texture) {
                        ImGui::SameLine(0.0f, 6.0f);
                        if (studio_step_button(tc, " 4. Textura", col_tex, false)) {
                            action_start_texture_bake(state);
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Proyecta las fotos calibradas generando Atlas UV + Normal Map tangente (exportable a .GLB)");
                        }
                    }
                }
            }

            if (!compact_bar && ImGui::GetContentRegionAvail().x > 90.0f) {
                ImGui::SameLine(0.0f, 10.0f);
                ImGui::TextDisabled("|  %s", state.project.groups.empty() ? "-" : state.project.groups[state.active_group_idx].name.c_str());
            }

            if (is_3d) {
                // Row 2: Uncluttered Responsive 3D Toolbar (never clips buttons on vertical/portrait screens!)
                if (studio_pill_button(tc, ultra_narrow ? "M (1)" : "Mover (1)", state.gizmo_mode == GizmoMode::Translate, true)) {
                    state.gizmo_mode = GizmoMode::Translate;
                }
                ImGui::SameLine(0.0f, 3.0f);
                if (studio_pill_button(tc, ultra_narrow ? "R (2)" : "Rotar (2)", state.gizmo_mode == GizmoMode::Rotate, true)) {
                    state.gizmo_mode = GizmoMode::Rotate;
                }
                ImGui::SameLine(0.0f, 3.0f);
                if (studio_pill_button(tc, ultra_narrow ? "E (3)" : "Escala (3)", state.gizmo_mode == GizmoMode::Scale, true)) {
                    state.gizmo_mode = GizmoMode::Scale;
                }

                ImGui::SameLine(0.0f, 8.0f);
                if (ImGui::SmallButton("Capas 3D v")) {
                    ImGui::OpenPopup("##Capas3DPopup");
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Configurar cámaras, miniaturas, guías, islas, Tie Points y geometría visible");
                }
                if (ImGui::BeginPopup("##Capas3DPopup")) {
                    studio_section_heading(state.theme, "Cámaras y Control");
                    ImGui::Checkbox("Priors manuales", &state.show_priors);
                    ImGui::Checkbox("Poses calculadas (SfM)", &state.show_computed);
                    ImGui::Checkbox("Trayectoria de cámara (vídeo)", &state.show_camera_trajectory);
                    ImGui::Checkbox("Miniaturas en cámaras", &state.show_camera_thumbnails);
                    ImGui::Checkbox("Ocultar fotos excluidas [X]", &state.hide_excluded_in_3d);
                    ImGui::SetNextItemWidth(155.0f);
                    ImGui::SliderFloat("Tamaño cámara", &state.camera_frustum_scale, 0.08f, 0.85f, "%.2f");
                    ImGui::Separator();
                    studio_section_heading(state.theme, "Escena y Anotaciones");
                    ImGui::Checkbox("Guías 3D con ID", &state.show_guides);
                    ImGui::Checkbox("Cajas de Islas SfM", &state.show_island_boxes);
                    ImGui::Checkbox("Marcadores Puntos TP", &state.show_tie_points_3d);
                    ImGui::Checkbox("Rejilla y ejes", &state.show_grid);
                    ImGui::Separator();
                    studio_section_heading(state.theme, "Geometría Reconstruida");
                    ImGui::Checkbox("Nube de puntos", &state.show_point_cloud);
                    ImGui::Checkbox("Malla sólida", &state.show_models_solid);
                    ImGui::Checkbox("Textura fotográfica UV", &state.show_mesh_texture);
                    ImGui::Checkbox("Alambre (wireframe)", &state.show_models_wireframe);
                    ImGui::Checkbox("Solo Modelo (ocultar fondo)", &state.model_only_filter);
                    ImGui::SetNextItemWidth(135.0f);
                    ImGui::SliderFloat("Brillo 3D", &state.viewport_exposure, 0.5f, 3.2f, "%.2fx");
                    if (std::abs(state.viewport_exposure - 1.0f) > 0.02f) {
                        ImGui::SameLine();
                        if (ImGui::SmallButton("1x")) state.viewport_exposure = 1.0f;
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Sube el brillo solo en el visor 3D (ideal para escaneos nocturnos o interiores oscuros).\nNo altera los archivos exportados.");
                    }
                    ImGui::EndPopup();
                }

                ImGui::SameLine(0.0f, 6.0f);
                if (ImGui::SmallButton("Vistas v")) {
                    ImGui::OpenPopup("##Vistas3DPopup");
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Vistas ortográficas arquitectónicas (Planta, Alzado, Perfil), Persp/Orto y Vista de Cámara");
                }
                if (ImGui::BeginPopup("##Vistas3DPopup")) {
                    studio_section_heading(state.theme, "Vistas Ortográficas (CAD)");
                    if (ImGui::MenuItem("Perspectiva Libre", nullptr, !state.camera_view_active && !state.camera.orthographic)) {
                        apply_camera_view_preset(state, CameraViewPreset::Perspective);
                    }
                    if (ImGui::MenuItem("Planta (Superior)", "7 / Num7", !state.camera_view_active && state.active_view_label == "Planta")) {
                        apply_camera_view_preset(state, CameraViewPreset::TopPlanta);
                    }
                    if (ImGui::MenuItem("Alzado (Frontal)", "8 / Num1", !state.camera_view_active && state.active_view_label == "Alzado")) {
                        apply_camera_view_preset(state, CameraViewPreset::FrontAlzado);
                    }
                    if (ImGui::MenuItem("Perfil (Derecho)", "9 / Num3", !state.camera_view_active && state.active_view_label == "Perfil")) {
                        apply_camera_view_preset(state, CameraViewPreset::RightPerfil);
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Alzado Trasero", "Ctrl+8")) {
                        apply_camera_view_preset(state, CameraViewPreset::BackTrasero);
                    }
                    if (ImGui::MenuItem("Perfil Izquierdo", "Ctrl+9")) {
                        apply_camera_view_preset(state, CameraViewPreset::LeftIzquierdo);
                    }
                    if (ImGui::MenuItem("Vista Inferior", "Ctrl+7")) {
                        apply_camera_view_preset(state, CameraViewPreset::BottomInferior);
                    }
                    ImGui::Separator();
                    if (ImGui::MenuItem("Proyección Ortográfica", "5 / Num5", state.camera.orthographic)) {
                        exit_camera_view(state, false);
                        state.camera.orthographic = !state.camera.orthographic;
                        state.active_view_label = state.camera.orthographic ? "Orto Libre" : "Perspectiva";
                    }
                    if (ImGui::MenuItem("Encuadrar escena completa", "F")) {
                        exit_camera_view(state, false);
                        frame_camera_to_active_group(state, resolved_opt ? &*resolved_opt : nullptr);
                    }
                    if (ImGui::MenuItem("Restablecer cámara 3D", "R")) {
                        exit_camera_view(state, false);
                        state.camera.reset();
                        state.active_view_label = "Perspectiva";
                    }
                    ImGui::Separator();
                    studio_section_heading(state.theme, "Inspección desde Cámara");
                    if (ImGui::MenuItem(state.camera_view_active ? "Salir de Vista Cámara" : "Ir a Vista de Cámara", "V / Num0", state.camera_view_active)) {
                        if (state.camera_view_active) {
                            exit_camera_view(state, true);
                        } else {
                            (void)enter_camera_view(state, resolved_opt ? &*resolved_opt : nullptr);
                        }
                    }
                    ImGui::EndPopup();
                }

                if (!compact_bar) {
                    ImGui::SameLine(0.0f, 4.0f);
                    if (studio_pill_button(tc, "Planta", !state.camera_view_active && state.active_view_label == "Planta", true)) {
                        apply_camera_view_preset(state, CameraViewPreset::TopPlanta);
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Vista ortográfica en Planta / Superior (7 / Num7)");
                    ImGui::SameLine(0.0f, 2.0f);
                    if (studio_pill_button(tc, "Alzado", !state.camera_view_active && state.active_view_label == "Alzado", true)) {
                        apply_camera_view_preset(state, CameraViewPreset::FrontAlzado);
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Vista ortográfica en Alzado Frontal (8 / Num1)");
                    ImGui::SameLine(0.0f, 2.0f);
                    if (studio_pill_button(tc, "Perfil", !state.camera_view_active && state.active_view_label == "Perfil", true)) {
                        apply_camera_view_preset(state, CameraViewPreset::RightPerfil);
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Vista ortográfica de Perfil Derecho (9 / Num3)");
                    ImGui::SameLine(0.0f, 2.0f);
                    if (studio_pill_button(tc, state.camera.orthographic ? "Orto" : "Persp", state.camera.orthographic, true)) {
                        exit_camera_view(state, false);
                        state.camera.orthographic = !state.camera.orthographic;
                        state.active_view_label = state.camera.orthographic ? "Orto Libre" : "Perspectiva";
                    }
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Alternar proyección Perspectiva / Ortográfica (5 / Num5)");
                }

                ImGui::SameLine(0.0f, 5.0f);
                if (studio_pill_button(tc, ultra_narrow ? "Cám" : "Ver Cámara", state.camera_view_active, true)) {
                    if (state.camera_view_active) {
                        exit_camera_view(state, true);
                    } else {
                        (void)enter_camera_view(state, resolved_opt ? &*resolved_opt : nullptr);
                    }
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Coloca el visor en la cámara seleccionada y permite alternar Foto <-> Modelo 3D (V / Espacio)");
                }

                if (!ultra_narrow) {
                    ImGui::SameLine(0.0f, 6.0f);
                    if (studio_pill_button(tc, "Puntos", state.show_point_cloud, true)) state.show_point_cloud = !state.show_point_cloud;
                    ImGui::SameLine(0.0f, 3.0f);
                    if (studio_pill_button(tc, "Sólido", state.show_models_solid, true)) state.show_models_solid = !state.show_models_solid;
                    ImGui::SameLine(0.0f, 3.0f);
                    if (studio_pill_button(tc, "Textura", state.show_mesh_texture, true)) state.show_mesh_texture = !state.show_mesh_texture;
                    if (!compact_bar && ImGui::GetContentRegionAvail().x > 165.0f) {
                        ImGui::SameLine(0.0f, 3.0f);
                        if (studio_pill_button(tc, "Alambre", state.show_models_wireframe, true)) state.show_models_wireframe = !state.show_models_wireframe;
                        ImGui::SameLine(0.0f, 5.0f);
                        if (studio_pill_button(tc, "Solo Modelo", state.model_only_filter, true)) state.model_only_filter = !state.model_only_filter;
                    }
                } else {
                    ImGui::SameLine(0.0f, 5.0f);
                    if (studio_pill_button(tc, "Sólido", state.show_models_solid, true)) state.show_models_solid = !state.show_models_solid;
                    ImGui::SameLine(0.0f, 3.0f);
                    if (studio_pill_button(tc, "Textura", state.show_mesh_texture, true)) state.show_mesh_texture = !state.show_mesh_texture;
                }
                ImGui::SameLine(0.0f, 6.0f);
                if (ImGui::SmallButton("Reset")) {
                    exit_camera_view(state, false);
                    state.camera.reset();
                    state.active_view_label = "Perspectiva";
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Restablecer cámara 3D (R) | 7/8/9: Planta/Alzado/Perfil | V: Vista Cámara | Espacio: Foto<->3D");
                }
            } else {
                // Quick inline photo switcher & blur exclusion right in the 2D header bar!
                if (resolved_opt && !resolved_opt->cameras.empty()) {
                    ImGui::SameLine();
                    if (ImGui::SmallButton("< Ant")) {
                        step_filtered_photo(state, *resolved_opt, -1);
                    }
                    ImGui::SameLine();
                    ImGui::Text("%zu/%zu", state.selected_camera_idx + 1, resolved_opt->cameras.size());
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Sig >")) {
                        step_filtered_photo(state, *resolved_opt, +1);
                    }
                    if (selected_photo) {
                        ImGui::SameLine();
                        const bool excl = selected_photo->excluded_blurry;
                        const bool toggled = excl
                            ? studio_danger_button(state.theme.colors, "Excluida [X] (Restaurar)", ImVec2(0, 0), true)
                            : ImGui::SmallButton("Excluir borrosa (X)");
                        if (toggled) {
                            selected_photo->excluded_blurry = !selected_photo->excluded_blurry;
                            if (selected_photo->excluded_blurry && state.auto_advance_on_exclude) {
                                step_filtered_photo(state, *resolved_opt, +1);
                            }
                        }
                    }
                }
                ImGui::Separator();
                if (draw_photo_layer_editor(state.project, selected_photo, state.tex_cache,
                                            path_from_utf8(state.project.root_directory), state.layer_editor, state.status_message)) {
                    if (!selected_photo_group_id.empty()) {
                        state.project.mark_dependents_dirty(selected_photo_group_id);
                    }
                    state.log(state.status_message);
                }
                if (state.layer_editor.request_next_photo && resolved_opt) {
                    step_filtered_photo(state, *resolved_opt, +1);
                }
            }
        }
        ImGui::End();

        // Exact 3D viewport pixel rect strictly below the center header bar
        center_3d_rect.x = static_cast<int>(center_x);
        center_3d_rect.y = static_cast<int>(main_y + center_header_h);
        center_3d_rect.width = std::max(1, static_cast<int>(center_w));
        center_3d_rect.height = std::max(1, static_cast<int>(main_h - center_header_h));

        // ==================== 3. RIGHT FIXED PANE: INSPECTOR (COLLAPSIBLE: F2) ====================
        if (state.layout.show_right) {
        ImGui::SetNextWindowPos(ImVec2(right_x, main_y));
        ImGui::SetNextWindowSize(ImVec2(state.layout.right_width, main_h));
        if (ImGui::Begin("##RightInspector", nullptr, fixed_pane_flags)) {
            studio_section_heading(state.theme, "INSPECTOR");
            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 4.0f, ImGui::GetWindowWidth() - 30.0f));
            if (ImGui::SmallButton("»##hide_right")) {
                state.layout.show_right = false;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Ocultar Inspector (F2)");
            ImGui::Separator();

            if (ImGui::BeginTabBar("##InspectorTabs", ImGuiTabBarFlags_FittingPolicyScroll)) {
                // ---- Tab 1: Pose & Group Merge Transform ----
                if (ImGui::BeginTabItem("Pose")) {
                    if (!state.project.groups.empty()) {
                        Group& cur_g = state.project.groups[state.active_group_idx % state.project.groups.size()];
                        if (cur_g.kind == GroupKind::Merged && !cur_g.merged_children.empty()) {
                            ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.22f, 1.0f), "Fusión No Destructiva (%zu grupos)",
                                               cur_g.merged_children.size());
                            for (std::size_t ci = 0; ci < cur_g.merged_children.size(); ++ci) {
                                auto& ch = cur_g.merged_children[ci];
                                const Group* cg = state.project.find_group(ch.child_group_id);
                                ImGui::PushID(static_cast<int>(5000 + ci));
                                ImGui::Text("%s", cg ? cg->name.c_str() : ch.child_group_id.c_str());
                                float cpos[3] = {static_cast<float>(ch.transform.position.x),
                                                 static_cast<float>(ch.transform.position.y),
                                                 static_cast<float>(ch.transform.position.z)};
                                if (ImGui::DragFloat3("Pos (m)", cpos, 0.05f)) {
                                    ch.transform.position = {cpos[0], cpos[1], cpos[2]};
                                    state.project.mark_dependents_dirty(cur_g.id);
                                }
                                if (ImGui::SmallButton("Yaw -5°")) {
                                    ch.transform.rotation = glm::normalize(glm::angleAxis(glm::radians(5.0), glm::dvec3(0, 1, 0)) * ch.transform.rotation);
                                }
                                ImGui::SameLine();
                                if (ImGui::SmallButton("Yaw +5°")) {
                                    ch.transform.rotation = glm::normalize(glm::angleAxis(glm::radians(-5.0), glm::dvec3(0, 1, 0)) * ch.transform.rotation);
                                }
                                ImGui::SameLine();
                                float scl = static_cast<float>(ch.transform.scale.x);
                                ImGui::SetNextItemWidth(74.0f);
                                if (ImGui::DragFloat("Esc", &scl, 0.02f, 0.05f, 20.0f, "%.2fx")) {
                                    ch.transform.scale = glm::dvec3(std::max(0.05, static_cast<double>(scl)));
                                }
                                ImGui::SameLine();
                                if (ImGui::SmallButton("Reset")) {
                                    ch.transform = Transform3D{};
                                }
                                ImGui::PopID();
                            }
                            ImGui::Separator();
                        }
                    }
                    if (selected_photo) {
                        ImGui::Text("Foto: %s", selected_photo->name.c_str());
                        ImGui::TextDisabled("Sesión: %s  (%dx%d)", selected_photo->capture_session_id.c_str(),
                                            selected_photo->width, selected_photo->height);
                        if (!selected_photo->camera_profile_id.empty()) {
                            auto* cp = state.project.find_camera_profile(selected_photo->camera_profile_id);
                            ImGui::TextDisabled("Cámara: %s", cp ? cp->make_model.c_str() : selected_photo->camera_profile_id.c_str());
                            if (cp) {
                                ImGui::TextColored(ImVec4(0.68f, 0.86f, 0.98f, 1.0f),
                                                   "Intrínsecas: f=%.0fpx (FOV %.1f°) | k1=%.3f, k2=%.3f",
                                                   cp->intrinsics.focal_length_px, cp->intrinsics.fov_y_deg,
                                                   cp->intrinsics.k1, cp->intrinsics.k2);
                                if (ImGui::SmallButton("Resetear intrínsecas (re-calibrar en SfM)")) {
                                    const int rw = cp->ref_width > 0 ? cp->ref_width : std::max(1, selected_photo->width);
                                    const int rh = cp->ref_height > 0 ? cp->ref_height : std::max(1, selected_photo->height);
                                    const double def_f = 0.85 * static_cast<double>(std::max(rw, rh));
                                    cp->intrinsics.focal_length_px = def_f;
                                    cp->intrinsics.fov_y_deg = glm::degrees(2.0 * std::atan(0.5 * static_cast<double>(rh) / def_f));
                                    cp->intrinsics.k1 = 0.0;
                                    cp->intrinsics.k2 = 0.0;
                                    for (auto& ph_it : state.project.photos) {
                                        if (ph_it.camera_profile_id == cp->id) {
                                            ph_it.intrinsics.focal_length_px = def_f;
                                            ph_it.intrinsics.k1 = 0.0;
                                            ph_it.intrinsics.k2 = 0.0;
                                        }
                                    }
                                    state.log("Intrínsecas reseteadas para perfil '" + cp->make_model + "' (pulsa Calcular SfM para auto-calibrar f, k1, k2).");
                                }
                            }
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
                            if (ImGui::Button("+ Colocar desde mi vista 3D")) {
                                const glm::dvec3 eye(state.camera.position());
                                const glm::dvec3 target(state.camera.target);
                                selected_photo->set_prior_pose_safe(
                                    CameraPose::look_at(eye, target, Provenance::Manual, 0.85));
                                state.selection_kind = SelectionKind::PhotoCamera;
                                state.project.mark_chunks_dirty_for_photo(selected_photo_group_id, selected_photo->id);
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                                state.log("Prior colocado desde vista 3D para " + selected_photo->name);
                            }
                            if (ImGui::Button("+ Colocar en el centro (3m)")) {
                                const glm::dvec3 target(state.camera.target);
                                const glm::dvec3 eye = target + glm::normalize(glm::dvec3(state.camera.position()) - target) * 3.0;
                                selected_photo->set_prior_pose_safe(
                                    CameraPose::look_at(eye, target, Provenance::Manual, 0.8));
                                state.selection_kind = SelectionKind::PhotoCamera;
                                state.project.mark_chunks_dirty_for_photo(selected_photo_group_id, selected_photo->id);
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                                state.log("Prior manual colocado para " + selected_photo->name + " (arrastra flechas o aros en 3D).");
                            }
                        } else {
                            auto& p = *selected_photo->prior_pose;
                            ImGui::TextDisabled("Origen: %s  |  Mover (1) / Rotar (2)", std::string(to_string(p.provenance)).c_str());

                            if (ImGui::SmallButton("Mover a mi vista 3D")) {
                                p = CameraPose::look_at(glm::dvec3(state.camera.position()),
                                                        glm::dvec3(state.camera.target),
                                                        Provenance::Manual,
                                                        p.confidence);
                                state.selection_kind = SelectionKind::PhotoCamera;
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Girar con ratón")) {
                                state.selection_kind = SelectionKind::PhotoCamera;
                                state.gizmo_mode = GizmoMode::Rotate;
                                state.center_mode = CenterViewMode::Model3D;
                            }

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
                            if (ImGui::SmallButton("Pitch -10°")) {
                                p.orientation = glm::normalize(glm::angleAxis(glm::radians(-10.0), p.right()) * p.orientation);
                                p.provenance = Provenance::Manual;
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Pitch +10°")) {
                                p.orientation = glm::normalize(glm::angleAxis(glm::radians(10.0), p.right()) * p.orientation);
                                p.provenance = Provenance::Manual;
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }

                            if (ImGui::SmallButton("Mirar centro")) {
                                p = CameraPose::look_at(p.position, glm::dvec3(state.camera.target), Provenance::Manual, p.confidence);
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Quitar Prior")) {
                                selected_photo->prior_pose.reset();
                                state.gizmo_active_axis = -1;
                                state.gizmo_hovered_axis = -1;
                                state.project.mark_dependents_dirty(selected_photo_group_id);
                            } else {
                                float sigma_pos = static_cast<float>(p.position_sigma_m);
                                if (ImGui::SliderFloat("Sigma pos (m)", &sigma_pos, 0.05f, 5.0f)) {
                                    p.position_sigma_m = sigma_pos;
                                }
                                float conf = static_cast<float>(p.confidence);
                                if (ImGui::SliderFloat("Confianza", &conf, 0.0f, 1.0f)) {
                                    p.confidence = conf;
                                }
                                ImGui::TextDisabled("Ratón: aros en Rotar (2) o Alt+Arrastrar Izq");
                                ImGui::TextDisabled("Teclas 3D: W/A/S/D/Q/E mover, J/L/I/K rotar");
                            }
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
                        if (selected_photo->computed_pose.has_value() || selected_photo->prior_pose.has_value()) {
                            ImGui::Spacing();
                            const bool in_this_cam = state.camera_view_active && state.center_mode == CenterViewMode::Model3D;
                            if (studio_accent_button(state.theme.colors,
                                    in_this_cam ? "Salir de Vista Cámara (Esc)" : "Ir a vista de esta cámara (V)",
                                    ImVec2(-1.0f, 0.0f))) {
                                if (in_this_cam) {
                                    exit_camera_view(state, true);
                                } else {
                                    (void)enter_camera_view(state, resolved_opt ? &*resolved_opt : nullptr);
                                }
                            }
                            if (ImGui::IsItemHovered()) {
                                ImGui::SetTooltip("Abre el visor desde la posición y FOV exactos de esta foto.\nPulsa Espacio para alternar Foto Real <-> Modelo 3D.");
                            }
                        }
                    } else {
                        ImGui::TextDisabled("Selecciona una foto para inspeccionar su pose.");
                    }
                    ImGui::EndTabItem();
                }

                // ---- Tab 2: 3D Semantic Guide Objects (ProxyGuide) ----
                const ImGuiTabItemFlags guide_tab_flags = state.focus_guide_inspector_tab ? ImGuiTabItemFlags_SetSelected : 0;
                state.focus_guide_inspector_tab = false;
                if (ImGui::BeginTabItem("Guías", nullptr, guide_tab_flags)) {
                    if (ImGui::Button("+ Crear Guía 3D con ID")) {
                        state.open_new_guide_modal = true;
                    }
                    ImGui::TextDisabled("Solo guía espacial/escala (no entra en la malla final).");
                    ImGui::Separator();

                    if (selected_guide) {
                        ImGui::TextColored(ImVec4(0.98f, 0.80f, 0.24f, 1.0f), "Guía seleccionada: %s", selected_guide->name.c_str());

                        char name_buf[64]{};
                        std::snprintf(name_buf, sizeof(name_buf), "%s", selected_guide->name.c_str());
                        if (ImGui::InputText("Nombre", name_buf, sizeof(name_buf))) {
                            selected_guide->name = name_buf;
                        }

                        char id_buf[64]{};
                        std::snprintf(id_buf, sizeof(id_buf), "%s", selected_guide->instance_id.c_str());
                        if (ImGui::InputText("InstanceId (#)", id_buf, sizeof(id_buf))) {
                            selected_guide->instance_id = id_buf;
                            register_instance_id_if_missing(state.project, selected_guide->instance_id, selected_guide->name, selected_guide->color);
                        }

                        int shape_idx = (selected_guide->shape == ProxyGuideShape::Box) ? 0
                                      : (selected_guide->shape == ProxyGuideShape::Plane) ? 1 : 2;
                        const char* shape_names[] = {"Caja (Mesa / Monitor / Mueble)", "Plano (Suelo / Pared)", "Cilindro (Columna / Objeto)"};
                        if (ImGui::Combo("Forma", &shape_idx, shape_names, 3)) {
                            selected_guide->shape = (shape_idx == 0) ? ProxyGuideShape::Box
                                                  : (shape_idx == 1) ? ProxyGuideShape::Plane
                                                                     : ProxyGuideShape::Cylinder;
                        }

                        float gpos[3] = {static_cast<float>(selected_guide->transform.position.x),
                                         static_cast<float>(selected_guide->transform.position.y),
                                         static_cast<float>(selected_guide->transform.position.z)};
                        if (ImGui::DragFloat3("Posición (m)", gpos, 0.05f)) {
                            selected_guide->transform.position = {gpos[0], gpos[1], gpos[2]};
                            selected_guide->provenance = Provenance::Manual;
                        }

                        float gscale[3] = {static_cast<float>(selected_guide->transform.scale.x),
                                           static_cast<float>(selected_guide->transform.scale.y),
                                           static_cast<float>(selected_guide->transform.scale.z)};
                        if (ImGui::DragFloat3("Tamaño X/Y/Z (m)", gscale, 0.02f, 0.05f, 100.0f, "%.2f")) {
                            selected_guide->transform.scale = {
                                std::max(0.05, static_cast<double>(gscale[0])),
                                std::max(0.05, static_cast<double>(gscale[1])),
                                std::max(0.05, static_cast<double>(gscale[2]))};
                            selected_guide->provenance = Provenance::Manual;
                        }

                        if (ImGui::SmallButton("Mover (1)")) {
                            state.selection_kind = SelectionKind::GuideObject;
                            state.gizmo_mode = GizmoMode::Translate;
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Rotar (2)")) {
                            state.selection_kind = SelectionKind::GuideObject;
                            state.gizmo_mode = GizmoMode::Rotate;
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Escala (3)")) {
                            state.selection_kind = SelectionKind::GuideObject;
                            state.gizmo_mode = GizmoMode::Scale;
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Reset Rot")) {
                            selected_guide->transform.rotation = {1.0, 0.0, 0.0, 0.0};
                        }

                        float gcol[3] = {selected_guide->color.r, selected_guide->color.g, selected_guide->color.b};
                        if (ImGui::ColorEdit3("Color guía", gcol)) {
                            selected_guide->color = {gcol[0], gcol[1], gcol[2]};
                        }

                        ImGui::Checkbox("Medida exacta (ancla escala métrica)", &selected_guide->exact_metric_scale);
                        float tol = static_cast<float>(selected_guide->tolerance_m);
                        if (ImGui::SliderFloat("Tolerancia blanda (m)", &tol, 0.01f, 1.0f, "%.2f")) {
                            selected_guide->tolerance_m = tol;
                        }
                        ImGui::Checkbox("Visible en 3D", &selected_guide->visible);

                        if (ImGui::SmallButton("Apoyar suelo (G)")) {
                            const double gh = (!state.project.groups.empty())
                                ? state.project.groups[state.active_group_idx].environment.ground_plane_height : 0.0;
                            selected_guide->transform.position.y = (selected_guide->shape == ProxyGuideShape::Plane)
                                ? gh : (gh + selected_guide->transform.scale.y * 0.5);
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Duplicar")) {
                            if (Group* gg = state.project.find_group(selected_guide_group_id)) {
                                ProxyGuideObject dup = *selected_guide;
                                dup.id = "guide-" + std::to_string(gg->environment.guide_objects.size() + 1) + "-" + std::to_string(frame_counter);
                                dup.name += " (copia)";
                                dup.instance_id += "-2";
                                dup.transform.position.x += 0.35;
                                register_instance_id_if_missing(state.project, dup.instance_id, dup.name, dup.color);
                                const std::string dup_id = dup.id;
                                gg->environment.guide_objects.push_back(std::move(dup));
                                state.selected_guide_id = dup_id;
                                selected_guide = find_guide_in_project(state.project, dup_id, &selected_guide_group_id);
                                state.log("Guía 3D duplicada: " + dup_id);
                            }
                        }

                        if (selected_guide) {
                            if (ImGui::SmallButton("Enfocar vista (F)")) {
                                state.camera.target = glm::vec3(selected_guide->transform.position);
                                state.camera.distance = std::clamp(static_cast<float>(glm::length(selected_guide->transform.scale)) * 2.2f, 2.0f, 40.0f);
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Eliminar guía")) {
                                const std::string del_id = selected_guide->id;
                                push_project_undo(state, "Eliminar guía 3D");
                                if (Group* gg = state.project.find_group(selected_guide_group_id)) {
                                    auto& vec = gg->environment.guide_objects;
                                    vec.erase(std::remove_if(vec.begin(), vec.end(),
                                        [&](const ProxyGuideObject& item) { return item.id == del_id; }), vec.end());
                                    state.project.mark_dependents_dirty(selected_guide_group_id);
                                    state.log("Guía 3D eliminada: " + del_id);
                                    state.selected_guide_id.clear();
                                    state.selection_kind = SelectionKind::PhotoCamera;
                                    state.gizmo_active_axis = -1;
                                    state.gizmo_hovered_axis = -1;
                                    selected_guide = nullptr;
                                }
                            }
                        }
                    } else {
                        ImGui::TextDisabled("Selecciona una guía en el visor 3D o panel izquierdo, o crea una nueva.");
                    }
                    ImGui::EndTabItem();
                }

                // ---- Tab 3: Photo Semantic Regions & InstanceId Catalog ----
                if (ImGui::BeginTabItem("Capas")) {
                    const StudioThemeColors& tc_cap = state.theme.colors;
                    const bool busy_cap = state.sfm_runner.is_running();
                    const AiVisionStatus ai_st = AiVisionEngine::instance().status();

                    if (begin_studio_card(state.theme, "##ai_seg_card", "Pre-Segmentación Automática (IA)")) {
                        if (ai_st.onnx_compiled && ai_st.scene_model_present && ai_st.sam_models_present && ai_st.depth_model_present) {
                            ImGui::TextColored(tc_cap.success, "IA lista: ADE20K + MobileSAM + Depth V2 (%s)", ai_st.active_provider.c_str());
                        } else if (ai_st.onnx_compiled) {
                            ImGui::TextColored(tc_cap.warning, "Faltan modelos IA por descargar");
                            ImGui::BeginDisabled(busy_cap);
                            if (studio_accent_button(tc_cap, "Descargar Modelos IA faltantes (MIT/Apache)", ImVec2(-1.0f, 0.0f))) {
                                action_start_ai_model_download(state);
                            }
                            ImGui::EndDisabled();
                        } else {
                            ImGui::TextDisabled("Modo Heurística offline (ONNX Runtime no enlazado)");
                        }

                        auto& aopts = state.layer_editor.ai_seg_opts;
                        ImGui::Checkbox("Vehículos -> Intermitente (sin marcar: Dinámico)", &aopts.vehicles_as_intermittent);
                        ImGui::Checkbox("Omitir fotos ya revisadas (OK)", &state.ai_skip_reviewed);
                        if (ImGui::TreeNode("Clases automáticas a etiquetar")) {
                            ImGui::Checkbox("Personas", &aopts.detect_people); ImGui::SameLine();
                            ImGui::Checkbox("Coches/Vehículos", &aopts.detect_vehicles);
                            ImGui::Checkbox("Árboles", &aopts.detect_trees); ImGui::SameLine();
                            ImGui::Checkbox("Cielo", &aopts.detect_sky);
                            ImGui::Checkbox("Suelo", &aopts.detect_ground); ImGui::SameLine();
                            ImGui::Checkbox("Reflejos/Agua/Cristal", &aopts.detect_reflective);
                            ImGui::Checkbox("Etiquetar edificios/paredes como Estático", &aopts.paint_static_background);
                            ImGui::TreePop();
                        }
                        ImGui::Spacing();
                        ImGui::BeginDisabled(busy_cap);
                        if (studio_accent_button(tc_cap, "Auto-Segmentar Grupo (IA antes de SfM)", ImVec2(-1.0f, 0.0f))) {
                            action_start_ai_segment_group(state);
                        }
                        ImGui::EndDisabled();
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Ejecuta la red neuronal sobre todas las fotos activas del grupo.\nRespeta Regla R-03: jamás sobrescribe lo que ya hayas pintado a mano.");
                        }
                        if (ImGui::Button("Abrir Editor 2D (MobileSAM + Pinceles)", ImVec2(-1.0f, 0.0f))) {
                            state.center_mode = CenterViewMode::PhotoLayers2D;
                        }
                    }
                    end_studio_card();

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
                                    ImGui::PushID("bm_row");
                                    ImGui::PushID(static_cast<int>(cidx));
                                    ImGui::ColorButton("##bmcol", ImVec4(col.r, col.g, col.b, 1.0f),
                                                       ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker, ImVec2(11.0f, 11.0f));
                                    ImGui::SameLine();
                                    ImGui::Text("%zu: %s (%.1f%%)", cidx + 1, semantic_label_es(cls),
                                                (static_cast<double>(counts[cidx + 1]) * 100.0) / total_px);
                                    ImGui::PopID();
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
                            ImGui::PushID("sc_row");
                            ImGui::PushID(static_cast<int>(si));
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

                // ---- Tab 3: SfM Islands & #InstanceId Stitching ----
                ImGuiTabItemFlags islands_tab_flags = state.focus_islands_tab ? ImGuiTabItemFlags_SetSelected : 0;
                state.focus_islands_tab = false;
                if (ImGui::BeginTabItem("Islas", nullptr, islands_tab_flags)) {
                    Group* active_grp = (!state.project.groups.empty())
                        ? &state.project.groups[state.active_group_idx % state.project.groups.size()]
                        : nullptr;
                    if (!active_grp || active_grp->environment.islands.empty()) {
                        ImGui::TextWrapped("Sin islas SfM todavía. Pulsa 'Calcular SfM' para reconstruir todos los bloques conectados y visualizarlos lado a lado.");
                    } else {
                        auto& islands = active_grp->environment.islands;
                        ImGui::TextColored(ImVec4(0.38f, 0.90f, 0.56f, 1.0f), "Islas reconstruidas (%zu)", islands.size());
                        ImGui::TextDisabled("Selecciona una isla para moverla/girarla o unirla por #IDs.");
                        ImGui::Separator();

                        for (std::size_t ii = 0; ii < islands.size(); ++ii) {
                            auto& isl = islands[ii];
                            const bool is_sel = (state.selection_kind == SelectionKind::Island && state.selected_island_id == isl.id);
                            ImGui::PushID(static_cast<int>(ii));
                            ImGui::Checkbox("##vis", &isl.visible);
                            ImGui::SameLine();
                            ImGui::ColorButton("##icol", ImVec4(isl.accent_color.r, isl.accent_color.g, isl.accent_color.b, 1.0f),
                                               ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoPicker, ImVec2(12.0f, 12.0f));
                            ImGui::SameLine();
                            if (ImGui::Selectable(isl.name.c_str(), is_sel)) {
                                state.selected_island_id = isl.id;
                                state.selection_kind = SelectionKind::Island;
                                state.center_mode = CenterViewMode::Model3D;
                            }
                            ImGui::TextDisabled("   %zu pts 3D | err %.2f px", isl.point_count, isl.mean_reprojection_error_px);
                            const auto isl_ids = observe::sfm::collect_island_instance_ids(state.project, active_grp->id, isl.id);
                            if (!isl_ids.empty()) {
                                std::string id_str = "   #IDs:";
                                for (const auto& id : isl_ids) id_str += " #" + id;
                                ImGui::TextColored(ImVec4(0.98f, 0.82f, 0.24f, 1.0f), "%s", id_str.c_str());
                            }
                            if (ImGui::SmallButton("Enfocar")) {
                                const glm::vec3 c = glm::vec3(0.5 * (isl.bbox_min + isl.bbox_max));
                                const float r = std::max(1.0f, glm::length(glm::vec3(isl.bbox_max - isl.bbox_min)) * 0.5f);
                                state.camera.target = c;
                                state.camera.distance = std::clamp(r * 2.0f, 2.0f, 60.0f);
                                state.center_mode = CenterViewMode::Model3D;
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Gizmo Isla")) {
                                state.selected_island_id = isl.id;
                                state.selection_kind = SelectionKind::Island;
                                state.center_mode = CenterViewMode::Model3D;
                                state.log("Gizmo activo sobre " + isl.name + " (Mover/Rotar/Escala o Alt+Arrastrar).");
                            }
                            ImGui::SameLine();
                            if (!isl.photo_ids.empty() && ImGui::SmallButton("Ver fotos")) {
                                if (resolved_opt) {
                                    for (std::size_t ci = 0; ci < resolved_opt->cameras.size(); ++ci) {
                                        if (resolved_opt->cameras[ci].photo_id == isl.photo_ids[0]) {
                                            state.selected_camera_idx = ci;
                                            state.selection_kind = SelectionKind::PhotoCamera;
                                            state.scroll_to_selected_photo = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            ImGui::Separator();
                            ImGui::PopID();
                        }

                        if (islands.size() >= 2) {
                            ImGui::TextColored(ImVec4(0.98f, 0.80f, 0.24f, 1.0f), "AUTO-UNIR ISLAS (1 CLIC)");
                            const bool busy_isl = state.sfm_runner.is_running();
                            ImGui::BeginDisabled(busy_isl);
                            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.60f, 0.36f, 1.0f));
                            if (ImGui::Button("Auto-Unir Visual (RootSIFT)", ImVec2(-1.0f, 0.0f))) {
                                state.sfm_job_project_id = state.project.id;
                                if (state.sfm_runner.start_visual_island_stitch(
                                        state.project, active_grp->id, path_from_utf8(state.project.root_directory),
                                        state.stitch_island_a_id, state.stitch_island_b_id)) {
                                    state.log("[Islas] Buscando correspondencias visuales RootSIFT entre " +
                                              state.stitch_island_b_id + " y " + state.stitch_island_a_id + "...");
                                }
                            }
                            if (ImGui::IsItemHovered()) {
                                ImGui::SetTooltip("Compara fotos de Isla B contra los puntos 3D de Isla A por RootSIFT + PnP Sim(3) y las fusiona.");
                            }
                            ImGui::PopStyleColor();
                            ImGui::EndDisabled();

                            ImGui::Checkbox("ICP desde posición actual (Gizmo)", &state.icp_use_current_pos);
                            ImGui::Checkbox("Ajustar escala en ICP (Sim3)", &state.icp_allow_scale);
                            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.54f, 0.72f, 1.0f));
                            if (ImGui::Button("Encajar ICP (ver)")) {
                                observe::sfm::IslandIcpOptions iopts;
                                iopts.island_a_id = state.stitch_island_a_id;
                                iopts.island_b_id = state.stitch_island_b_id;
                                iopts.use_current_position = state.icp_use_current_pos;
                                iopts.allow_scale = state.icp_allow_scale;
                                iopts.merge_after = false;
                                const auto ires = observe::sfm::align_sfm_islands_icp(state.project, active_grp->id, iopts);
                                if (ires.success) {
                                    state.selected_island_id = iopts.island_b_id;
                                    state.selection_kind = SelectionKind::Island;
                                    state.show_point_cloud = true;
                                    state.center_mode = CenterViewMode::Model3D;
                                    state.log("[Islas] " + ires.summary + " Revisa o ajusta con Gizmo y pulsa 'Fusionar'.");
                                } else {
                                    state.log("[Islas ERROR] " + ires.error);
                                }
                            }
                            ImGui::PopStyleColor();
                            ImGui::SameLine();
                            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.62f, 0.56f, 1.0f));
                            if (ImGui::Button("Encajar ICP y Unir")) {
                                observe::sfm::IslandIcpOptions iopts;
                                iopts.island_a_id = state.stitch_island_a_id;
                                iopts.island_b_id = state.stitch_island_b_id;
                                iopts.use_current_position = state.icp_use_current_pos;
                                iopts.allow_scale = state.icp_allow_scale;
                                iopts.merge_after = true;
                                const auto ires = observe::sfm::align_sfm_islands_icp(state.project, active_grp->id, iopts);
                                if (ires.success) {
                                    state.selected_island_id = iopts.island_a_id;
                                    state.show_point_cloud = true;
                                    state.center_mode = CenterViewMode::Model3D;
                                    state.log("[Islas] " + ires.summary);
                                } else {
                                    state.log("[Islas ERROR] " + ires.error);
                                }
                            }
                            ImGui::PopStyleColor();

                            ImGui::Separator();
                            ImGui::TextColored(ImVec4(0.98f, 0.80f, 0.24f, 1.0f), "O UNIR POR OBJETOS (#ID)");
                            ImGui::TextWrapped("Marca el mismo #InstanceId (ej. #mesa, #monitor) en fotos de ambas islas en 'Capas 2D':");

                            auto island_exists = [&](const std::string& id) {
                                for (const auto& x : islands) if (x.id == id) return true;
                                return false;
                            };
                            if (!island_exists(state.stitch_island_a_id)) state.stitch_island_a_id = islands[0].id;
                            if (!island_exists(state.stitch_island_b_id) || state.stitch_island_b_id == state.stitch_island_a_id) {
                                for (const auto& x : islands) {
                                    if (x.id != state.stitch_island_a_id) { state.stitch_island_b_id = x.id; break; }
                                }
                            }

                            auto island_label = [&](const std::string& id) -> const char* {
                                for (const auto& x : islands) if (x.id == id) return x.name.c_str();
                                return "-";
                            };

                            if (ImGui::BeginCombo("Isla fija (A)", island_label(state.stitch_island_a_id))) {
                                for (const auto& x : islands) {
                                    if (ImGui::Selectable(x.name.c_str(), state.stitch_island_a_id == x.id)) {
                                        state.stitch_island_a_id = x.id;
                                    }
                                }
                                ImGui::EndCombo();
                            }
                            if (ImGui::BeginCombo("Isla a mover (B)", island_label(state.stitch_island_b_id))) {
                                for (const auto& x : islands) {
                                    if (x.id == state.stitch_island_a_id) continue;
                                    if (ImGui::Selectable(x.name.c_str(), state.stitch_island_b_id == x.id)) {
                                        state.stitch_island_b_id = x.id;
                                    }
                                }
                                ImGui::EndCombo();
                            }

                            const auto ids_a = observe::sfm::collect_island_instance_ids(state.project, active_grp->id, state.stitch_island_a_id);
                            const auto ids_b = observe::sfm::collect_island_instance_ids(state.project, active_grp->id, state.stitch_island_b_id);
                            std::set<std::string> set_b(ids_b.begin(), ids_b.end());
                            std::vector<std::string> shared_ids;
                            for (const auto& id : ids_a) if (set_b.count(id)) shared_ids.push_back(id);

                            if (shared_ids.empty()) {
                                ImGui::TextColored(ImVec4(0.96f, 0.56f, 0.28f, 1.0f), "Compartidos: ninguno aún.");
                            } else {
                                std::string sh = "Compartidos (" + std::to_string(shared_ids.size()) + "):";
                                for (const auto& id : shared_ids) sh += " #" + id;
                                ImGui::TextColored(ImVec4(0.35f, 0.94f, 0.52f, 1.0f), "%s", sh.c_str());
                            }
                            ImGui::TextDisabled("1 #ID: encaja centro | 2 #IDs: escala+giro | 3+ #IDs: Sim(3)");

                            if (ImGui::SmallButton("Pintar #ID en foto actual (Capas 2D)")) {
                                state.layer_editor.active_class = SemanticClass::Identified;
                                state.center_mode = CenterViewMode::PhotoLayers2D;
                            }

                            ImGui::Spacing();
                            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.62f, 0.34f, 1.0f));
                            if (ImGui::Button("Unir Isla B -> Isla A por #IDs", ImVec2(-1.0f, 0.0f))) {
                                observe::sfm::IslandStitchOptions sopts;
                                sopts.island_a_id = state.stitch_island_a_id;
                                sopts.island_b_id = state.stitch_island_b_id;
                                sopts.keep_separate_on_single_id = true;
                                const auto sres = observe::sfm::stitch_sfm_islands_by_instance_ids(
                                    state.project, active_grp->id, sopts);
                                if (sres.success) {
                                    state.log("[Islas] " + sres.summary);
                                    if (!sres.merged) {
                                        state.selected_island_id = sopts.island_b_id;
                                        state.selection_kind = SelectionKind::Island;
                                        state.gizmo_mode = GizmoMode::Rotate;
                                    } else {
                                        state.selected_island_id = sopts.island_a_id;
                                    }
                                    state.center_mode = CenterViewMode::Model3D;
                                } else {
                                    state.log("[Islas ERROR] " + sres.error);
                                }
                            }
                            ImGui::PopStyleColor();

                            if (ImGui::Button("Fusionar en posición actual (manual)", ImVec2(-1.0f, 0.0f))) {
                                push_project_undo(state, "Fusionar islas manual");
                                const std::string a_id = state.stitch_island_a_id;
                                const std::string b_id = state.stitch_island_b_id;
                                if (observe::sfm::merge_sfm_islands_in_place(state.project, active_grp->id, a_id, b_id)) {
                                    state.selected_island_id = a_id;
                                    state.log("[Islas] Fusionadas manualmente " + b_id + " -> " + a_id);
                                }
                            }
                        }
                    }
                    ImGui::EndTabItem();
                }

                // ---- Tab 3b: Manual Tie Points / Control Points (Observe 1.1) ----
                const ImGuiTabItemFlags tp_tab_flags = state.focus_tie_points_tab ? ImGuiTabItemFlags_SetSelected : 0;
                state.focus_tie_points_tab = false;
                if (ImGui::BeginTabItem("TP", nullptr, tp_tab_flags)) {
                    Group* active_grp_tp = resolve_editable_atomic_group(state);
                    const StudioThemeColors& tc = state.theme.colors;
                    if (begin_studio_card(state.theme, "##tp_list_card", "Puntos de Control (Tie Points)")) {
                        ImGui::TextWrapped(
                            "Marca la misma esquina o detalle en 2+ fotos para unir islas, rescatar fotos sueltas o fijar medidas reales.");
                        ImGui::Spacing();
                        if (studio_accent_button(tc, "Abrir Vista Doble (2 fotos) + Punto TP", ImVec2(-1.0f, 0.0f))) {
                            state.center_mode = CenterViewMode::PhotoLayers2D;
                            state.layer_editor.split_view = true;
                            state.layer_editor.tool = BitmapPaintTool::TiePoint;
                            state.layer_editor.show_tie_points = true;
                            if (state.project.control_points.empty()) {
                                ControlPoint cp;
                                cp.id = "TP-1";
                                cp.name = "TP-1";
                                state.project.control_points.push_back(std::move(cp));
                                state.layer_editor.active_tie_point_id = "TP-1";
                            } else if (state.layer_editor.active_tie_point_id.empty()) {
                                state.layer_editor.active_tie_point_id = state.project.control_points.front().id;
                            }
                        }

                        if (ImGui::SmallButton("+ Nuevo TP")) {
                            push_project_undo(state, "Crear Tie Point");
                            int max_idx = 0;
                            for (const auto& cp : state.project.control_points) {
                                if (cp.id.rfind("TP-", 0) == 0) {
                                    try { max_idx = std::max(max_idx, std::stoi(cp.id.substr(3))); } catch (...) {}
                                }
                            }
                            const std::string nid = "TP-" + std::to_string(max_idx + 1);
                            ControlPoint cp;
                            cp.id = nid;
                            cp.name = nid;
                            state.project.control_points.push_back(std::move(cp));
                            state.layer_editor.active_tie_point_id = nid;
                            state.log("[TP] Creado punto de control " + nid);
                        }
                        ImGui::SameLine();
                        ImGui::TextDisabled("Total: %zu", state.project.control_points.size());
                        ImGui::Separator();

                        if (state.project.control_points.empty()) {
                            ImGui::TextDisabled("Sin puntos TP aún.");
                        } else {
                            std::string delete_tp_id;
                            for (const auto& cp : state.project.control_points) {
                                ImGui::PushID(cp.id.c_str());
                                const bool is_act = (state.layer_editor.active_tie_point_id == cp.id);
                                const std::string lbl = cp.id + " (" + std::to_string(cp.observations.size()) + " fotos)" +
                                                        (cp.world_position.has_value() ? " [3D]" : "");
                                if (ImGui::Selectable(lbl.c_str(), is_act, 0, ImVec2(ImGui::GetContentRegionAvail().x - 28.0f, 0.0f))) {
                                    state.layer_editor.active_tie_point_id = cp.id;
                                }
                                ImGui::SameLine();
                                if (ImGui::SmallButton("X")) {
                                    delete_tp_id = cp.id;
                                }
                                ImGui::PopID();
                            }
                            if (!delete_tp_id.empty()) {
                                push_project_undo(state, "Eliminar Tie Point");
                                auto& vec = state.project.control_points;
                                vec.erase(std::remove_if(vec.begin(), vec.end(),
                                    [&](const ControlPoint& c) { return c.id == delete_tp_id; }), vec.end());
                                auto& dvec = state.project.distance_constraints;
                                dvec.erase(std::remove_if(dvec.begin(), dvec.end(),
                                    [&](const TiePointDistanceConstraint& dc) {
                                        return dc.cp_a_id == delete_tp_id || dc.cp_b_id == delete_tp_id;
                                    }), dvec.end());
                                if (state.layer_editor.active_tie_point_id == delete_tp_id) {
                                    state.layer_editor.active_tie_point_id = vec.empty() ? std::string("TP-1") : vec.front().id;
                                }
                            }
                        }
                    }
                    end_studio_card();

                    if (active_grp_tp) {
                        const bool busy_tp = state.sfm_runner.is_running();
                        ImGui::BeginDisabled(busy_tp);
                        if (begin_studio_card(state.theme, "##tp_ops_card", "Alineación y Rescate")) {
                            if (ImGui::Button("Triangular Puntos TP en 3D", ImVec2(-1.0f, 0.0f))) {
                                const std::size_t n_tri = observe::sfm::triangulate_project_control_points(state.project, active_grp_tp->id);
                                state.show_tie_points_3d = true;
                                state.log("[TP] Triangulados " + std::to_string(n_tri) + " puntos de control en 3D.");
                            }

                            if (selected_photo) {
                                const std::string rescue_lbl = " Colocar '" + selected_photo->name + "' por PnP (4+ TP)";
                                if (studio_step_button(tc, rescue_lbl.c_str(), ImVec4(0.22f, 0.72f, 0.86f, 1.0f), false, ImVec2(-1.0f, 0.0f))) {
                                    push_project_undo(state, "Rescatar foto por Tie Points");
                                    const auto rres = observe::sfm::rescue_photo_by_control_points(
                                        state.project, active_grp_tp->id, selected_photo->id);
                                    if (rres.success) {
                                        state.log("[TP PnP] " + rres.summary);
                                        state.center_mode = CenterViewMode::Model3D;
                                    } else {
                                        state.log("[TP PnP ERROR] " + rres.error);
                                    }
                                }
                            }

                            if (active_grp_tp->environment.islands.size() >= 2) {
                                if (state.stitch_island_a_id.empty()) state.stitch_island_a_id = active_grp_tp->environment.islands[0].id;
                                if (state.stitch_island_b_id.empty() || state.stitch_island_b_id == state.stitch_island_a_id) {
                                    state.stitch_island_b_id = active_grp_tp->environment.islands[1].id;
                                }
                                const std::string st_lbl = " Unir Islas (" + state.stitch_island_b_id + " -> " + state.stitch_island_a_id + ") por TP";
                                if (studio_step_button(tc, st_lbl.c_str(), tc.success, false, ImVec2(-1.0f, 0.0f))) {
                                    push_project_undo(state, "Unir islas por Tie Points");
                                    const auto sres = observe::sfm::stitch_sfm_islands_by_control_points(
                                        state.project, active_grp_tp->id,
                                        state.stitch_island_a_id, state.stitch_island_b_id, true);
                                    if (sres.success) {
                                        state.selected_island_id = state.stitch_island_a_id;
                                        state.log("[TP Islas] " + sres.summary);
                                        state.center_mode = CenterViewMode::Model3D;
                                    } else {
                                        state.log("[TP Islas ERROR] " + sres.error);
                                    }
                                }
                            }
                        }
                        end_studio_card();

                        if (begin_studio_card(state.theme, "##tp_scale_card", "Escala Métrica Exacta")) {
                            if (state.project.control_points.size() >= 2) {
                                const int n_cp = static_cast<int>(state.project.control_points.size());
                                state.dist_cp_a = std::clamp(state.dist_cp_a, 0, n_cp - 1);
                                state.dist_cp_b = std::clamp(state.dist_cp_b, 0, n_cp - 1);
                                if (state.dist_cp_a == state.dist_cp_b) state.dist_cp_b = (state.dist_cp_a + 1) % n_cp;

                                ImGui::SetNextItemWidth(84.0f);
                                if (ImGui::BeginCombo("##dc_a", state.project.control_points[static_cast<std::size_t>(state.dist_cp_a)].id.c_str())) {
                                    for (int i = 0; i < n_cp; ++i) {
                                        if (ImGui::Selectable(state.project.control_points[static_cast<std::size_t>(i)].id.c_str(), i == state.dist_cp_a)) {
                                            state.dist_cp_a = i;
                                        }
                                    }
                                    ImGui::EndCombo();
                                }
                                ImGui::SameLine();
                                ImGui::TextUnformatted("<->");
                                ImGui::SameLine();
                                ImGui::SetNextItemWidth(84.0f);
                                if (ImGui::BeginCombo("##dc_b", state.project.control_points[static_cast<std::size_t>(state.dist_cp_b)].id.c_str())) {
                                    for (int i = 0; i < n_cp; ++i) {
                                        if (ImGui::Selectable(state.project.control_points[static_cast<std::size_t>(i)].id.c_str(), i == state.dist_cp_b)) {
                                            state.dist_cp_b = i;
                                        }
                                    }
                                    ImGui::EndCombo();
                                }
                                ImGui::DragFloat("Distancia (m)", &state.dist_meters, 0.01f, 0.01f, 1000.0f, "%.3f m");
                                if (ImGui::SmallButton("+ Fijar medida")) {
                                    const std::string id_a = state.project.control_points[static_cast<std::size_t>(state.dist_cp_a)].id;
                                    const std::string id_b = state.project.control_points[static_cast<std::size_t>(state.dist_cp_b)].id;
                                    if (id_a != id_b && state.dist_meters > 0.001f) {
                                        push_project_undo(state, "Añadir medida métrica TP");
                                        const std::string dcid = "dc-" + std::to_string(state.project.distance_constraints.size() + 1);
                                        state.project.distance_constraints.push_back({dcid, id_a, id_b, static_cast<double>(state.dist_meters)});
                                        state.log("[TP Escala] Medida fijada: " + id_a + " <-> " + id_b + " = " + std::to_string(state.dist_meters) + " m");
                                    }
                                }
                                int remove_dc_idx = -1;
                                for (std::size_t di = 0; di < state.project.distance_constraints.size(); ++di) {
                                    const auto& dc = state.project.distance_constraints[di];
                                    ImGui::PushID(static_cast<int>(di));
                                    ImGui::BulletText("%s <-> %s : %.3f m", dc.cp_a_id.c_str(), dc.cp_b_id.c_str(), dc.distance_m);
                                    ImGui::SameLine();
                                    if (ImGui::SmallButton("X")) remove_dc_idx = static_cast<int>(di);
                                    ImGui::PopID();
                                }
                                if (remove_dc_idx >= 0) {
                                    push_project_undo(state, "Quitar medida TP");
                                    state.project.distance_constraints.erase(state.project.distance_constraints.begin() + remove_dc_idx);
                                }
                                if (!state.project.distance_constraints.empty()) {
                                    if (studio_accent_button(tc, "Aplicar Escala Métrica a la Escena", ImVec2(-1.0f, 0.0f))) {
                                        push_project_undo(state, "Aplicar escala métrica TP");
                                        std::string sum;
                                        if (observe::sfm::apply_control_point_metric_scale(state.project, active_grp_tp->id, &sum)) {
                                            state.log("[TP Escala] " + sum);
                                        } else {
                                            state.log("[TP Escala ERROR] " + sum);
                                        }
                                    }
                                }
                            } else {
                                ImGui::TextDisabled("Crea al menos 2 Puntos TP triangulados para fijar una distancia en metros.");
                            }
                        }
                        end_studio_card();
                        ImGui::EndDisabled();
                    }
                    ImGui::EndTabItem();
                }

                // ---- Tab 4: Models & Textures ----
                if (ImGui::BeginTabItem("Modelos")) {
                    const bool busy_mod = state.sfm_runner.is_running();
                    const StudioThemeColors& tc = state.theme.colors;
                    if (begin_studio_card(state.theme, "##mod_pipe_card", "Pipeline de Reconstrucción")) {
                        const char* mvs_presets[] = {
                            "Rápido (480px, máx 200k pts)",
                            "Alto (640px, máx 500k pts)",
                            "Ultra (960px, máx 1.0M pts)",
                            "Estudio / Nativo (1440px, máx 2.0M pts)"
                        };
                        ImGui::BeginDisabled(busy_mod);
                        if (studio_accent_button(tc, "Reconstruir Todo (1-Clic)", ImVec2(-1.0f, 0.0f))) {
                            action_start_full_auto_pipeline(state);
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Encadena automáticamente [IA -> SfM -> MVS + Depth V2 -> Malla TSDF -> Textura UV] con un solo clic.");
                        }
                        ImGui::EndDisabled();
                        ImGui::Checkbox("Incluir pre-segmentación IA (espejos/cielo/personas)", &state.auto_pipeline_run_ai);
                        ImGui::Checkbox("Reutilizar SfM si ya está calibrado", &state.auto_pipeline_reuse_sfm);
                        ImGui::Separator();
                        ImGui::Combo("Calidad MVS", &state.mvs_quality_preset, mvs_presets, 4);
                        {
                            int kv_idx = (state.mvs_max_reference_views == 48) ? 0
                                       : (state.mvs_max_reference_views == 72) ? 1
                                       : (state.mvs_max_reference_views == 120) ? 2 : 3;
                            const char* kv_labels[] = {
                                "48 keyframes (Muy rápido ~5x)",
                                "72 keyframes (Recomendado 3-4x)",
                                "120 keyframes (Denso)",
                                "Todas las cámaras (Sin límite)"
                            };
                            if (ImGui::Combo("Vistas MVS", &kv_idx, kv_labels, 4)) {
                                state.mvs_max_reference_views = (kv_idx == 0) ? 48
                                                              : (kv_idx == 1) ? 72
                                                              : (kv_idx == 2) ? 120 : 0;
                            }
                            if (ImGui::IsItemHovered()) {
                                ImGui::SetTooltip("Selecciona automáticamente los keyframes más nítidos y diversos en 3D para MVS.\nLa textura UV 4K sigue usando todas las fotos del vídeo.");
                            }
                        }
                        ImGui::Checkbox("MVS Piramidal 0.5x->1.0x (superficies lisas)", &state.mvs_coarse_to_fine);
                        ImGui::Checkbox("Planar Prior ACMP (paredes, papel y paneles lisos)", &state.mvs_enable_planar_prior);
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Reconstruye y aplana superficies planas sin textura (paredes blancas, papel, cajas, paneles)\ndesde anclas 3D en 8 direcciones con validación multivista, sin alterar objetos curvos.");
                        }
                        ImGui::Checkbox("Relleno IA huecos (Depth Anything V2 Small)", &state.mvs_enable_ai_depth_fill);
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Calibra Depth Anything V2 Small (Apache-2.0) con anclas SfM/MVS + malla 8x8\npara cerrar paredes lisas, mesas y zonas oscuras sin alterar el MVS clásico.");
                        }
                        if (state.mvs_enable_ai_depth_fill) {
                            const AiVisionStatus dst = AiVisionEngine::instance().status();
                            if (dst.onnx_compiled && dst.depth_model_present) {
                                ImGui::SameLine();
                                ImGui::TextColored(tc.success, "[ONNX]");
                            } else if (dst.onnx_compiled) {
                                ImGui::BeginDisabled(busy_mod);
                                if (ImGui::SmallButton("Descargar Depth V2 (95 MB, Apache-2.0)")) {
                                    action_start_ai_model_download(state);
                                }
                                ImGui::EndDisabled();
                            }
                        }
                        ImGui::Checkbox("Limitar MVS/TSDF a Caja 3D (zoom nativo 1080p)", &state.mvs_use_crop_box_roi);
                        if (state.mvs_use_crop_box_roi && !state.crop_box_enabled) {
                            state.crop_box_enabled = true;
                            fit_crop_box_to_active_group(state);
                        }
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Estilo RealityCapture: filtra automáticamente solo los frames que ven tu Caja de Recorte 3D,\nprocesa ese recorte a resolución nativa (1280-1920px) y concentra 100%% de los voxeles en ese objeto.");
                        }
                        ImGui::SliderInt("Resolución TSDF", &state.mesh_grid_resolution, 96, 512, "%d vox");
                        ImGui::SliderInt("Suavizado Taubin", &state.mesh_taubin_iterations, 0, 16);
                        ImGui::SliderInt("Cierre huecos", &state.mesh_max_hole_edges, 0, 80, "%d aristas");
                        ImGui::Checkbox("Limpiar ruido, normales PCA y fragmentos", &state.mesh_clean_normals_and_shards);
                        const char* atlas_presets[] = {"1024 x 1024 px (Rápido)", "2048 x 2048 px (Alto)", "4096 x 4096 px (Ultra)"};
                        ImGui::Combo("Atlas UV", &state.texture_atlas_preset, atlas_presets, 3);
                        ImGui::Checkbox("Ecualizar exposición entre cámaras", &state.texture_equalize_exposure);
                        ImGui::Checkbox("Hornear Normal Map (*_normal.png en .GLB)", &state.texture_bake_normal_map);
                        ImGui::Spacing();
                        ImGui::BeginDisabled(busy_mod);
                        if (studio_step_button(tc, " 2. Reconstruir Nube Densa (MVS)", ImVec4(0.22f, 0.72f, 0.86f, 1.0f), false, ImVec2(-1.0f, 0.0f))) {
                            action_start_dense_mvs(state);
                        }
                        if (studio_step_button(tc, " 3. Generar Malla 3D (TSDF 8x8x8)", ImVec4(0.64f, 0.46f, 0.92f, 1.0f), false, ImVec2(-1.0f, 0.0f))) {
                            action_start_mesh_reconstruct(state);
                        }
                        if (studio_step_button(tc, " 4. Texturizar Malla (Atlas UV + Normal)", tc.accent, false, ImVec2(-1.0f, 0.0f))) {
                            action_start_texture_bake(state);
                        }
                        ImGui::EndDisabled();
                    }
                    end_studio_card();

                    if (begin_studio_card(state.theme, "##mod_qem_card", "Simplificación de Malla (QEM)")) {
                        ImGui::BeginDisabled(busy_mod);
                        ImGui::DragInt("Triángulos objetivo", &state.mesh_qem_target_tris, 500.0f, 1000, 200000, "%d tris");
                        if (ImGui::Button("Simplificar Malla (QEM preservando UVs)", ImVec2(-1.0f, 0.0f))) {
                            action_decimate_active_mesh(state, state.mesh_qem_target_tris);
                        }
                        ImGui::EndDisabled();
                    }
                    end_studio_card();

                    if (begin_studio_card(state.theme, "##mod_crop_card", "Recorte 3D y Sub-Mallas (#ID)")) {
                        if (ImGui::Checkbox("Activar Caja de Recorte 3D", &state.crop_box_enabled) && state.crop_box_enabled) {
                            fit_crop_box_to_active_group(state);
                            state.center_mode = CenterViewMode::Model3D;
                        }
                        if (state.crop_box_enabled) {
                            ImGui::DragFloat3("Mín X/Y/Z", state.crop_min, 0.05f, -500.0f, 500.0f, "%.2f");
                            ImGui::DragFloat3("Máx X/Y/Z", state.crop_max, 0.05f, -500.0f, 500.0f, "%.2f");
                            if (ImGui::SmallButton("Ajustar a escena")) {
                                fit_crop_box_to_active_group(state);
                            }
                            ImGui::SameLine();
                            if (ImGui::SmallButton("Encoger 50%")) {
                                for (int a = 0; a < 3; ++a) {
                                    const float c = 0.5f * (state.crop_min[a] + state.crop_max[a]);
                                    const float h = 0.25f * std::max(0.10f, state.crop_max[a] - state.crop_min[a]);
                                    state.crop_min[a] = c - h;
                                    state.crop_max[a] = c + h;
                                }
                            }
                            ImGui::BeginDisabled(busy_mod);
                            if (studio_accent_button(tc, "Reconstruir Zona 3D en Alta Res (MVS ROI)", ImVec2(-1.0f, 0.0f))) {
                                state.mvs_use_crop_box_roi = true;
                                action_start_dense_mvs(state);
                            }
                            if (studio_danger_button(tc, "Recortar Malla y Nube actual", ImVec2(-1.0f, 0.0f), true)) {
                                action_apply_crop_box(state);
                            }
                            ImGui::EndDisabled();
                        }
                        ImGui::Separator();
                        if (state.project.instances.empty()) {
                            ImGui::TextDisabled("Registra un #ID en 'Capas' o 'Guías 3D' para extraer una sub-malla.");
                        } else {
                            state.selected_extract_instance_idx = std::clamp(
                                state.selected_extract_instance_idx, 0, static_cast<int>(state.project.instances.size()) - 1);
                            const auto& cur_inst = state.project.instances[static_cast<std::size_t>(state.selected_extract_instance_idx)];
                            const std::string cur_lbl = "#" + cur_inst.id + " (" + cur_inst.label + ")";
                            if (ImGui::BeginCombo("##extract_id_combo", cur_lbl.c_str())) {
                                for (std::size_t ii = 0; ii < state.project.instances.size(); ++ii) {
                                    const auto& item = state.project.instances[ii];
                                    const std::string lbl = "#" + item.id + " (" + item.label + ")";
                                    if (ImGui::Selectable(lbl.c_str(), static_cast<int>(ii) == state.selected_extract_instance_idx)) {
                                        state.selected_extract_instance_idx = static_cast<int>(ii);
                                    }
                                }
                                ImGui::EndCombo();
                            }
                            ImGui::BeginDisabled(busy_mod);
                            if (ImGui::Button("Extraer Sub-Malla #ID", ImVec2(-1.0f, 0.0f))) {
                                action_start_extract_instance(state, cur_inst.id);
                            }
                            ImGui::EndDisabled();
                        }
                    }
                    end_studio_card();

                    if (begin_studio_card(state.theme, "##mod_list_card", "Modelos y Exportación")) {
                        if (ImGui::SmallButton("+ Importar 3D")) {
                            action_import_model(state);
                        }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Exportar Nube (.ply)")) {
                            action_export_point_cloud(state);
                        }
                        ImGui::Separator();
                        if (resolved_opt) {
                            ImGui::TextDisabled("Modelos visibles (%zu)", resolved_opt->models.size());
                            for (std::size_t mi = 0; mi < resolved_opt->models.size(); ++mi) {
                                const auto& m = resolved_opt->models[mi];
                                ImGui::PushID(static_cast<int>(mi));
                                ImGui::BulletText("%s", m.asset.name.c_str());
                                const bool mdl_rgb = (!m.asset.preview.colors.empty() &&
                                                      m.asset.preview.colors.size() == m.asset.preview.vertices.size());
                                const bool mdl_uv = (!m.asset.preview.uvs.empty() &&
                                                     m.asset.preview.uvs.size() == m.asset.preview.vertices.size() &&
                                                     !m.asset.preview.texture_path.empty());
                                const bool mdl_nrm = !m.asset.preview.normal_texture_path.empty();
                                ImGui::TextDisabled("   %zu verts, %zu tris%s%s%s",
                                                    m.asset.preview.vertices.size(),
                                                    m.asset.preview.indices.size() / 3,
                                                    mdl_rgb ? " [RGB]" : "",
                                                    mdl_uv ? " [UV]" : "",
                                                    mdl_nrm ? " [NRM]" : "");
                                if (!m.asset.instance_id.empty()) {
                                    ImGui::TextColored(tc.accent_secondary, "   InstanceId: %s",
                                                       m.asset.instance_id.c_str());
                                }
                                if (!m.asset.preview.vertices.empty() && !m.asset.preview.indices.empty()) {
                                    ImGui::Indent(14.0f);
                                    if (studio_pill_button(tc, mdl_uv ? "Exportar .GLB / .OBJ / .PLY" : "Exportar .GLB / .PLY / .OBJ", false, true)) {
                                        action_export_mesh(state, &m.asset);
                                    }
                                    ImGui::Unindent(14.0f);
                                }
                                ImGui::PopID();
                            }
                        }
                        if (!state.project.groups.empty()) {
                            const auto& grp = state.project.groups[state.active_group_idx];
                            if (!grp.textures.empty()) {
                                ImGui::Separator();
                                ImGui::TextDisabled("Texturas (%zu)", grp.textures.size());
                                for (const auto& tx : grp.textures) {
                                    ImGui::BulletText("%s", tx.name.c_str());
                                }
                            }
                        }
                    }
                    end_studio_card();
                    ImGui::EndTabItem();
                }

                // ---- Tab 4: Semantic Policy Matrix ----
                if (ImGui::BeginTabItem("Reglas")) {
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
        } // end if (state.layout.show_right)

        // ==================== 4. BOTTOM FIXED PANE: PHOTO STRIP & CONSOLE (COLLAPSIBLE: F3) ====================
        if (state.layout.show_bottom) {
        ImGui::SetNextWindowPos(ImVec2(0.0f, bottom_y));
        ImGui::SetNextWindowSize(ImVec2(W, state.layout.bottom_height));
        if (ImGui::Begin("##BottomPane", nullptr, fixed_pane_flags | ImGuiWindowFlags_NoScrollbar)) {
            // Header strip with clean segmented tabs + collapse button + status message
            if (studio_pill_button(state.theme.colors, "Tira de Fotos", state.bottom_tab == 0, true)) state.bottom_tab = 0;
            ImGui::SameLine(0.0f, 4.0f);
            if (studio_pill_button(state.theme.colors, "Consola / Pipeline", state.bottom_tab == 1, true)) state.bottom_tab = 1;
            ImGui::SameLine(0.0f, 6.0f);
            if (ImGui::SmallButton("v##hide_bottom")) {
                state.layout.show_bottom = false;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Ocultar tira inferior (F3)");

            ImGui::SameLine();
            const SfmProgressSnapshot sfm_prog = state.sfm_runner.progress();
            if (sfm_prog.running) {
                const ImVec4 bar_col = (sfm_prog.job_kind == ComputeJobKind::DenseMvs)
                    ? ImVec4(0.18f, 0.72f, 0.86f, 1.0f)
                    : (sfm_prog.job_kind == ComputeJobKind::MeshReconstruct)
                        ? ImVec4(0.64f, 0.42f, 0.88f, 1.0f)
                        : (sfm_prog.job_kind == ComputeJobKind::TextureBake)
                            ? ImVec4(0.92f, 0.58f, 0.18f, 1.0f)
                            : (sfm_prog.job_kind == ComputeJobKind::IslandStitchVisual)
                                ? ImVec4(0.95f, 0.74f, 0.22f, 1.0f)
                                : (sfm_prog.job_kind == ComputeJobKind::AiSegmentGroup || sfm_prog.job_kind == ComputeJobKind::AiModelDownload)
                                    ? ImVec4(0.92f, 0.42f, 0.72f, 1.0f)
                                    : (sfm_prog.job_kind == ComputeJobKind::VideoImport)
                                        ? ImVec4(0.24f, 0.78f, 0.90f, 1.0f)
                                        : ImVec4(0.24f, 0.78f, 0.44f, 1.0f);
                const char* job_tag = (sfm_prog.job_kind == ComputeJobKind::DenseMvs)
                    ? "MVS"
                    : (sfm_prog.job_kind == ComputeJobKind::MeshReconstruct)
                        ? "Malla"
                        : (sfm_prog.job_kind == ComputeJobKind::TextureBake)
                            ? "Textura"
                            : (sfm_prog.job_kind == ComputeJobKind::IslandStitchVisual)
                                ? "Islas"
                                : (sfm_prog.job_kind == ComputeJobKind::AiSegmentGroup)
                                    ? "IA Capas"
                                    : (sfm_prog.job_kind == ComputeJobKind::AiModelDownload)
                                        ? "Descarga IA"
                                        : (sfm_prog.job_kind == ComputeJobKind::VideoImport)
                                            ? "Vídeo"
                                            : "SfM";
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram, bar_col);
                char pbuf[64];
                std::snprintf(pbuf, sizeof(pbuf), "%s %.0f%%", job_tag, sfm_prog.fraction * 100.0f);
                ImGui::ProgressBar(sfm_prog.fraction, ImVec2(145.0f, 16.0f), pbuf);
                ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::TextColored(bar_col, "%s: %s",
                                   sfm_prog.stage.c_str(), sfm_prog.detail.c_str());
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.76f, 0.24f, 0.20f, 1.0f));
                if (ImGui::SmallButton("Cancelar")) {
                    state.sfm_runner.request_cancel();
                    state.log("Solicitando cancelación del cálculo...");
                }
                ImGui::PopStyleColor();
            } else {
                const std::size_t pending_thumbs = state.tex_cache.pending_thumbnail_count();
                if (pending_thumbs > 0) {
                    ImGui::TextColored(ImVec4(0.35f, 0.85f, 1.0f, 1.0f), "|  Miniaturas: %zu pendientes...", pending_thumbs);
                    ImGui::SameLine();
                }
                ImGui::TextDisabled("|  %s", state.status_message.c_str());
            }
            ImGui::Separator();

            if (state.bottom_tab == 0) {
                // Compact Triage & Filter Bar (blurry count, threshold slider, 1-click exclude all blurry, quick filters)
                std::size_t total_c = 0, analyzed_c = 0, blurry_c = 0, excl_c = 0, prior_c = 0, unrev_c = 0;
                if (resolved_opt) {
                    total_c = resolved_opt->cameras.size();
                    for (const auto& cam : resolved_opt->cameras) {
                        const Photo* ph = state.project.find_photo(cam.photo_id);
                        if (!ph) continue;
                        if (ph->sharpness_score >= 0.0) {
                            ++analyzed_c;
                            if (ph->sharpness_score < state.blur_threshold) ++blurry_c;
                        }
                        if (ph->excluded_blurry) ++excl_c;
                        if (cam.world_prior_pose.has_value()) ++prior_c;
                        if (!ph->excluded_blurry && ph->mask_review_state != MaskReviewState::Reviewed) ++unrev_c;
                    }
                }

                auto filter_chip = [&](const char* lbl, PhotoFilter f) {
                    const bool active = (state.photo_filter == f);
                    if (studio_pill_button(state.theme.colors, lbl, active, true)) state.photo_filter = f;
                };
                char fbuf[48];
                std::snprintf(fbuf, sizeof(fbuf), "Todas (%zu)", total_c); filter_chip(fbuf, PhotoFilter::All); ImGui::SameLine();
                std::snprintf(fbuf, sizeof(fbuf), "Activas (%zu)", total_c - excl_c); filter_chip(fbuf, PhotoFilter::Active); ImGui::SameLine();
                std::snprintf(fbuf, sizeof(fbuf), "Borrosas [!] (%zu)", blurry_c); filter_chip(fbuf, PhotoFilter::Blurry); ImGui::SameLine();
                std::snprintf(fbuf, sizeof(fbuf), "Excluidas [X] (%zu)", excl_c); filter_chip(fbuf, PhotoFilter::Excluded); ImGui::SameLine();
                std::snprintf(fbuf, sizeof(fbuf), "Con Prior (%zu)", prior_c); filter_chip(fbuf, PhotoFilter::WithPrior); ImGui::SameLine();
                std::snprintf(fbuf, sizeof(fbuf), "Sin revisar (%zu)", unrev_c); filter_chip(fbuf, PhotoFilter::Unreviewed); ImGui::SameLine();

                ImGui::TextDisabled("| Nitidez:"); ImGui::SameLine();
                float thr = static_cast<float>(state.blur_threshold);
                ImGui::SetNextItemWidth(68.0f);
                if (ImGui::DragFloat("##blurthr", &thr, 2.0f, 10.0f, 500.0f, "< %.0f")) {
                    state.blur_threshold = thr;
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Excluir borrosas") && resolved_opt) {
                    push_project_undo(state, "Excluir fotos borrosas");
                    std::size_t newly = 0;
                    for (const auto& cam : resolved_opt->cameras) {
                        if (Photo* ph = state.project.find_photo(cam.photo_id)) {
                            if (ph->sharpness_score >= 0.0 && ph->sharpness_score < state.blur_threshold && !ph->excluded_blurry) {
                                ph->excluded_blurry = true;
                                ++newly;
                            }
                        }
                    }
                    state.log("Excluidas " + std::to_string(newly) + " foto(s) borrosa(s) (< " +
                              std::to_string(static_cast<int>(state.blur_threshold)) + ").");
                }
                ImGui::SameLine();
                ImGui::Checkbox("Auto-sig (X)", &state.auto_advance_on_exclude);
                ImGui::SameLine();
                ImGui::TextDisabled("(%zu/%zu analizadas | Base: %s)", analyzed_c, total_c,
                                    semantic_label_es(state.project.default_unassigned_class));

                if (ImGui::BeginChild("##PhotoStrip", ImVec2(0.0f, 0.0f), false, ImGuiWindowFlags_HorizontalScrollbar)) {
                    // Horizontal wheel scroll across hundreds of photos
                    if (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows)) {
                        const float wheel = ImGui::GetIO().MouseWheel;
                        if (std::abs(wheel) > 0.01f) {
                            ImGui::SetScrollX(std::max(0.0f, ImGui::GetScrollX() - wheel * 160.0f));
                        }
                    }

                    if (resolved_opt && !resolved_opt->cameras.empty()) {
                        const float card_w = 136.0f;
                        const float card_h = std::max(72.0f, ImGui::GetContentRegionAvail().y - 6.0f);
                        const float thumb_h = std::max(44.0f, card_h - 36.0f);
                        const std::filesystem::path proj_root_fs = path_from_utf8(state.project.root_directory);

                        std::size_t shown_cards = 0;
                        for (std::size_t i = 0; i < resolved_opt->cameras.size(); ++i) {
                            const auto& cam = resolved_opt->cameras[i];
                            Photo* mut_ph = state.project.find_photo(cam.photo_id);
                            if (!photo_matches_filter(mut_ph, cam, state.photo_filter, state.blur_threshold)) {
                                continue;
                            }
                            if (shown_cards > 0) ImGui::SameLine();
                            ++shown_cards;

                            const bool is_sel = (state.selection_kind == SelectionKind::PhotoCamera &&
                                                 i == state.selected_camera_idx);
                            const bool is_excl = (mut_ph && mut_ph->excluded_blurry);
                            const bool is_blur = (mut_ph && mut_ph->sharpness_score >= 0.0 && mut_ph->sharpness_score < state.blur_threshold);
                            const bool is_rev = (mut_ph && mut_ph->mask_review_state == MaskReviewState::Reviewed);

                            ImGui::PushID(static_cast<int>(i));
                            const StudioThemeColors& tc = state.theme.colors;
                            const ImVec4 bg_col = is_sel ? blend_color(tc.bg_card, tc.accent, tc.is_light ? 0.16f : 0.22f)
                                                : is_excl ? tc.danger_bg
                                                          : tc.bg_card;
                            const ImVec4 bd_col = is_sel ? tc.accent
                                                : is_excl ? tc.danger_fg
                                                : is_blur ? tc.warning
                                                          : tc.border_subtle;
                            ImGui::PushStyleColor(ImGuiCol_ChildBg, bg_col);
                            ImGui::PushStyleColor(ImGuiCol_Border, bd_col);

                            if (ImGui::BeginChild("##card", ImVec2(card_w, card_h), true, ImGuiWindowFlags_NoScrollbar)) {
                                if (is_sel && state.scroll_to_selected_photo) {
                                    ImGui::SetScrollHereX(0.5f);
                                }
                                const bool card_visible = ImGui::IsRectVisible(ImVec2(card_w, card_h));
                                const LoadedTexture* tex = (mut_ph && card_visible)
                                    ? state.tex_cache.get_thumbnail_lazy(*mut_ph, proj_root_fs)
                                    : nullptr;
                                if (tex && mut_ph && mut_ph->sharpness_score < 0.0 && tex->sharpness_score >= 0.0) {
                                    mut_ph->sharpness_score = tex->sharpness_score;
                                }

                                const ImVec2 thumb_pos = ImGui::GetCursorScreenPos();
                                const ImVec2 thumb_sz(card_w - 22.0f, thumb_h - 6.0f);
                                if (tex && tex->gl_id != 0) {
                                    const ImVec4 tint = is_excl ? ImVec4(0.45f, 0.36f, 0.36f, 0.85f) : ImVec4(1, 1, 1, 1);
                                    if (ImGui::ImageButton("##thumb",
                                                           static_cast<ImTextureID>(static_cast<uintptr_t>(tex->gl_id)),
                                                           thumb_sz, ImVec2(0, 0), ImVec2(1, 1), ImVec4(0, 0, 0, 0), tint)) {
                                        state.selected_camera_idx = i;
                                        state.selection_kind = SelectionKind::PhotoCamera;
                                    }
                                    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                        state.selected_camera_idx = i;
                                        state.selection_kind = SelectionKind::PhotoCamera;
                                        state.center_mode = CenterViewMode::PhotoLayers2D;
                                        state.log("Abriendo Capas 2D desde tira: " + cam.photo_name);
                                    }
                                } else {
                                    if (ImGui::Button("Cargando...", ImVec2(card_w - 16.0f, thumb_h))) {
                                        state.selected_camera_idx = i;
                                        state.selection_kind = SelectionKind::PhotoCamera;
                                    }
                                }

                                // Right-click context menu directly on any photo thumbnail
                                if (mut_ph && ImGui::BeginPopupContextItem("##card_ctx")) {
                                    if (ImGui::MenuItem(is_excl ? "Restaurar foto (incluir)" : "Excluir foto borrosa [X]")) {
                                        mut_ph->excluded_blurry = !mut_ph->excluded_blurry;
                                    }
                                    if (ImGui::MenuItem("Abrir Capas 2D")) {
                                        state.selected_camera_idx = i;
                                        state.selection_kind = SelectionKind::PhotoCamera;
                                        state.center_mode = CenterViewMode::PhotoLayers2D;
                                    }
                                    if (ImGui::MenuItem("Colocar Prior desde mi vista 3D")) {
                                        mut_ph->set_prior_pose_safe(CameraPose::look_at(
                                            glm::dvec3(state.camera.position()), glm::dvec3(state.camera.target), Provenance::Manual, 0.85));
                                        state.selected_camera_idx = i;
                                        state.selection_kind = SelectionKind::PhotoCamera;
                                        state.project.mark_dependents_dirty(cam.source_group_id);
                                    }
                                    if (mut_ph->prior_pose.has_value() && ImGui::MenuItem("Quitar Prior")) {
                                        mut_ph->prior_pose.reset();
                                        state.project.mark_dependents_dirty(cam.source_group_id);
                                    }
                                    if (ImGui::MenuItem(is_rev ? "Desmarcar Revisada" : "Marcar Revisada (OK)")) {
                                        mut_ph->mask_review_state = is_rev ? MaskReviewState::InProgress : MaskReviewState::Reviewed;
                                    }
                                    ImGui::EndPopup();
                                }

                                // Visual overlays on thumbnail (strike-through if excluded, status badges, semantic color bar)
                                ImDrawList* cdl = ImGui::GetWindowDrawList();
                                const ImVec2 tmin = thumb_pos;
                                const ImVec2 tmax(thumb_pos.x + thumb_sz.x + 6.0f, thumb_pos.y + thumb_sz.y + 6.0f);
                                if (is_excl) {
                                    cdl->AddLine(tmin, tmax, IM_COL32(235, 68, 56, 210), 2.0f);
                                    cdl->AddLine(ImVec2(tmax.x, tmin.y), ImVec2(tmin.x, tmax.y), IM_COL32(235, 68, 56, 210), 2.0f);
                                }

                                // Top-left compact status badges ([!] blurry, [P] prior, [OK] reviewed)
                                float bx = tmin.x + 3.0f;
                                const float by = tmin.y + 3.0f;
                                auto draw_badge = [&](const char* txt, ImU32 bg) {
                                    const ImVec2 ts = ImGui::CalcTextSize(txt);
                                    cdl->AddRectFilled(ImVec2(bx, by), ImVec2(bx + ts.x + 6.0f, by + 16.0f), bg, 3.0f);
                                    cdl->AddText(ImVec2(bx + 3.0f, by), IM_COL32(255, 255, 255, 255), txt);
                                    bx += ts.x + 8.0f;
                                };
                                if (is_blur) draw_badge("!", IM_COL32(230, 118, 28, 235));
                                if (cam.world_prior_pose.has_value()) draw_badge("P", IM_COL32(34, 152, 212, 235));
                                if (is_rev) draw_badge("OK", IM_COL32(42, 168, 86, 235));

                                // Mini semantic class color strip along bottom edge of thumbnail
                                if (mut_ph && mut_ph->mask_class_bitmask != 0) {
                                    float sx = tmin.x + 2.0f;
                                    const float sy = tmax.y - 5.0f;
                                    for (std::size_t ci = 0; ci < kSemanticClassCount; ++ci) {
                                        if ((mut_ph->mask_class_bitmask & (1u << ci)) == 0) continue;
                                        const glm::vec3 cc = default_color_for(static_cast<SemanticClass>(ci));
                                        cdl->AddRectFilled(ImVec2(sx, sy), ImVec2(sx + 10.0f, sy + 4.0f),
                                                           IM_COL32(static_cast<int>(cc.r * 255), static_cast<int>(cc.g * 255), static_cast<int>(cc.b * 255), 240));
                                        sx += 11.0f;
                                    }
                                }

                                // Top-right inline clickable [X] / [+] exclude toggle directly on the photo card!
                                if (mut_ph) {
                                    const ImVec2 saved_cur = ImGui::GetCursorPos();
                                    ImGui::SetCursorPos(ImVec2(card_w - 30.0f, 6.0f));
                                    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(4.0f, 1.0f));
                                    ImGui::PushStyleColor(ImGuiCol_Button, is_excl
                                        ? ImVec4(0.84f, 0.22f, 0.20f, 0.95f)
                                        : (is_blur ? ImVec4(0.86f, 0.42f, 0.14f, 0.92f) : ImVec4(0.14f, 0.16f, 0.20f, 0.78f)));
                                    if (ImGui::SmallButton(is_excl ? "+" : "X")) {
                                        mut_ph->excluded_blurry = !mut_ph->excluded_blurry;
                                        state.log(std::string(mut_ph->excluded_blurry ? "Foto excluida: " : "Foto incluida: ") + mut_ph->name);
                                    }
                                    if (ImGui::IsItemHovered()) {
                                        ImGui::SetTooltip(is_excl ? "Restaurar esta foto en SfM/textura" : "Excluir esta foto (borrosa/descartada)");
                                    }
                                    ImGui::PopStyleColor();
                                    ImGui::PopStyleVar();
                                    ImGui::SetCursorPos(saved_cur);
                                }

                                ImGui::TextUnformatted(cam.photo_name.c_str());
                            }
                            ImGui::EndChild();
                            ImGui::PopStyleColor(2);
                            ImGui::PopID();
                        }
                        state.scroll_to_selected_photo = false;
                        if (shown_cards == 0) {
                            ImGui::TextDisabled("Ninguna foto coincide con el filtro actual.");
                        }
                    } else {
                        ImGui::TextDisabled("Sin fotos en este grupo. Pulsa '+ Fotos' en el menú superior para importar.");
                    }
                }
                ImGui::EndChild();
            } else {
                if (ImGui::BeginChild("##ConsoleLogs", ImVec2(0.0f, 0.0f), false)) {
                    ImGui::TextDisabled("Archivo de log: %s", path_to_utf8(current_log_file_path()).c_str());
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
        } // end if (state.layout.show_bottom)

        // ==================== 5. FIXED DRAGGABLE SPLITTERS ====================
        if (state.layout.show_left) {
            draw_vertical_splitter("##SplitLeft", state.layout.left_width, main_y, main_h, sp,
                                   state.layout.left_width, 200.0f, W * 0.42f, false);
        }
        if (state.layout.show_right) {
            draw_vertical_splitter("##SplitRight", center_x + center_w, main_y, main_h, sp,
                                   state.layout.right_width, 260.0f, W * 0.46f, true);
        }
        if (state.layout.show_bottom) {
            draw_horizontal_splitter("##SplitBottom", 0.0f, main_y + main_h, W, sp,
                                     state.layout.bottom_height, 110.0f, (H - menu_h) * 0.42f);
        }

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
                state.sfm_runner.request_cancel();
                state.sfm_job_project_id.clear();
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
                state.selection_kind = SelectionKind::PhotoCamera;
                state.selected_guide_id.clear();
                state.gizmo_active_axis = -1;
                state.gizmo_hovered_axis = -1;
                state.alt_rotate_dragging = false;
                state.layer_editor.cached_photo_id.clear();
                state.layer_editor.draft_polygon_uv.clear();
                state.tex_cache.clear();
                state.camera.reset();
                state.undo_stack.clear();
                state.redo_stack.clear();
                state.crop_box_enabled = false;
                mark_project_saved_baseline(state);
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

        if (state.open_merge_groups_modal) {
            ImGui::OpenPopup("Fusionar Grupos (No Destructivo)");
            state.open_merge_groups_modal = false;
        }
        if (ImGui::BeginPopupModal("Fusionar Grupos (No Destructivo)", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextDisabled("Regla R-04: crea un grupo fusionado sin alterar los grupos originales.");
            ImGui::InputText("Nombre", state.merge_group_name, sizeof(state.merge_group_name));
            ImGui::Separator();
            if (state.merge_group_picks.size() != state.project.groups.size()) {
                state.merge_group_picks.assign(state.project.groups.size(), false);
            }
            int picked_cnt = 0;
            for (std::size_t gi = 0; gi < state.project.groups.size(); ++gi) {
                bool v = state.merge_group_picks[gi];
                if (ImGui::Checkbox(state.project.groups[gi].name.c_str(), &v)) {
                    state.merge_group_picks[gi] = v;
                }
                if (v) ++picked_cnt;
            }
            ImGui::Separator();
            ImGui::BeginDisabled(picked_cnt < 2);
            if (ImGui::Button("Crear Grupo Fusionado", ImVec2(165.0f, 0.0f))) {
                push_project_undo(state, "Crear grupo fusionado");
                std::vector<MergedGroupChild> children;
                for (std::size_t gi = 0; gi < state.project.groups.size(); ++gi) {
                    if (!state.merge_group_picks[gi]) continue;
                    MergedGroupChild ch;
                    ch.child_group_id = state.project.groups[gi].id;
                    ch.transform.position.x = static_cast<double>(children.size()) * 1.5;
                    ch.provenance = Provenance::Manual;
                    children.push_back(std::move(ch));
                }
                const std::string new_id = "grp-merged-" + std::to_string(state.project.groups.size() + 1);
                const std::string new_name = (std::strlen(state.merge_group_name) > 0) ? state.merge_group_name : "Escena Fusionada";
                std::string merr;
                if (Group* mg = state.project.create_merged_group(new_id, new_name, std::move(children), {}, &merr)) {
                    mg->accent_color = {0.95f, 0.72f, 0.22f};
                    state.active_group_idx = state.project.groups.size() - 1;
                    state.selected_camera_idx = 0;
                    state.log("Grupo fusionado creado (R-04): " + mg->name);
                    ImGui::CloseCurrentPopup();
                } else {
                    state.log("Error al fusionar grupos: " + merr);
                }
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button("Cancelar", ImVec2(110.0f, 0.0f))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        if (state.open_new_guide_modal) {
            ImGui::OpenPopup("Crear Guía 3D con ID");
            state.open_new_guide_modal = false;
        }
        if (ImGui::BeginPopupModal("Crear Guía 3D con ID", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextDisabled("Crea una referencia 3D semántica (no entra en la malla final).");
            ImGui::Separator();
            ImGui::InputText("Nombre", state.new_guide_name, sizeof(state.new_guide_name));
            ImGui::InputText("InstanceId (#)", state.new_guide_instance_id, sizeof(state.new_guide_instance_id));
            const char* shape_opts[] = {"Caja (Mesa / Monitor / Mueble)", "Plano (Suelo / Pared)", "Cilindro (Columna / Objeto)"};
            ImGui::Combo("Forma", &state.new_guide_shape, shape_opts, 3);
            ImGui::DragFloat3("Dimensiones X/Y/Z (m)", state.new_guide_size, 0.05f, 0.05f, 50.0f, "%.2f");
            ImGui::Checkbox("Medida exacta (fija escala métrica)", &state.new_guide_exact_scale);
            ImGui::Separator();
            if (ImGui::Button("Crear Guía 3D", ImVec2(130.0f, 0.0f))) {
                if (Group* tg = resolve_editable_atomic_group(state)) {
                    ProxyGuideObject gd;
                    gd.id = "guide-" + std::to_string(tg->environment.guide_objects.size() + 1) + "-" + std::to_string(frame_counter);
                    gd.name = std::strlen(state.new_guide_name) > 0 ? state.new_guide_name : "Guía 3D";
                    gd.instance_id = std::strlen(state.new_guide_instance_id) > 0 ? state.new_guide_instance_id : gd.id;
                    gd.shape = (state.new_guide_shape == 0) ? ProxyGuideShape::Box
                             : (state.new_guide_shape == 1) ? ProxyGuideShape::Plane
                                                            : ProxyGuideShape::Cylinder;
                    const double y_pos = (gd.shape == ProxyGuideShape::Plane)
                        ? 0.0
                        : std::max(0.0, static_cast<double>(state.new_guide_size[1]) * 0.5);
                    gd.transform.position = glm::dvec3(state.camera.target.x, y_pos, state.camera.target.z);
                    gd.transform.scale = {
                        std::max(0.05, static_cast<double>(state.new_guide_size[0])),
                        std::max(0.05, static_cast<double>(state.new_guide_size[1])),
                        std::max(0.05, static_cast<double>(state.new_guide_size[2]))};
                    gd.exact_metric_scale = state.new_guide_exact_scale;
                    gd.color = default_color_for(SemanticClass::Identified);

                    register_instance_id_if_missing(state.project, gd.instance_id, gd.name, gd.color);
                    const std::string created_id = gd.id;
                    const std::string created_label = gd.name + " (#" + gd.instance_id + ")";
                    tg->environment.guide_objects.push_back(std::move(gd));
                    state.selected_guide_id = created_id;
                    state.selection_kind = SelectionKind::GuideObject;
                    state.focus_guide_inspector_tab = true;
                    state.show_guides = true;
                    state.center_mode = CenterViewMode::Model3D;
                    state.log("Guía 3D creada: " + created_label);
                }
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("Cancelar", ImVec2(110.0f, 0.0f))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        if (state.open_video_import_modal) {
            ImGui::OpenPopup("Importar Vídeo (Fotogramas más nítidos)");
            state.open_video_import_modal = false;
        }
        if (ImGui::BeginPopupModal("Importar Vídeo (Fotogramas más nítidos)", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::Text("Vídeo: %s", path_to_utf8(state.pending_video_path.filename()).c_str());
            if (state.pending_video_meta.ok) {
                const int tot_s = static_cast<int>(std::round(state.pending_video_meta.duration_seconds));
                const int mins = tot_s / 60;
                const int secs = tot_s % 60;
                ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.96f, 1.0f),
                                   "%dx%d px  |  Duración: %d:%02d  |  ~%.0f fps",
                                   state.pending_video_meta.width,
                                   state.pending_video_meta.height,
                                   mins,
                                   secs,
                                   state.pending_video_meta.approx_fps);
            }
            ImGui::TextDisabled("Se ejecuta en segundo plano (sin congelar) eligiendo el frame más nítido de cada ventana.");
            ImGui::Separator();

            ImGui::SliderInt("Fotogramas objetivo", &state.video_target_frames, 8, 600);
            if (state.pending_video_meta.ok && state.pending_video_meta.duration_seconds > 0.5 && state.video_target_frames > 0) {
                const double sec_per_frame = state.pending_video_meta.duration_seconds / static_cast<double>(state.video_target_frames);
                ImGui::TextDisabled("Intervalo estimado: ~1 fotograma cada %.2f s (ideal 0.8 - 1.8 s para evitar islas)", sec_per_frame);
            }
            ImGui::TextDisabled("Presets:");
            ImGui::SameLine();
            if (ImGui::SmallButton("80"))  state.video_target_frames = 80;
            ImGui::SameLine();
            if (ImGui::SmallButton("150")) state.video_target_frames = 150;
            ImGui::SameLine();
            if (ImGui::SmallButton("240")) state.video_target_frames = 240;
            ImGui::SameLine();
            if (ImGui::SmallButton("360")) state.video_target_frames = 360;
            ImGui::SameLine();
            if (ImGui::SmallButton("480")) state.video_target_frames = 480;

            ImGui::Checkbox("Salto rápido por ventanas (10-20x más rápido en vídeos largos)", &state.video_fast_seek);
            if (state.video_fast_seek) {
                ImGui::SliderInt("Ráfaga anti-desenfoque / ventana", &state.video_burst_frames, 3, 16);
            }
            ImGui::DragFloat("Nitidez mínima", &state.video_min_sharpness, 1.0f, 0.0f, 150.0f, "%.0f");
            if (Group* tg_preview = resolve_editable_atomic_group(state); tg_preview && !tg_preview->photo_ids.empty()) {
                ImGui::Checkbox("Reemplazar las fotos existentes del grupo actual", &state.video_replace_group);
            }
            ImGui::Separator();
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.62f, 0.34f, 1.0f));
            if (ImGui::Button("Extraer e Importar", ImVec2(165.0f, 0.0f))) {
                if (Group* tg = resolve_editable_atomic_group(state)) {
                    std::filesystem::path base_dir = !state.current_project_path.empty()
                        ? state.current_project_path.parent_path()
                        : (!state.project.root_directory.empty()
                            ? path_from_utf8(state.project.root_directory)
                            : state.pending_video_path.parent_path());
                    const std::filesystem::path out_dir = base_dir /
                        ("video_frames_" + sanitize_filename_component(path_to_utf8(state.pending_video_path.stem())) +
                         "_" + std::to_string(state.video_target_frames) + "f");
                    VideoImportOptions vopts;
                    vopts.target_frames = state.video_target_frames;
                    vopts.min_sharpness = static_cast<double>(state.video_min_sharpness);
                    vopts.fast_seek = state.video_fast_seek;
                    vopts.burst_frames = state.video_burst_frames;
                    if (state.sfm_runner.start_video_import(
                            tg->id, state.pending_video_path, out_dir, vopts, state.video_replace_group)) {
                        state.log("[Vídeo] Iniciando extracción en segundo plano (" +
                                  std::to_string(vopts.target_frames) + " fotogramas objetivo)...");
                    } else {
                        state.log("[Vídeo] Ya hay otro proceso en ejecución.");
                    }
                }
                ImGui::CloseCurrentPopup();
            }
            ImGui::PopStyleColor();
            ImGui::SameLine();
            if (ImGui::Button("Cancelar", ImVec2(100.0f, 0.0f))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        if (state.open_confirm_exit_modal) {
            ImGui::OpenPopup("¿Guardar cambios antes de salir?");
            state.open_confirm_exit_modal = false;
        }
        if (ImGui::BeginPopupModal("¿Guardar cambios antes de salir?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::Text("Tienes cambios sin guardar en el proyecto '%s'.", state.project.name.c_str());
            if (state.sfm_runner.is_running()) {
                ImGui::TextColored(ImVec4(0.98f, 0.65f, 0.22f, 1.0f),
                                   "Aviso: hay un cálculo en curso; si sales ahora se cancelará.");
            }
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.62f, 0.34f, 1.0f));
            if (ImGui::Button("Guardar y salir", ImVec2(135.0f, 0.0f))) {
                if (action_save_project(state, false)) {
                    running = false;
                    ImGui::CloseCurrentPopup();
                }
            }
            ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.76f, 0.24f, 0.20f, 1.0f));
            if (ImGui::Button("Salir sin guardar", ImVec2(135.0f, 0.0f))) {
                running = false;
                ImGui::CloseCurrentPopup();
            }
            ImGui::PopStyleColor();
            ImGui::SameLine();
            if (ImGui::Button("Cancelar", ImVec2(100.0f, 0.0f))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        // Refresh after modals (New Project / New Group / New Guide) before 3D viewport render pass
        refresh_resolved_scene();

        // ==================== CAMERA-VIEW PHOTO OVERLAY & FLOATING HUD (Observe 1.5) ====================
        // Drawn onto ImGui::GetBackgroundDrawList() + floating HUD BEFORE ImGui::Render();
        // OpenGL draws the 3D scene FIRST and then ImGui_ImplOpenGL2_RenderDrawData composites
        // the photo overlay & HUD seamlessly on top of the exact pixel-aligned 3D render!
        std::optional<CameraPose> active_cam_view_pose;
        CameraViewFit active_cam_view_fit;
        std::string active_cam_view_name;
        if (state.center_mode == CenterViewMode::Model3D && center_3d_rect.width > 8 && center_3d_rect.height > 8) {
            const ImVec2 vp_min(static_cast<float>(center_3d_rect.x), static_cast<float>(center_3d_rect.y));
            const ImVec2 vp_max(static_cast<float>(center_3d_rect.x + center_3d_rect.width),
                                static_cast<float>(center_3d_rect.y + center_3d_rect.height));
            ImDrawList* bg_dl = ImGui::GetBackgroundDrawList();
            bg_dl->PushClipRect(vp_min, vp_max, true);

            if (state.camera_view_active && resolved_opt && !resolved_opt->cameras.empty()) {
                const auto& vcam = resolved_opt->cameras[state.selected_camera_idx];
                active_cam_view_name = vcam.photo_name;
                active_cam_view_pose = resolved_camera_view_pose(vcam);
                if (active_cam_view_pose.has_value()) {
                    const Photo* vph = state.project.find_photo(vcam.photo_id);
                    const float cam_fov_y = resolve_camera_view_fov_y_deg(state.project, vcam, vph);
                    float photo_aspect = static_cast<float>(vcam.aspect_ratio);
                    std::uint32_t photo_gl_id = 0;
                    if (vph) {
                        const LoadedTexture& ptex = state.tex_cache.get_or_load(*vph, path_from_utf8(state.project.root_directory));
                        if (ptex.width > 0 && ptex.height > 0) {
                            photo_aspect = static_cast<float>(ptex.width) / static_cast<float>(ptex.height);
                        }
                        photo_gl_id = ptex.gl_id;
                    }
                    active_cam_view_fit = compute_camera_view_fit(center_3d_rect, photo_aspect, cam_fov_y);

                    const ImVec2 p_min(active_cam_view_fit.photo_x0, active_cam_view_fit.photo_y0);
                    const ImVec2 p_max(active_cam_view_fit.photo_x1, active_cam_view_fit.photo_y1);

                    // Subtle cinema pillarbox/letterbox matte outside photo bounds
                    const ImU32 matte_col = IM_COL32(8, 10, 14, 175);
                    if (p_min.x > vp_min.x + 1.0f) {
                        bg_dl->AddRectFilled(vp_min, ImVec2(p_min.x, vp_max.y), matte_col);
                    }
                    if (p_max.x < vp_max.x - 1.0f) {
                        bg_dl->AddRectFilled(ImVec2(p_max.x, vp_min.y), vp_max, matte_col);
                    }
                    if (p_min.y > vp_min.y + 1.0f) {
                        bg_dl->AddRectFilled(vp_min, ImVec2(vp_max.x, p_min.y), matte_col);
                    }
                    if (p_max.y < vp_max.y - 1.0f) {
                        bg_dl->AddRectFilled(ImVec2(vp_min.x, p_max.y), vp_max, matte_col);
                    }

                    // Pixel-aligned real photograph overlay blended over the 3D scene
                    if (state.camera_view_photo_alpha > 0.004f && photo_gl_id != 0) {
                        const int a_u8 = std::clamp(static_cast<int>(std::lround(state.camera_view_photo_alpha * 255.0f)), 0, 255);
                        bg_dl->AddImage(
                            static_cast<ImTextureID>(static_cast<uintptr_t>(photo_gl_id)),
                            p_min,
                            p_max,
                            ImVec2(0.0f, 0.0f),
                            ImVec2(1.0f, 1.0f),
                            IM_COL32(255, 255, 255, a_u8));
                    }
                    bg_dl->AddRect(p_min, p_max, IM_COL32(95, 200, 255, 170), 0.0f, 0, 1.5f);
                }
            }

            // Compact non-interactive top-left View Mode Badge inside 3D viewport
            {
                char badge[160];
                if (state.camera_view_active) {
                    const int pct = std::clamp(static_cast<int>(std::lround(state.camera_view_photo_alpha * 100.0f)), 0, 100);
                    const char* mode_txt = (pct <= 2) ? "Modelo 3D" : ((pct >= 98) ? "Foto Real" : "Mezcla");
                    std::snprintf(badge, sizeof(badge), "VISTA CÁMARA  |  %s  |  %s (%d%%)",
                                  active_cam_view_name.empty() ? "-" : active_cam_view_name.c_str(),
                                  mode_txt, pct);
                } else {
                    std::snprintf(badge, sizeof(badge), "%s  |  %s",
                                  state.camera.orthographic ? "ORTO" : "PERSP",
                                  state.active_view_label.c_str());
                }
                const ImVec2 txt_sz = ImGui::CalcTextSize(badge);
                const ImVec2 b0(vp_min.x + 10.0f, vp_min.y + 10.0f);
                const ImVec2 b1(b0.x + txt_sz.x + 16.0f, b0.y + txt_sz.y + 8.0f);
                const ImU32 bg_c = state.camera_view_active ? IM_COL32(18, 34, 48, 210) : IM_COL32(16, 19, 25, 185);
                const ImU32 br_c = state.camera_view_active ? IM_COL32(72, 185, 245, 210) : IM_COL32(90, 100, 118, 150);
                bg_dl->AddRectFilled(b0, b1, bg_c, 5.0f);
                bg_dl->AddRect(b0, b1, br_c, 5.0f, 0, 1.0f);
                bg_dl->AddText(ImVec2(b0.x + 8.0f, b0.y + 4.0f), IM_COL32(238, 244, 252, 245), badge);
            }
            bg_dl->PopClipRect();

            // Floating bottom-center Camera-View Control HUD (Photo <-> 3D toggle, opacity & camera stepping)
            if (state.camera_view_active) {
                const StudioThemeColors& htc = state.theme.colors;
                const float hud_y = vp_max.y - 12.0f;
                const float hud_cx = 0.5f * (vp_min.x + vp_max.x);
                ImGui::SetNextWindowPos(ImVec2(hud_cx, hud_y), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
                ImGui::SetNextWindowBgAlpha(0.88f);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 7.0f));
                const ImGuiWindowFlags hud_flags =
                    ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                    ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
                if (ImGui::Begin("##CameraViewHud", nullptr, hud_flags)) {
                    if (resolved_opt && !resolved_opt->cameras.empty()) {
                        if (ImGui::SmallButton("< Ant")) {
                            step_posed_camera_in_view(state, *resolved_opt, -1);
                        }
                        ImGui::SameLine(0.0f, 4.0f);
                        ImGui::Text("%zu/%zu", state.selected_camera_idx + 1, resolved_opt->cameras.size());
                        ImGui::SameLine(0.0f, 4.0f);
                        if (ImGui::SmallButton("Sig >")) {
                            step_posed_camera_in_view(state, *resolved_opt, +1);
                        }
                        ImGui::SameLine(0.0f, 10.0f);
                    }

                    const bool is_model = (state.camera_view_photo_alpha <= 0.05f);
                    const bool is_photo = (state.camera_view_photo_alpha >= 0.95f);
                    const bool is_blend = (!is_model && !is_photo);
                    if (studio_pill_button(htc, "Modelo 3D", is_model, true)) state.camera_view_photo_alpha = 0.0f;
                    ImGui::SameLine(0.0f, 3.0f);
                    if (studio_pill_button(htc, "50%", is_blend, true)) state.camera_view_photo_alpha = 0.50f;
                    ImGui::SameLine(0.0f, 3.0f);
                    if (studio_pill_button(htc, "Foto Real", is_photo, true)) state.camera_view_photo_alpha = 1.0f;

                    if (center_3d_rect.width >= 560) {
                        ImGui::SameLine(0.0f, 8.0f);
                        ImGui::SetNextItemWidth(105.0f);
                        int alpha_pct = static_cast<int>(std::lround(state.camera_view_photo_alpha * 100.0f));
                        if (ImGui::SliderInt("##cam_alpha_hud", &alpha_pct, 0, 100, "Foto %d%%")) {
                            state.camera_view_photo_alpha = static_cast<float>(alpha_pct) * 0.01f;
                        }
                    }

                    ImGui::SameLine(0.0f, 6.0f);
                    if (studio_accent_button(htc, "Alternar (Espacio)")) {
                        state.camera_view_photo_alpha = (state.camera_view_photo_alpha > 0.05f) ? 0.0f : 1.0f;
                    }
                    if (center_3d_rect.width >= 760) {
                        ImGui::SameLine(0.0f, 6.0f);
                        ImGui::Checkbox("Vista limpia", &state.camera_view_hide_clutter);
                        if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("Oculta rejilla, trayectorias y conos de cámara para comparar solo el modelo 3D y la foto");
                        }
                    }
                    ImGui::SameLine(0.0f, 6.0f);
                    if (studio_danger_button(htc, "Salir (Esc)", ImVec2(0, 0), true)) {
                        exit_camera_view(state, true);
                    }
                    if (!active_cam_view_pose.has_value()) {
                        ImGui::TextColored(ImVec4(0.98f, 0.68f, 0.24f, 1.0f),
                                           "Esta foto no tiene pose 3D todavía — pulsa < Ant o Sig >.");
                    }
                }
                ImGui::End();
                ImGui::PopStyleVar(2);
            }
        }

        // ==================== RENDER FRAME ====================
        ImGui::Render();

        const StudioThemeColors& render_tc = state.theme.colors;
        renderer.begin_frame(draw_w, draw_h, {render_tc.bg_deep.x, render_tc.bg_deep.y, render_tc.bg_deep.z, 1.0f});

        // Render 3D Scene strictly inside the fixed Center Viewport Rect when in Model3D mode
        if (state.center_mode == CenterViewMode::Model3D && center_3d_rect.width > 8 && center_3d_rect.height > 8) {
            const ViewportRect fb_rect{
                static_cast<int>(std::round(static_cast<float>(center_3d_rect.x) * scale_x)),
                static_cast<int>(std::round(static_cast<float>(center_3d_rect.y) * scale_y)),
                std::max(1, static_cast<int>(std::round(static_cast<float>(center_3d_rect.width) * scale_x))),
                std::max(1, static_cast<int>(std::round(static_cast<float>(center_3d_rect.height) * scale_y)))
            };

            renderer.begin_viewport(fb_rect, draw_h, render_tc.viewport_bg);
            const float aspect = static_cast<float>(fb_rect.width) / static_cast<float>(fb_rect.height);
            const bool in_cam_view_render = active_cam_view_pose.has_value();
            const bool hide_cam_clutter = in_cam_view_render && state.camera_view_hide_clutter;
            if (in_cam_view_render) {
                const glm::mat4 cam_view = glm::inverse(glm::mat4(active_cam_view_pose->to_world_matrix()));
                const glm::mat4 cam_proj = glm::perspective(
                    glm::radians(active_cam_view_fit.gl_proj_fov_y_deg), aspect, 0.03f, 400.0f);
                renderer.set_camera(cam_view, cam_proj);
            } else {
                renderer.set_camera(state.camera.view_matrix(), state.camera.projection_matrix(aspect));
            }

            if (state.show_grid && !hide_cam_clutter) {
                renderer.draw_grid(12.0f, 1.0f, render_tc.grid_color);
                renderer.draw_axes(glm::mat4(1.0f), 1.4f);
            }

            if (resolved_opt) {
                const auto& scene = *resolved_opt;

                // Build active island visibility & accent-color lookup for 3D rendering
                std::unordered_set<std::string> hidden_islands;
                std::unordered_map<std::string, const SfmIsland*> photo_to_island;
                const Group* active_grp_3d = (!state.project.groups.empty())
                    ? &state.project.groups[state.active_group_idx % state.project.groups.size()]
                    : nullptr;
                if (active_grp_3d) {
                    for (const auto& isl : active_grp_3d->environment.islands) {
                        if (!isl.visible) hidden_islands.insert(isl.id);
                        for (const auto& pid : isl.photo_ids) {
                            photo_to_island[pid] = &isl;
                        }
                    }
                }

                if (state.show_point_cloud) {
                    renderer.set_viewport_exposure(state.viewport_exposure);
                    std::vector<RenderPoint> gpu_points;
                    gpu_points.reserve(scene.environment_points.size());
                    for (const auto& pt : scene.environment_points) {
                        if (!pt.island_id.empty() && hidden_islands.count(pt.island_id)) continue;
                        if (state.model_only_filter) {
                            const auto pol = state.project.effective_policy(pt.source_group_id, pt.semantic_class);
                            if (!pol.include_in_mesh) continue;
                        }
                        gpu_points.push_back({glm::vec3(pt.position), pt.color});
                    }
                    const float pt_sz = (gpu_points.size() > 15000) ? 2.8f : 4.5f;
                    renderer.draw_point_cloud(gpu_points, pt_sz);
                    renderer.set_viewport_exposure(1.0f);
                }

                // Draw distinct colored bounding boxes for SfM islands + 3D Gizmo on selected island
                if (active_grp_3d && !active_grp_3d->environment.islands.empty() && !hide_cam_clutter) {
                    static const MeshPreview island_box_mesh = build_proxy_guide_mesh(ProxyGuideShape::Box);
                    const bool multi_isl = active_grp_3d->environment.islands.size() > 1;
                    for (const auto& isl : active_grp_3d->environment.islands) {
                        if (!isl.visible) continue;
                        const bool is_sel_isl = (state.selection_kind == SelectionKind::Island &&
                                                 state.selected_island_id == isl.id);
                        if ((state.show_island_boxes && multi_isl) || is_sel_isl) {
                            const glm::dvec3 center = 0.5 * (isl.bbox_min + isl.bbox_max);
                            const glm::dvec3 extent = glm::max(isl.bbox_max - isl.bbox_min, glm::dvec3(0.4));
                            Transform3D box_tf;
                            box_tf.position = center;
                            box_tf.scale = extent;
                            const glm::vec3 box_col = is_sel_isl ? glm::vec3(1.0f, 0.90f, 0.25f) : isl.accent_color;
                            renderer.draw_mesh_wireframe(island_box_mesh.vertices, island_box_mesh.indices,
                                                         glm::mat4(box_tf.to_matrix()), box_col);
                            if (is_sel_isl) {
                                const float gizmo_len = std::clamp(state.camera.distance * 0.14f, 0.55f, 3.0f);
                                const glm::vec3 origin = glm::vec3(center);
                                if (state.gizmo_mode == GizmoMode::Rotate) {
                                    renderer.draw_rotation_gizmo(origin, gizmo_len * 0.92f, state.gizmo_hovered_axis, state.gizmo_active_axis);
                                } else if (state.gizmo_mode == GizmoMode::Scale) {
                                    renderer.draw_scale_gizmo(origin, gizmo_len, state.gizmo_hovered_axis, state.gizmo_active_axis);
                                } else {
                                    renderer.draw_translation_gizmo(origin, gizmo_len, state.gizmo_hovered_axis, state.gizmo_active_axis);
                                }
                            }
                        }
                    }
                }

                // Interactive 3D Crop Box wireframe overlay (v1.0)
                if (state.crop_box_enabled && !hide_cam_clutter) {
                    static const MeshPreview crop_box_mesh = build_proxy_guide_mesh(ProxyGuideShape::Box);
                    const glm::vec3 cb_min = glm::min(glm::vec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                                      glm::vec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
                    const glm::vec3 cb_max = glm::max(glm::vec3(state.crop_min[0], state.crop_min[1], state.crop_min[2]),
                                                      glm::vec3(state.crop_max[0], state.crop_max[1], state.crop_max[2]));
                    Transform3D ctf;
                    ctf.position = glm::dvec3(0.5f * (cb_min + cb_max));
                    ctf.scale = glm::dvec3(glm::max(cb_max - cb_min, glm::vec3(0.05f)));
                    renderer.draw_mesh_wireframe(crop_box_mesh.vertices, crop_box_mesh.indices,
                                                 glm::mat4(ctf.to_matrix()), {1.0f, 0.56f, 0.14f});
                }

                const std::filesystem::path proj_root_3d = path_from_utf8(state.project.root_directory);

                for (const auto& m : scene.models) {
                    const glm::mat4 world_m = glm::mat4(m.world_transform.to_matrix());
                    const glm::vec3 base_col = (m.asset.layer == ModelLayer::InstanceSubmesh)
                        ? glm::vec3(0.95f, 0.78f, 0.20f)
                        : glm::mix(m.source_group_color, glm::vec3(0.75f), 0.45f);
                    const bool has_vcol = (!m.asset.preview.colors.empty() &&
                                           m.asset.preview.colors.size() == m.asset.preview.vertices.size());
                    const bool has_uv = (!m.asset.preview.uvs.empty() &&
                                         m.asset.preview.uvs.size() == m.asset.preview.vertices.size() &&
                                         !m.asset.preview.texture_path.empty());
                    if (state.show_models_solid) {
                        renderer.set_viewport_exposure(state.viewport_exposure);
                        const LoadedTexture* mesh_tex = (state.show_mesh_texture && has_uv)
                            ? state.tex_cache.get_mesh_texture(m.asset.preview.texture_path, proj_root_3d)
                            : nullptr;
                        if (mesh_tex && mesh_tex->gl_id != 0) {
                            renderer.draw_mesh_textured(m.asset.preview.vertices, m.asset.preview.normals,
                                                        m.asset.preview.uvs, m.asset.preview.indices,
                                                        mesh_tex->gl_id, world_m, 1.0f);
                        } else if (has_vcol) {
                            renderer.draw_mesh_colored(m.asset.preview.vertices, m.asset.preview.normals,
                                                       m.asset.preview.colors, m.asset.preview.indices, world_m, 1.0f);
                        } else {
                            renderer.draw_mesh_shaded(m.asset.preview.vertices, m.asset.preview.indices, world_m, base_col, 0.32f);
                        }
                        renderer.set_viewport_exposure(1.0f);
                    }
                    if (state.show_models_wireframe) {
                        renderer.draw_mesh_wireframe(m.asset.preview.vertices, m.asset.preview.indices, world_m, base_col);
                    }
                }

                if (state.show_guides && !hide_cam_clutter) {
                    static const MeshPreview box_mesh = build_proxy_guide_mesh(ProxyGuideShape::Box);
                    static const MeshPreview plane_mesh = build_proxy_guide_mesh(ProxyGuideShape::Plane);
                    static const MeshPreview cyl_mesh = build_proxy_guide_mesh(ProxyGuideShape::Cylinder);

                    for (const auto& rg : scene.guides) {
                        if (!rg.guide.visible) continue;
                        const MeshPreview& gm = (rg.guide.shape == ProxyGuideShape::Box) ? box_mesh
                                              : (rg.guide.shape == ProxyGuideShape::Plane) ? plane_mesh
                                                                                           : cyl_mesh;
                        const glm::mat4 world_m = glm::mat4(rg.world_transform.to_matrix());
                        const bool is_sel = (state.selection_kind == SelectionKind::GuideObject &&
                                             state.selected_guide_id == rg.guide.id);
                        const glm::vec3 col = is_sel ? glm::vec3(1.0f, 0.90f, 0.25f) : rg.guide.color;
                        renderer.draw_mesh_shaded(gm.vertices, gm.indices, world_m, col, is_sel ? 0.28f : 0.16f);
                        renderer.draw_mesh_wireframe(gm.vertices, gm.indices, world_m, col);

                        if (is_sel) {
                            const float gizmo_len = std::clamp(state.camera.distance * 0.14f, 0.55f, 3.0f);
                            const glm::vec3 origin = glm::vec3(rg.world_transform.position);
                            if (state.gizmo_mode == GizmoMode::Rotate) {
                                renderer.draw_rotation_gizmo(origin, gizmo_len * 0.92f, state.gizmo_hovered_axis, state.gizmo_active_axis);
                            } else if (state.gizmo_mode == GizmoMode::Scale) {
                                renderer.draw_scale_gizmo(origin, gizmo_len, state.gizmo_hovered_axis, state.gizmo_active_axis);
                            } else {
                                renderer.draw_translation_gizmo(origin, gizmo_len, state.gizmo_hovered_axis, state.gizmo_active_axis);
                            }
                        }
                    }
                }

                std::vector<RenderLineVertex> links;
                if (!hide_cam_clutter) {
                for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
                    if (in_cam_view_render && i == state.selected_camera_idx) continue;
                    const auto& cam = scene.cameras[i];
                    Photo* cph = state.project.find_photo(cam.photo_id);
                    if (state.hide_excluded_in_3d && cph && cph->excluded_blurry) {
                        continue;
                    }
                    const bool is_sel = (state.selection_kind == SelectionKind::PhotoCamera &&
                                         i == state.selected_camera_idx);

                    std::uint32_t thumb_tex_id = 0;
                    if (state.show_camera_thumbnails &&
                        ((state.show_priors && cam.world_prior_pose.has_value()) ||
                         (state.show_computed && cam.world_computed_pose.has_value()))) {
                        if (cph) {
                            if (const LoadedTexture* t = state.tex_cache.get_thumbnail_lazy(*cph, proj_root_3d)) {
                                thumb_tex_id = t->gl_id;
                                if (cph->sharpness_score < 0.0 && t->sharpness_score >= 0.0) {
                                    cph->sharpness_score = t->sharpness_score;
                                }
                            }
                        }
                    }

                    const SfmIsland* cam_isl = nullptr;
                    if (auto iit = photo_to_island.find(cam.photo_id); iit != photo_to_island.end()) {
                        cam_isl = iit->second;
                    }
                    const bool isl_hidden = (cam_isl != nullptr && !cam_isl->visible);

                    if (state.show_priors && cam.world_prior_pose.has_value()) {
                        const glm::vec3 col = is_sel ? glm::vec3(1.0f, 0.88f, 0.22f) : glm::vec3(0.28f, 0.82f, 0.98f);
                        renderer.draw_camera_frustum(glm::mat4(cam.world_prior_pose->to_world_matrix()),
                                                     static_cast<float>(cam.fov_y_deg),
                                                     static_cast<float>(cam.aspect_ratio),
                                                     (is_sel ? 1.35f : 1.05f) * state.camera_frustum_scale,
                                                     col,
                                                     is_sel,
                                                     thumb_tex_id);
                        if (is_sel) {
                            const float gizmo_len = std::clamp(state.camera.distance * 0.14f, 0.55f, 3.0f);
                            const glm::vec3 origin = glm::vec3(cam.world_prior_pose->position);
                            if (state.gizmo_mode == GizmoMode::Rotate) {
                                renderer.draw_rotation_gizmo(origin, gizmo_len * 0.92f, state.gizmo_hovered_axis, state.gizmo_active_axis);
                            } else {
                                renderer.draw_translation_gizmo(origin, gizmo_len, state.gizmo_hovered_axis, state.gizmo_active_axis);
                            }
                        }
                    }
                    if (state.show_computed && cam.world_computed_pose.has_value() && !isl_hidden) {
                        const glm::vec3 base_c = cam_isl ? cam_isl->accent_color : glm::vec3(0.24f, 0.80f, 0.42f);
                        const glm::vec3 col = is_sel ? glm::vec3(1.0f, 0.92f, 0.28f) : base_c;
                        const std::uint32_t comp_tex = (!state.show_priors || !cam.world_prior_pose.has_value()) ? thumb_tex_id : 0;
                        renderer.draw_camera_frustum(glm::mat4(cam.world_computed_pose->to_world_matrix()),
                                                     static_cast<float>(cam.fov_y_deg),
                                                     static_cast<float>(cam.aspect_ratio),
                                                     (is_sel ? 1.25f : 1.0f) * state.camera_frustum_scale,
                                                     col,
                                                     false,
                                                     comp_tex);
                    }
                    if (state.show_priors && state.show_computed && !isl_hidden &&
                        cam.world_prior_pose.has_value() && cam.world_computed_pose.has_value()) {
                        const glm::vec3 lc = is_sel ? glm::vec3(1.0f, 0.84f, 0.25f) : glm::vec3(0.60f, 0.63f, 0.70f);
                        links.push_back({glm::vec3(cam.world_prior_pose->position), lc});
                        links.push_back({glm::vec3(cam.world_computed_pose->position), lc});
                    }
                }
                } // end if (!hide_cam_clutter)

                // Draw 3D Sequential Camera Trajectory Path (start=green -> mid=cyan -> end=magenta, red dashed=jump/island break)
                if (state.show_camera_trajectory && state.show_computed && !hide_cam_clutter && scene.cameras.size() >= 2) {
                    struct TrajNode {
                        std::string name;
                        std::string island_id;
                        glm::vec3 pos{0.0f};
                        std::size_t cam_idx = 0;
                    };
                    std::vector<TrajNode> nodes;
                    nodes.reserve(scene.cameras.size());
                    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
                        const auto& cam = scene.cameras[i];
                        if (!cam.world_computed_pose.has_value()) continue;
                        const Photo* cph = state.project.find_photo(cam.photo_id);
                        if (state.hide_excluded_in_3d && cph && cph->excluded_blurry) continue;
                        std::string iid;
                        if (auto iit = photo_to_island.find(cam.photo_id); iit != photo_to_island.end() && iit->second) {
                            if (!iit->second->visible) continue;
                            iid = iit->second->id;
                        }
                        nodes.push_back({cam.photo_name, std::move(iid), glm::vec3(cam.world_computed_pose->position), i});
                    }
                    if (nodes.size() >= 2) {
                        std::sort(nodes.begin(), nodes.end(), [](const TrajNode& a, const TrajNode& b) {
                            return (a.name != b.name) ? (a.name < b.name) : (a.cam_idx < b.cam_idx);
                        });
                        std::vector<float> same_island_steps;
                        same_island_steps.reserve(nodes.size());
                        for (std::size_t k = 0; k + 1 < nodes.size(); ++k) {
                            if (nodes[k].island_id == nodes[k + 1].island_id) {
                                const float d = glm::length(nodes[k + 1].pos - nodes[k].pos);
                                if (d > 1e-5f) same_island_steps.push_back(d);
                            }
                        }
                        float med_step = 0.25f;
                        if (!same_island_steps.empty()) {
                            std::nth_element(same_island_steps.begin(),
                                             same_island_steps.begin() + same_island_steps.size() / 2,
                                             same_island_steps.end());
                            med_step = same_island_steps[same_island_steps.size() / 2];
                        }
                        const float jump_thresh = std::max(med_step * 4.5f, 0.05f);
                        const std::size_t arrow_stride = (nodes.size() > 100) ? 3u : ((nodes.size() > 40) ? 2u : 1u);

                        auto traj_grad_color = [](float t) -> glm::vec3 {
                            t = std::clamp(t, 0.0f, 1.0f);
                            const glm::vec3 c0(0.18f, 0.96f, 0.48f); // Start: Emerald
                            const glm::vec3 c1(0.18f, 0.80f, 1.00f); // Mid: Cyan
                            const glm::vec3 c2(0.98f, 0.30f, 0.72f); // End: Magenta
                            return (t < 0.5f) ? glm::mix(c0, c1, t * 2.0f) : glm::mix(c1, c2, (t - 0.5f) * 2.0f);
                        };

                        std::vector<RenderLineVertex> traj_lines;
                        traj_lines.reserve(nodes.size() * 6u);
                        std::vector<RenderPoint> traj_dots;
                        traj_dots.reserve(nodes.size() + 2u);

                        const float denom = static_cast<float>(std::max<std::size_t>(1, nodes.size() - 1));
                        for (std::size_t k = 0; k < nodes.size(); ++k) {
                            const float tk = static_cast<float>(k) / denom;
                            const bool is_sel_node = (state.selection_kind == SelectionKind::PhotoCamera &&
                                                      nodes[k].cam_idx == state.selected_camera_idx);
                            if (k == 0 || k + 1 == nodes.size() || is_sel_node) {
                                traj_dots.push_back({nodes[k].pos,
                                                     is_sel_node ? glm::vec3(1.0f, 0.92f, 0.22f) : traj_grad_color(tk)});
                            }
                            if (k + 1 >= nodes.size()) break;

                            const glm::vec3 p0 = nodes[k].pos;
                            const glm::vec3 p1 = nodes[k + 1].pos;
                            const glm::vec3 dv = p1 - p0;
                            const float seg_len = glm::length(dv);
                            if (seg_len < 1e-5f) continue;

                            const bool island_jump = (nodes[k].island_id != nodes[k + 1].island_id);
                            const bool dist_jump = (seg_len > jump_thresh);
                            const bool sel_seg = (state.selection_kind == SelectionKind::PhotoCamera &&
                                                  (nodes[k].cam_idx == state.selected_camera_idx ||
                                                   nodes[k + 1].cam_idx == state.selected_camera_idx));

                            if (island_jump || dist_jump) {
                                // Dashed red warning segment where tracking jumped or crossed between islands
                                const glm::vec3 warn_c(0.98f, 0.26f, 0.22f);
                                constexpr int kDashes = 7;
                                for (int d = 0; d < kDashes; d += 2) {
                                    const float a0 = static_cast<float>(d) / static_cast<float>(kDashes);
                                    const float a1 = std::min(1.0f, static_cast<float>(d + 1) / static_cast<float>(kDashes));
                                    traj_lines.push_back({p0 + dv * a0, warn_c});
                                    traj_lines.push_back({p0 + dv * a1, warn_c});
                                }
                            } else {
                                const glm::vec3 c_a = sel_seg ? glm::vec3(1.0f, 0.90f, 0.24f) : traj_grad_color(tk);
                                const glm::vec3 c_b = sel_seg ? glm::vec3(1.0f, 0.90f, 0.24f) : traj_grad_color(static_cast<float>(k + 1) / denom);
                                traj_lines.push_back({p0, c_a});
                                traj_lines.push_back({p1, c_b});

                                // Compact directional chevron showing camera motion from frame k -> k+1
                                if (sel_seg || (k % arrow_stride == 0)) {
                                    const glm::vec3 dir = dv / seg_len;
                                    const glm::vec3 up_ref = (std::abs(dir.y) < 0.92f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                                    const glm::vec3 side = glm::normalize(glm::cross(dir, up_ref));
                                    const float head_len = std::clamp(seg_len * 0.28f, 0.015f, std::max(0.04f, med_step * 0.45f));
                                    const glm::vec3 tip = p0 + dv * 0.62f;
                                    const glm::vec3 back = tip - dir * head_len;
                                    traj_lines.push_back({tip, c_b});
                                    traj_lines.push_back({back + side * (head_len * 0.55f), c_b});
                                    traj_lines.push_back({tip, c_b});
                                    traj_lines.push_back({back - side * (head_len * 0.55f), c_b});
                                }
                            }
                        }

                        if (!traj_lines.empty()) {
                            renderer.draw_lines(traj_lines, 2.4f);
                        }
                        if (!traj_dots.empty()) {
                            renderer.draw_point_cloud(traj_dots, 9.0f);
                        }
                    }
                }

                // Draw 3D Tie Point / Control Point markers & exact metric scale bars (Observe 1.1)
                if (state.show_tie_points_3d && !hide_cam_clutter && !state.project.control_points.empty()) {
                    static const MeshPreview tp_marker_mesh = build_proxy_guide_mesh(ProxyGuideShape::Box);
                    const double marker_sz = std::clamp(static_cast<double>(state.camera.distance) * 0.016, 0.025, 0.32);
                    const glm::dquat diamond_rot = glm::angleAxis(glm::radians(45.0), glm::dvec3(0.0, 1.0, 0.0)) *
                                                   glm::angleAxis(glm::radians(35.264), glm::dvec3(1.0, 0.0, 0.0));
                    for (const auto& cp : state.project.control_points) {
                        if (!cp.world_position.has_value()) continue;
                        Transform3D mtf;
                        mtf.position = *cp.world_position;
                        mtf.rotation = diamond_rot;
                        mtf.scale = glm::dvec3(marker_sz);
                        const bool is_active_tp = (state.layer_editor.active_tie_point_id == cp.id);
                        const glm::vec3 col = is_active_tp ? glm::vec3(1.0f, 0.90f, 0.16f) : glm::vec3(0.98f, 0.24f, 0.76f);
                        const glm::mat4 wm = glm::mat4(mtf.to_matrix());
                        renderer.draw_mesh_shaded(tp_marker_mesh.vertices, tp_marker_mesh.indices, wm, col, 0.85f);
                        renderer.draw_mesh_wireframe(tp_marker_mesh.vertices, tp_marker_mesh.indices, wm, glm::vec3(1.0f));
                    }
                    for (const auto& dc : state.project.distance_constraints) {
                        const ControlPoint* a = state.project.find_control_point(dc.cp_a_id);
                        const ControlPoint* b = state.project.find_control_point(dc.cp_b_id);
                        if (a && b && a->world_position.has_value() && b->world_position.has_value()) {
                            const glm::vec3 bar_col(1.0f, 0.86f, 0.18f);
                            links.push_back({glm::vec3(*a->world_position), bar_col});
                            links.push_back({glm::vec3(*b->world_position), bar_col});
                        }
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

    state.sfm_runner.cancel_and_join();
    state.patask_bridge.stop();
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
