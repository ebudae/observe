#include "hud_overlay.hpp"

#include "observe/core/demo_project.hpp"
#include "observe/core/pipeline.hpp"
#include "observe/core/project.hpp"
#include "observe/core/serialization.hpp"
#include "observe/render/camera.hpp"
#include "observe/render/opengl_backend.hpp"

#include <SDL2/SDL.h>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace observe::core;
using namespace observe::render;

struct ViewerState {
    Project project;
    std::size_t active_group_idx = 2; // Start on the Non-Destructive Merged group
    std::size_t selected_camera_idx = 0;

    bool show_priors = true;
    bool show_computed = true;
    bool show_point_cloud = true;
    bool show_models = true;
    bool show_grid = true;
    bool model_only_filter = false; // When true, hides classes excluded from mesh (Intermittent, Dynamic, Person, Sky)

    std::string status_message = "Demo cargada: Plaza Norte + Plaza Sur + Fusion No Destructiva";
    OrbitCamera camera;
};

std::string format_vec3(const glm::dvec3& v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "(" << v.x << ", " << v.y << ", " << v.z << ")";
    return oss.str();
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

void move_selected_prior(ViewerState& state,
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
    state.status_message = "Prior manual actualizado: " + photo->name + " " + format_vec3(pose.position);
}

} // namespace

int main(int argc, char* argv[]) {
    ViewerState state;
    bool smoke_test = false;
    std::filesystem::path project_to_load;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke-test") {
            smoke_test = true;
        } else if (arg == "--project" && i + 1 < argc) {
            project_to_load = argv[++i];
        }
    }

    if (!project_to_load.empty()) {
        std::string err;
        auto loaded = load_project_file(project_to_load, &err);
        if (!loaded.has_value()) {
            std::cerr << "Failed to load project: " << err << "\n";
            return 1;
        }
        state.project = std::move(*loaded);
        state.active_group_idx = 0;
        state.status_message = "Proyecto cargado: " + project_to_load.string();
    } else {
        state.project = create_demo_project();
        state.active_group_idx = state.project.groups.empty() ? 0 : state.project.groups.size() - 1;
    }

    if (smoke_test) {
        return run_headless_smoke_test(state.project);
    }

    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
        std::cerr << "SDL_Init failed: " << SDL_GetError() << "\n";
        return 1;
    }

    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);

    int win_w = 1360;
    int win_h = 840;
    SDL_Window* window = SDL_CreateWindow(
        "Observe 0.1 - Semantic & Prior-Guided Photogrammetry",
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

    OpenGLRenderBackend renderer;
    observe::app::HudOverlay hud;

    bool running = true;
    bool left_dragging = false;
    bool right_dragging = false;
    bool middle_dragging = false;

    while (running) {
        if (state.project.groups.empty()) {
            break;
        }
        state.active_group_idx %= state.project.groups.size();
        const Group& active_group = state.project.groups[state.active_group_idx];

        std::string resolve_err;
        auto resolved_opt = state.project.resolve_group_scene(active_group.id, &resolve_err);

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) {
                running = false;
            } else if (ev.type == SDL_WINDOWEVENT && ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED) {
                win_w = ev.window.data1;
                win_h = ev.window.data2;
            } else if (ev.type == SDL_MOUSEBUTTONDOWN) {
                if (ev.button.button == SDL_BUTTON_LEFT) left_dragging = true;
                if (ev.button.button == SDL_BUTTON_RIGHT) right_dragging = true;
                if (ev.button.button == SDL_BUTTON_MIDDLE) middle_dragging = true;
            } else if (ev.type == SDL_MOUSEBUTTONUP) {
                if (ev.button.button == SDL_BUTTON_LEFT) left_dragging = false;
                if (ev.button.button == SDL_BUTTON_RIGHT) right_dragging = false;
                if (ev.button.button == SDL_BUTTON_MIDDLE) middle_dragging = false;
            } else if (ev.type == SDL_MOUSEMOTION) {
                const SDL_Keymod mods = SDL_GetModState();
                const bool shift_held = (mods & KMOD_SHIFT) != 0;
                if (middle_dragging || (left_dragging && shift_held)) {
                    state.camera.pan(static_cast<float>(ev.motion.xrel), static_cast<float>(ev.motion.yrel));
                } else if (left_dragging || right_dragging) {
                    state.camera.orbit(static_cast<float>(ev.motion.xrel), static_cast<float>(ev.motion.yrel));
                }
            } else if (ev.type == SDL_MOUSEWHEEL) {
                state.camera.zoom(static_cast<float>(ev.wheel.y));
            } else if (ev.type == SDL_KEYDOWN) {
                const SDL_Keycode key = ev.key.keysym.sym;
                const double step = 0.25;
                const double rot_step = 5.0;

                if (key == SDLK_ESCAPE) {
                    running = false;
                } else if (key == SDLK_TAB) {
                    state.active_group_idx = (state.active_group_idx + 1) % state.project.groups.size();
                    state.selected_camera_idx = 0;
                    state.status_message = "Grupo activo: " + state.project.groups[state.active_group_idx].name;
                } else if (key >= SDLK_1 && key <= SDLK_9) {
                    const auto idx = static_cast<std::size_t>(key - SDLK_1);
                    if (idx < state.project.groups.size()) {
                        state.active_group_idx = idx;
                        state.selected_camera_idx = 0;
                        state.status_message = "Grupo activo: " + state.project.groups[idx].name;
                    }
                } else if (key == SDLK_LEFTBRACKET && resolved_opt && !resolved_opt->cameras.empty()) {
                    state.selected_camera_idx = (state.selected_camera_idx + resolved_opt->cameras.size() - 1) %
                                                resolved_opt->cameras.size();
                } else if (key == SDLK_RIGHTBRACKET && resolved_opt && !resolved_opt->cameras.empty()) {
                    state.selected_camera_idx = (state.selected_camera_idx + 1) % resolved_opt->cameras.size();
                } else if (key == SDLK_p) {
                    state.show_priors = !state.show_priors;
                } else if (key == SDLK_c) {
                    state.show_computed = !state.show_computed;
                } else if (key == SDLK_v) {
                    state.show_point_cloud = !state.show_point_cloud;
                } else if (key == SDLK_f) {
                    state.show_models = !state.show_models;
                } else if (key == SDLK_g) {
                    state.show_grid = !state.show_grid;
                } else if (key == SDLK_m) {
                    state.model_only_filter = !state.model_only_filter;
                    state.status_message = state.model_only_filter
                        ? "Filtro modelo ON: ocultando Intermitentes, Dinamicos, Personas y Cielo"
                        : "Filtro modelo OFF: mostrando todas las clases del entorno";
                } else if (key == SDLK_r) {
                    state.camera.reset();
                    state.status_message = "Camara restablecida";
                } else if (key == SDLK_s && (SDL_GetModState() & KMOD_CTRL)) {
                    std::string err;
                    if (save_project_file(state.project, "observe_workspace.observe.json", &err)) {
                        state.status_message = "Guardado en observe_workspace.observe.json";
                    } else {
                        state.status_message = "Error al guardar: " + err;
                    }
                } else if (resolved_opt) {
                    // Manual 3D repositioning of selected photo's prior pose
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

        // Re-resolve after input mutations
        resolved_opt = state.project.resolve_group_scene(state.project.groups[state.active_group_idx].id, &resolve_err);

        int draw_w = win_w;
        int draw_h = win_h;
        SDL_GL_GetDrawableSize(window, &draw_w, &draw_h);
        const float aspect = (draw_h > 0) ? (static_cast<float>(draw_w) / static_cast<float>(draw_h)) : 16.0f / 9.0f;

        renderer.begin_frame(draw_w, draw_h, {0.08f, 0.10f, 0.14f, 1.0f});
        renderer.set_camera(state.camera.view_matrix(), state.camera.projection_matrix(aspect));

        if (state.show_grid) {
            renderer.draw_grid(12.0f, 1.0f, {0.20f, 0.24f, 0.30f});
            renderer.draw_axes(glm::mat4(1.0f), 1.4f);
        }

        std::size_t rendered_points = 0;
        if (resolved_opt) {
            const auto& scene = *resolved_opt;

            // 1. Environment Geometry Point Cloud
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
                rendered_points = gpu_points.size();
                renderer.draw_point_cloud(gpu_points, 4.5f);
            }

            // 2. Preview Models (Static main + Isolated InstanceId submeshes)
            if (state.show_models) {
                for (const auto& m : scene.models) {
                    const glm::vec3 wire_col = (m.asset.layer == ModelLayer::InstanceSubmesh)
                        ? glm::vec3(0.98f, 0.84f, 0.22f)
                        : glm::mix(m.source_group_color, glm::vec3(0.85f), 0.35f);
                    renderer.draw_mesh_wireframe(m.asset.preview.vertices,
                                                 m.asset.preview.indices,
                                                 glm::mat4(m.world_transform.to_matrix()),
                                                 wire_col);
                }
            }

            // 3. Camera Frustums (Prior vs Computed)
            if (!scene.cameras.empty()) {
                state.selected_camera_idx %= scene.cameras.size();
            }

            std::vector<RenderLineVertex> prior_to_computed_links;
            for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
                const auto& cam = scene.cameras[i];
                const bool is_selected = (i == state.selected_camera_idx);

                if (state.show_priors && cam.world_prior_pose.has_value()) {
                    const glm::vec3 col = is_selected ? glm::vec3(1.0f, 0.90f, 0.22f) : glm::vec3(0.26f, 0.82f, 0.98f);
                    renderer.draw_camera_frustum(glm::mat4(cam.world_prior_pose->to_world_matrix()),
                                                 static_cast<float>(cam.fov_y_deg),
                                                 static_cast<float>(cam.aspect_ratio),
                                                 is_selected ? 0.65f : 0.48f,
                                                 col,
                                                 is_selected);
                }

                if (state.show_computed && cam.world_computed_pose.has_value()) {
                    const glm::vec3 col = is_selected ? glm::vec3(0.35f, 1.0f, 0.45f) : glm::vec3(0.24f, 0.80f, 0.42f);
                    renderer.draw_camera_frustum(glm::mat4(cam.world_computed_pose->to_world_matrix()),
                                                 static_cast<float>(cam.fov_y_deg),
                                                 static_cast<float>(cam.aspect_ratio),
                                                 0.44f,
                                                 col,
                                                 false);
                }

                if (state.show_priors && state.show_computed &&
                    cam.world_prior_pose.has_value() && cam.world_computed_pose.has_value()) {
                    const glm::vec3 link_col = is_selected ? glm::vec3(1.0f, 0.85f, 0.25f) : glm::vec3(0.65f, 0.65f, 0.72f);
                    prior_to_computed_links.push_back({glm::vec3(cam.world_prior_pose->position), link_col});
                    prior_to_computed_links.push_back({glm::vec3(cam.world_computed_pose->position), link_col});
                }
            }
            renderer.draw_lines(prior_to_computed_links, 1.3f);
        }

        // ==================== 2D HUD OVERLAY ====================
        hud.begin(draw_w, draw_h);

        // Top-left panel: Project & Groups
        const float panel_w = 430.0f;
        const float groups_h = 115.0f + static_cast<float>(state.project.groups.size()) * 20.0f;
        hud.draw_panel(14.0f, 14.0f, panel_w, groups_h, {0.06f, 0.08f, 0.11f, 0.84f}, {0.28f, 0.44f, 0.62f, 0.90f});
        hud.draw_text(26.0f, 24.0f, "OBSERVE 0.1  |  " + state.project.name, {0.95f, 0.97f, 1.0f}, 1.55f);

        const Group& cur_grp = state.project.groups[state.active_group_idx];
        const std::string kind_label = (cur_grp.kind == GroupKind::Merged)
            ? (cur_grp.dirty ? "FUSION NO DESTRUCTIVA [DIRTY]" : "FUSION NO DESTRUCTIVA")
            : "GRUPO ATOMICO";
        hud.draw_text(26.0f, 48.0f, "Modo: " + kind_label,
                      cur_grp.kind == GroupKind::Merged ? glm::vec3(0.35f, 0.95f, 0.65f) : glm::vec3(0.45f, 0.82f, 1.0f),
                      1.35f);

        const std::string stats = "Puntos entorno: " + std::to_string(rendered_points) +
                                  "  |  Camaras: " + std::to_string(resolved_opt ? resolved_opt->cameras.size() : 0) +
                                  "  |  IDs compartidos: " + std::to_string(resolved_opt ? resolved_opt->shared_instance_ids.size() : 0);
        hud.draw_text(26.0f, 70.0f, stats, {0.82f, 0.86f, 0.92f}, 1.25f);

        float gy = 96.0f;
        for (std::size_t i = 0; i < state.project.groups.size(); ++i) {
            const auto& g = state.project.groups[i];
            const bool active = (i == state.active_group_idx);
            const std::string prefix = active ? "> [" : "  [";
            const std::string line = prefix + std::to_string(i + 1) + "] " + g.name +
                                     (g.kind == GroupKind::Merged ? " (Merged)" : " (Atomic)");
            hud.draw_text(26.0f, gy, line,
                          active ? glm::vec3(1.0f, 0.90f, 0.30f) : glm::vec3(0.75f, 0.80f, 0.86f),
                          1.3f);
            gy += 20.0f;
        }

        // Bottom-left panel: Selected Photo & Semantic Regions
        if (resolved_opt && !resolved_opt->cameras.empty()) {
            const auto& cam = resolved_opt->cameras[state.selected_camera_idx];
            const Photo* photo = state.project.find_photo(cam.photo_id);
            const float bh = 162.0f;
            const float by = static_cast<float>(draw_h) - bh - 46.0f;
            hud.draw_panel(14.0f, by, 470.0f, bh, {0.06f, 0.08f, 0.11f, 0.84f}, {0.85f, 0.72f, 0.25f, 0.85f});
            hud.draw_text(26.0f, by + 12.0f,
                          "FOTO SELECCIONADA [" + std::to_string(state.selected_camera_idx + 1) + "/" +
                              std::to_string(resolved_opt->cameras.size()) + "]: " + cam.photo_name,
                          {1.0f, 0.90f, 0.32f}, 1.4f);
            hud.draw_text(26.0f, by + 34.0f, "Grupo origen: " + cam.source_group_id, {0.78f, 0.84f, 0.92f}, 1.25f);

            if (cam.world_prior_pose.has_value()) {
                hud.draw_text(26.0f, by + 54.0f,
                              "Prior (" + std::string(to_string(cam.world_prior_pose->provenance)) + "): " +
                                  format_vec3(cam.world_prior_pose->position),
                              {0.35f, 0.86f, 1.0f}, 1.25f);
            } else {
                hud.draw_text(26.0f, by + 54.0f, "Prior: (sin definir)", {0.65f, 0.65f, 0.70f}, 1.25f);
            }

            if (cam.world_computed_pose.has_value()) {
                std::ostringstream err_ss;
                err_ss << std::fixed << std::setprecision(2) << cam.world_computed_pose->reprojection_error_px;
                hud.draw_text(26.0f, by + 74.0f,
                              "Calculada: " + format_vec3(cam.world_computed_pose->position) +
                                  "  err=" + err_ss.str() + "px",
                              {0.35f, 0.92f, 0.50f}, 1.25f);
            } else {
                hud.draw_text(26.0f, by + 74.0f, "Calculada: (pendiente de calculo SfM)", {0.95f, 0.60f, 0.30f}, 1.25f);
            }

            if (photo) {
                std::string reg_summary = "Regiones (" + std::to_string(photo->regions.size()) + "): ";
                for (std::size_t r = 0; r < photo->regions.size(); ++r) {
                    if (r > 0) reg_summary += ", ";
                    reg_summary += std::string(display_name_es(photo->regions[r].semantic_class));
                    if (!photo->regions[r].instance_id.empty()) {
                        reg_summary += "#" + photo->regions[r].instance_id;
                    }
                }
                hud.draw_text(26.0f, by + 98.0f, reg_summary, {0.88f, 0.88f, 0.92f}, 1.15f);
            }

            hud.draw_text(26.0f, by + 124.0f,
                          "Mover Prior: [W/A/S/D/Q/E]  Rotar: [J/L/I/K]  Cambiar foto: [[ / ]]",
                          {0.72f, 0.78f, 0.86f}, 1.15f);
        }

        // Top-right panel: Controls & Semantic Visibility
        const float rw = 350.0f;
        const float rx = static_cast<float>(draw_w) - rw - 14.0f;
        hud.draw_panel(rx, 14.0f, rw, 212.0f, {0.06f, 0.08f, 0.11f, 0.84f}, {0.28f, 0.44f, 0.62f, 0.90f});
        hud.draw_text(rx + 12.0f, 24.0f, "CONTROLES Y CAPAS", {0.95f, 0.97f, 1.0f}, 1.4f);
        hud.draw_text(rx + 12.0f, 48.0f, "Raton Izq/Der: Orbitar | Rueda: Zoom", {0.78f, 0.83f, 0.90f}, 1.2f);
        hud.draw_text(rx + 12.0f, 66.0f, "Raton Medio / Shift+Izq: Pan | [R]: Reset", {0.78f, 0.83f, 0.90f}, 1.2f);
        hud.draw_text(rx + 12.0f, 88.0f, "[1-3 / Tab] Cambiar grupo", {0.85f, 0.90f, 0.96f}, 1.2f);
        hud.draw_text(rx + 12.0f, 108.0f, std::string("[P] Priors (Cian): ") + (state.show_priors ? "ON" : "OFF"),
                      state.show_priors ? glm::vec3(0.35f, 0.86f, 1.0f) : glm::vec3(0.55f, 0.58f, 0.62f), 1.2f);
        hud.draw_text(rx + 12.0f, 126.0f, std::string("[C] Calculadas (Verde): ") + (state.show_computed ? "ON" : "OFF"),
                      state.show_computed ? glm::vec3(0.35f, 0.92f, 0.50f) : glm::vec3(0.55f, 0.58f, 0.62f), 1.2f);
        hud.draw_text(rx + 12.0f, 144.0f, std::string("[V] Entorno puntos: ") + (state.show_point_cloud ? "ON" : "OFF"),
                      state.show_point_cloud ? glm::vec3(0.90f, 0.92f, 0.96f) : glm::vec3(0.55f, 0.58f, 0.62f), 1.2f);
        hud.draw_text(rx + 12.0f, 162.0f, std::string("[F] Mallas preview: ") + (state.show_models ? "ON" : "OFF"),
                      state.show_models ? glm::vec3(0.98f, 0.84f, 0.30f) : glm::vec3(0.55f, 0.58f, 0.62f), 1.2f);
        hud.draw_text(rx + 12.0f, 180.0f, std::string("[M] Solo modelo limpio: ") + (state.model_only_filter ? "ON" : "OFF"),
                      state.model_only_filter ? glm::vec3(0.98f, 0.60f, 0.22f) : glm::vec3(0.75f, 0.80f, 0.86f), 1.2f);
        hud.draw_text(rx + 12.0f, 198.0f, "[Ctrl+S] Guardar .observe.json", {0.78f, 0.83f, 0.90f}, 1.2f);

        // Bottom status bar
        hud.draw_panel(14.0f, static_cast<float>(draw_h) - 34.0f, static_cast<float>(draw_w) - 28.0f, 24.0f,
                       {0.05f, 0.07f, 0.10f, 0.88f}, {0.24f, 0.36f, 0.50f, 0.70f});
        hud.draw_text(24.0f, static_cast<float>(draw_h) - 27.0f, state.status_message, {0.88f, 0.94f, 1.0f}, 1.25f);

        hud.end();
        renderer.end_frame();
        SDL_GL_SwapWindow(window);
    }

    SDL_GL_DeleteContext(gl_ctx);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
