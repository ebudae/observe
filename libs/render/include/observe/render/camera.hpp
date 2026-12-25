#pragma once

#include "observe/render/render_backend.hpp"

#include <glm/glm.hpp>

namespace observe::render {

struct Ray3D {
    glm::vec3 origin{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
};

enum class CameraViewPreset {
    Perspective = 0,
    TopPlanta = 1,
    BottomInferior = 2,
    FrontAlzado = 3,
    BackTrasero = 4,
    RightPerfil = 5,
    LeftIzquierdo = 6
};

class OrbitCamera {
public:
    glm::vec3 target{0.0f, 1.2f, 0.0f};
    float yaw_deg = -35.0f;
    float pitch_deg = 24.0f;
    float distance = 13.5f;
    float fov_y_deg = 50.0f;
    float near_plane = 0.05f;
    float far_plane = 400.0f;
    bool orthographic = false;

    void orbit(float delta_x_px, float delta_y_px) noexcept;
    void pan(float delta_x_px, float delta_y_px) noexcept;
    void zoom(float wheel_steps) noexcept;
    void reset() noexcept;
    void apply_preset(CameraViewPreset preset, bool set_orthographic = true) noexcept;

    [[nodiscard]] glm::vec3 position() const noexcept;
    [[nodiscard]] glm::vec3 up_vector() const noexcept;
    [[nodiscard]] float ortho_half_height() const noexcept;
    [[nodiscard]] glm::mat4 view_matrix() const noexcept;
    [[nodiscard]] glm::mat4 projection_matrix(float aspect_ratio) const noexcept;
    [[nodiscard]] Ray3D screen_to_ray(float mouse_x, float mouse_y, const ViewportRect& vp) const noexcept;
};

// Computes closest parameter t along axis (axis_origin + t * axis_dir) to ray, and optionally perpendicular distance.
[[nodiscard]] float ray_closest_axis_param(const Ray3D& ray,
                                           const glm::vec3& axis_origin,
                                           const glm::vec3& axis_dir,
                                           float* out_distance = nullptr) noexcept;

// Computes shortest distance from ray to a 3D point (for picking camera frustums in 3D).
[[nodiscard]] float ray_distance_to_point(const Ray3D& ray,
                                          const glm::vec3& point,
                                          float* out_ray_t = nullptr) noexcept;

// Intersects ray with a 3D plane (plane_origin, plane_normal). Returns true if hit in front of ray origin.
[[nodiscard]] bool ray_intersect_plane(const Ray3D& ray,
                                       const glm::vec3& plane_origin,
                                       const glm::vec3& plane_normal,
                                       glm::vec3& out_hit,
                                       float* out_ray_t = nullptr) noexcept;

} // namespace observe::render
