#include "observe/render/camera.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace observe::render {

void OrbitCamera::orbit(float delta_x_px, float delta_y_px) noexcept {
    yaw_deg -= delta_x_px * 0.32f;
    pitch_deg = std::clamp(pitch_deg + delta_y_px * 0.28f, -89.9f, 89.9f);
}

void OrbitCamera::pan(float delta_x_px, float delta_y_px) noexcept {
    const glm::vec3 pos = position();
    const glm::vec3 forward = glm::normalize(target - pos);
    const glm::vec3 up_ref = up_vector();
    const glm::vec3 right = glm::normalize(glm::cross(forward, up_ref));
    const glm::vec3 up = glm::normalize(glm::cross(right, forward));

    const float scale = distance * 0.0018f;
    target -= right * (delta_x_px * scale);
    target += up * (delta_y_px * scale);
}

void OrbitCamera::zoom(float wheel_steps) noexcept {
    distance *= std::pow(0.88f, wheel_steps);
    distance = std::clamp(distance, 0.25f, 220.0f);
}

void OrbitCamera::reset() noexcept {
    target = {0.0f, 1.2f, 0.0f};
    yaw_deg = -35.0f;
    pitch_deg = 24.0f;
    distance = 13.5f;
    orthographic = false;
}

void OrbitCamera::apply_preset(CameraViewPreset preset, bool set_orthographic) noexcept {
    switch (preset) {
        case CameraViewPreset::Perspective:
            yaw_deg = -35.0f;
            pitch_deg = 24.0f;
            orthographic = false;
            break;
        case CameraViewPreset::TopPlanta:
            yaw_deg = 0.0f;
            pitch_deg = 90.0f;
            orthographic = set_orthographic;
            break;
        case CameraViewPreset::BottomInferior:
            yaw_deg = 0.0f;
            pitch_deg = -90.0f;
            orthographic = set_orthographic;
            break;
        case CameraViewPreset::FrontAlzado:
            yaw_deg = 0.0f;
            pitch_deg = 0.0f;
            orthographic = set_orthographic;
            break;
        case CameraViewPreset::BackTrasero:
            yaw_deg = 180.0f;
            pitch_deg = 0.0f;
            orthographic = set_orthographic;
            break;
        case CameraViewPreset::RightPerfil:
            yaw_deg = 90.0f;
            pitch_deg = 0.0f;
            orthographic = set_orthographic;
            break;
        case CameraViewPreset::LeftIzquierdo:
            yaw_deg = -90.0f;
            pitch_deg = 0.0f;
            orthographic = set_orthographic;
            break;
    }
}

glm::vec3 OrbitCamera::position() const noexcept {
    const float yaw = glm::radians(yaw_deg);
    const float pitch = glm::radians(pitch_deg);
    const float cp = std::cos(pitch);
    const glm::vec3 offset(
        distance * cp * std::sin(yaw),
        distance * std::sin(pitch),
        distance * cp * std::cos(yaw));
    return target + offset;
}

glm::vec3 OrbitCamera::up_vector() const noexcept {
    // Exact analytical spherical tangent d(offset)/d(pitch): matches +Y for all standard angles
    // and stays unit-length & orthogonal to forward even at pitch = +-90 deg (Planta / Inferior).
    const float yaw = glm::radians(yaw_deg);
    const float pitch = glm::radians(pitch_deg);
    const float sp = std::sin(pitch);
    return glm::normalize(glm::vec3(
        -sp * std::sin(yaw),
        std::cos(pitch),
        -sp * std::cos(yaw)));
}

float OrbitCamera::ortho_half_height() const noexcept {
    return std::max(0.08f, distance * std::tan(glm::radians(fov_y_deg) * 0.5f));
}

glm::mat4 OrbitCamera::view_matrix() const noexcept {
    return glm::lookAt(position(), target, up_vector());
}

glm::mat4 OrbitCamera::projection_matrix(float aspect_ratio) const noexcept {
    const float safe_aspect = aspect_ratio > 0.01f ? aspect_ratio : 16.0f / 9.0f;
    if (orthographic) {
        const float half_h = ortho_half_height();
        const float half_w = half_h * safe_aspect;
        const float z_range = std::max(far_plane, distance * 4.0f);
        return glm::ortho(-half_w, half_w, -half_h, half_h, -z_range, z_range);
    }
    return glm::perspective(glm::radians(fov_y_deg), safe_aspect, near_plane, far_plane);
}

Ray3D OrbitCamera::screen_to_ray(float mouse_x, float mouse_y, const ViewportRect& vp) const noexcept {
    const float w = static_cast<float>(std::max(1, vp.width));
    const float h = static_cast<float>(std::max(1, vp.height));
    const float ndc_x = ((mouse_x - static_cast<float>(vp.x)) / w) * 2.0f - 1.0f;
    const float ndc_y = 1.0f - ((mouse_y - static_cast<float>(vp.y)) / h) * 2.0f;

    const glm::mat4 inv_vp = glm::inverse(projection_matrix(w / h) * view_matrix());
    glm::vec4 p_near = inv_vp * glm::vec4(ndc_x, ndc_y, -1.0f, 1.0f);
    glm::vec4 p_far = inv_vp * glm::vec4(ndc_x, ndc_y, 1.0f, 1.0f);
    if (std::abs(p_near.w) > 1e-6f) p_near /= p_near.w;
    if (std::abs(p_far.w) > 1e-6f) p_far /= p_far.w;

    const glm::vec3 orig = glm::vec3(p_near);
    const glm::vec3 dir = glm::normalize(glm::vec3(p_far) - orig);
    return {orig, dir};
}

float ray_closest_axis_param(const Ray3D& ray,
                             const glm::vec3& axis_origin,
                             const glm::vec3& axis_dir,
                             float* out_distance) noexcept {
    const glm::vec3 rd = glm::normalize(ray.direction);
    const glm::vec3 ad = glm::normalize(axis_dir);
    const glm::vec3 w0 = ray.origin - axis_origin;
    const float b = glm::dot(rd, ad);
    const float d = glm::dot(rd, w0);
    const float e = glm::dot(ad, w0);
    const float denom = 1.0f - b * b;

    float t = 0.0f;
    float s = 0.0f;
    if (denom > 1e-5f) {
        t = (e - b * d) / denom;
        s = (b * e - d) / denom;
    } else {
        t = e;
    }

    if (out_distance) {
        const glm::vec3 p_ray = ray.origin + rd * std::max(0.0f, s);
        const glm::vec3 p_axis = axis_origin + ad * t;
        *out_distance = glm::length(p_ray - p_axis);
    }
    return t;
}

float ray_distance_to_point(const Ray3D& ray,
                            const glm::vec3& point,
                            float* out_ray_t) noexcept {
    const glm::vec3 rd = glm::normalize(ray.direction);
    const float t = glm::dot(point - ray.origin, rd);
    if (out_ray_t) *out_ray_t = t;
    if (t < 0.0f) return 1e9f;
    const glm::vec3 closest = ray.origin + rd * t;
    return glm::length(point - closest);
}

bool ray_intersect_plane(const Ray3D& ray,
                         const glm::vec3& plane_origin,
                         const glm::vec3& plane_normal,
                         glm::vec3& out_hit,
                         float* out_ray_t) noexcept {
    const glm::vec3 rd = glm::normalize(ray.direction);
    const glm::vec3 pn = glm::normalize(plane_normal);
    const float denom = glm::dot(rd, pn);
    if (std::abs(denom) < 1e-5f) {
        return false;
    }
    const float t = glm::dot(plane_origin - ray.origin, pn) / denom;
    if (t < 0.0f) {
        return false;
    }
    out_hit = ray.origin + rd * t;
    if (out_ray_t) *out_ray_t = t;
    return true;
}

} // namespace observe::render
