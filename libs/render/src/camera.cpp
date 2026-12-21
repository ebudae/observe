#include "observe/render/camera.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>

namespace observe::render {

void OrbitCamera::orbit(float delta_x_px, float delta_y_px) noexcept {
    yaw_deg -= delta_x_px * 0.32f;
    pitch_deg = std::clamp(pitch_deg + delta_y_px * 0.28f, -85.0f, 85.0f);
}

void OrbitCamera::pan(float delta_x_px, float delta_y_px) noexcept {
    const glm::vec3 pos = position();
    const glm::vec3 forward = glm::normalize(target - pos);
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    const glm::vec3 up = glm::normalize(glm::cross(right, forward));

    const float scale = distance * 0.0018f;
    target -= right * (delta_x_px * scale);
    target += up * (delta_y_px * scale);
}

void OrbitCamera::zoom(float wheel_steps) noexcept {
    distance *= std::pow(0.88f, wheel_steps);
    distance = std::clamp(distance, 1.0f, 180.0f);
}

void OrbitCamera::reset() noexcept {
    target = {0.0f, 1.2f, 0.0f};
    yaw_deg = -35.0f;
    pitch_deg = 24.0f;
    distance = 13.5f;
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

glm::mat4 OrbitCamera::view_matrix() const noexcept {
    return glm::lookAt(position(), target, glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 OrbitCamera::projection_matrix(float aspect_ratio) const noexcept {
    const float safe_aspect = aspect_ratio > 0.01f ? aspect_ratio : 16.0f / 9.0f;
    return glm::perspective(glm::radians(fov_y_deg), safe_aspect, near_plane, far_plane);
}

} // namespace observe::render
