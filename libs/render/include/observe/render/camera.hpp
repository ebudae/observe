#pragma once

#include <glm/glm.hpp>

namespace observe::render {

class OrbitCamera {
public:
    glm::vec3 target{0.0f, 1.2f, 0.0f};
    float yaw_deg = -35.0f;
    float pitch_deg = 24.0f;
    float distance = 13.5f;
    float fov_y_deg = 50.0f;
    float near_plane = 0.05f;
    float far_plane = 400.0f;

    void orbit(float delta_x_px, float delta_y_px) noexcept;
    void pan(float delta_x_px, float delta_y_px) noexcept;
    void zoom(float wheel_steps) noexcept;
    void reset() noexcept;

    [[nodiscard]] glm::vec3 position() const noexcept;
    [[nodiscard]] glm::mat4 view_matrix() const noexcept;
    [[nodiscard]] glm::mat4 projection_matrix(float aspect_ratio) const noexcept;
};

} // namespace observe::render
