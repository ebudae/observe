#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <string_view>
#include <vector>

namespace observe::render {

struct RenderPoint {
    glm::vec3 position{0.0f};
    glm::vec3 color{1.0f};
};

struct RenderLineVertex {
    glm::vec3 position{0.0f};
    glm::vec3 color{1.0f};
};

// API-agnostic 3D rendering backend interface.
// Implemented by OpenGLRenderBackend today; designed for VulkanRenderBackend in v1.0.
class IRenderBackend {
public:
    virtual ~IRenderBackend() = default;

    [[nodiscard]] virtual std::string_view backend_name() const noexcept = 0;

    virtual void begin_frame(int width, int height, const glm::vec4& clear_color) = 0;
    virtual void set_camera(const glm::mat4& view, const glm::mat4& proj) = 0;

    virtual void draw_grid(float half_extent, float step, const glm::vec3& color) = 0;
    virtual void draw_axes(const glm::mat4& world_transform, float axis_length) = 0;
    virtual void draw_point_cloud(const std::vector<RenderPoint>& points, float point_size) = 0;
    virtual void draw_lines(const std::vector<RenderLineVertex>& line_vertices, float line_width) = 0;
    virtual void draw_camera_frustum(const glm::mat4& camera_to_world,
                                     float fov_y_deg,
                                     float aspect_ratio,
                                     float depth,
                                     const glm::vec3& color,
                                     bool highlight) = 0;
    virtual void draw_mesh_wireframe(const std::vector<glm::vec3>& vertices,
                                     const std::vector<std::uint32_t>& indices,
                                     const glm::mat4& world_transform,
                                     const glm::vec3& color) = 0;

    virtual void end_frame() = 0;
};

} // namespace observe::render
