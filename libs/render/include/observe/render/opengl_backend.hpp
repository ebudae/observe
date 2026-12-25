#pragma once

#include "observe/render/render_backend.hpp"

namespace observe::render {

class OpenGLRenderBackend final : public IRenderBackend {
public:
    [[nodiscard]] std::string_view backend_name() const noexcept override { return "OpenGL"; }

    void begin_frame(int width, int height, const glm::vec4& clear_color) override;
    void begin_viewport(const ViewportRect& rect, int window_height, const glm::vec4& clear_color) override;
    void end_viewport() override;

    void set_camera(const glm::mat4& view, const glm::mat4& proj) override;
    void set_viewport_exposure(float exposure) override;

    void draw_grid(float half_extent, float step, const glm::vec3& color) override;
    void draw_axes(const glm::mat4& world_transform, float axis_length) override;
    void draw_translation_gizmo(const glm::vec3& origin, float length, int hovered_axis, int active_axis) override;
    void draw_rotation_gizmo(const glm::vec3& origin, float radius, int hovered_axis, int active_axis) override;
    void draw_scale_gizmo(const glm::vec3& origin, float length, int hovered_axis, int active_axis) override;
    void draw_point_cloud(const std::vector<RenderPoint>& points, float point_size) override;
    void draw_lines(const std::vector<RenderLineVertex>& line_vertices, float line_width) override;
    void draw_camera_frustum(const glm::mat4& camera_to_world,
                             float fov_y_deg,
                             float aspect_ratio,
                             float depth,
                             const glm::vec3& color,
                             bool highlight,
                             std::uint32_t preview_texture_id = 0) override;
    void draw_mesh_shaded(const std::vector<glm::vec3>& vertices,
                          const std::vector<std::uint32_t>& indices,
                          const glm::mat4& world_transform,
                          const glm::vec3& base_color,
                          float alpha = 0.85f) override;
    void draw_mesh_colored(const std::vector<glm::vec3>& vertices,
                           const std::vector<glm::vec3>& normals,
                           const std::vector<glm::vec3>& colors,
                           const std::vector<std::uint32_t>& indices,
                           const glm::mat4& world_transform,
                           float alpha = 1.0f) override;
    void draw_mesh_textured(const std::vector<glm::vec3>& vertices,
                            const std::vector<glm::vec3>& normals,
                            const std::vector<glm::vec2>& uvs,
                            const std::vector<std::uint32_t>& indices,
                            std::uint32_t texture_id,
                            const glm::mat4& world_transform,
                            float alpha = 1.0f) override;
    void draw_mesh_wireframe(const std::vector<glm::vec3>& vertices,
                             const std::vector<std::uint32_t>& indices,
                             const glm::mat4& world_transform,
                             const glm::vec3& color) override;

    void end_frame() override;

private:
    float exposure_ = 1.0f;
};

} // namespace observe::render
