#include "observe/render/opengl_backend.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <GL/gl.h>

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

namespace observe::render {

void OpenGLRenderBackend::begin_frame(int width, int height, const glm::vec4& clear_color) {
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, width > 0 ? width : 1, height > 0 ? height : 1);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_POINT_SMOOTH);
    glEnable(GL_LINE_SMOOTH);

    glClearColor(clear_color.r, clear_color.g, clear_color.b, clear_color.a);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

void OpenGLRenderBackend::begin_viewport(const ViewportRect& rect, int window_height, const glm::vec4& clear_color) {
    const int w = std::max(1, rect.width);
    const int h = std::max(1, rect.height);
    const int gl_y = std::max(0, window_height - (rect.y + h));

    glEnable(GL_SCISSOR_TEST);
    glScissor(rect.x, gl_y, w, h);
    glViewport(rect.x, gl_y, w, h);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glClearColor(clear_color.r, clear_color.g, clear_color.b, clear_color.a);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

void OpenGLRenderBackend::end_viewport() {
    glDisable(GL_SCISSOR_TEST);
}

void OpenGLRenderBackend::set_camera(const glm::mat4& view, const glm::mat4& proj) {
    glMatrixMode(GL_PROJECTION);
    glLoadMatrixf(glm::value_ptr(proj));

    glMatrixMode(GL_MODELVIEW);
    glLoadMatrixf(glm::value_ptr(view));
}

void OpenGLRenderBackend::draw_grid(float half_extent, float step, const glm::vec3& color) {
    if (step <= 0.0f) return;

    std::vector<RenderLineVertex> lines;
    const int count = static_cast<int>(std::floor(half_extent / step));
    lines.reserve(static_cast<std::size_t>((count * 2 + 1) * 4));

    for (int i = -count; i <= count; ++i) {
        const float p = static_cast<float>(i) * step;
        const glm::vec3 c = (i == 0) ? glm::clamp(color * 1.6f, glm::vec3(0.0f), glm::vec3(1.0f)) : color;
        lines.push_back({{-half_extent, 0.0f, p}, c});
        lines.push_back({{half_extent, 0.0f, p}, c});
        lines.push_back({{p, 0.0f, -half_extent}, c});
        lines.push_back({{p, 0.0f, half_extent}, c});
    }
    draw_lines(lines, 1.0f);
}

void OpenGLRenderBackend::draw_axes(const glm::mat4& world_transform, float axis_length) {
    const glm::vec3 o = glm::vec3(world_transform * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    const glm::vec3 x = glm::vec3(world_transform * glm::vec4(axis_length, 0.0f, 0.0f, 1.0f));
    const glm::vec3 y = glm::vec3(world_transform * glm::vec4(0.0f, axis_length, 0.0f, 1.0f));
    const glm::vec3 z = glm::vec3(world_transform * glm::vec4(0.0f, 0.0f, axis_length, 1.0f));

    const std::vector<RenderLineVertex> axes = {
        {o, {0.95f, 0.25f, 0.25f}}, {x, {0.95f, 0.25f, 0.25f}},
        {o, {0.25f, 0.92f, 0.35f}}, {y, {0.25f, 0.92f, 0.35f}},
        {o, {0.30f, 0.55f, 0.98f}}, {z, {0.30f, 0.55f, 0.98f}},
    };
    draw_lines(axes, 2.2f);
}

void OpenGLRenderBackend::draw_translation_gizmo(const glm::vec3& origin,
                                                 float length,
                                                 int hovered_axis,
                                                 int active_axis) {
    // Draw interactive X/Y/Z arrows on top of geometry so gizmo is always easy to grab
    glDisable(GL_DEPTH_TEST);

    const glm::vec3 dirs[3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    const glm::vec3 perps_a[3] = {{0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
    const glm::vec3 perps_b[3] = {{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}};
    const glm::vec3 base_cols[3] = {
        {0.96f, 0.28f, 0.28f}, // X = Red
        {0.28f, 0.94f, 0.40f}, // Y = Green
        {0.32f, 0.60f, 0.98f}  // Z = Blue
    };

    const float head_len = length * 0.22f;
    const float head_rad = length * 0.08f;

    for (int a = 0; a < 3; ++a) {
        const bool hot = (a == hovered_axis || a == active_axis);
        const glm::vec3 col = hot ? glm::vec3(1.0f, 0.92f, 0.26f) : base_cols[a];
        const glm::vec3 tip = origin + dirs[a] * length;
        const glm::vec3 base = origin + dirs[a] * (length - head_len);

        const std::vector<RenderLineVertex> shaft = {{origin, col}, {tip, col}};
        draw_lines(shaft, hot ? 4.2f : 2.8f);

        // Crisp 4-sided pyramid arrowhead
        const glm::vec3 c0 = base + perps_a[a] * head_rad;
        const glm::vec3 c1 = base + perps_b[a] * head_rad;
        const glm::vec3 c2 = base - perps_a[a] * head_rad;
        const glm::vec3 c3 = base - perps_b[a] * head_rad;

        glColor4f(col.r, col.g, col.b, 0.95f);
        glBegin(GL_TRIANGLES);
        glVertex3fv(glm::value_ptr(tip)); glVertex3fv(glm::value_ptr(c0)); glVertex3fv(glm::value_ptr(c1));
        glVertex3fv(glm::value_ptr(tip)); glVertex3fv(glm::value_ptr(c1)); glVertex3fv(glm::value_ptr(c2));
        glVertex3fv(glm::value_ptr(tip)); glVertex3fv(glm::value_ptr(c2)); glVertex3fv(glm::value_ptr(c3));
        glVertex3fv(glm::value_ptr(tip)); glVertex3fv(glm::value_ptr(c3)); glVertex3fv(glm::value_ptr(c0));
        glEnd();
    }

    glEnable(GL_DEPTH_TEST);
}

void OpenGLRenderBackend::draw_rotation_gizmo(const glm::vec3& origin,
                                              float radius,
                                              int hovered_axis,
                                              int active_axis) {
    glDisable(GL_DEPTH_TEST);

    const glm::vec3 basis_a[3] = {
        {0.0f, 1.0f, 0.0f}, // X-axis ring lies in YZ plane
        {1.0f, 0.0f, 0.0f}, // Y-axis ring lies in XZ plane
        {1.0f, 0.0f, 0.0f}  // Z-axis ring lies in XY plane
    };
    const glm::vec3 basis_b[3] = {
        {0.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, 1.0f},
        {0.0f, 1.0f, 0.0f}
    };
    const glm::vec3 base_cols[3] = {
        {0.96f, 0.28f, 0.28f}, // X = Red (Pitch)
        {0.28f, 0.94f, 0.40f}, // Y = Green (Yaw)
        {0.32f, 0.60f, 0.98f}  // Z = Blue (Roll)
    };

    constexpr int kSegs = 48;
    constexpr float kTwoPi = 6.28318530717958647692f;

    for (int a = 0; a < 3; ++a) {
        const bool hot = (a == hovered_axis || a == active_axis);
        const glm::vec3 col = hot ? glm::vec3(1.0f, 0.92f, 0.26f) : base_cols[a];
        std::vector<RenderLineVertex> ring;
        ring.reserve(static_cast<std::size_t>(kSegs) * 2u);
        for (int i = 0; i < kSegs; ++i) {
            const float t0 = (kTwoPi * static_cast<float>(i)) / static_cast<float>(kSegs);
            const float t1 = (kTwoPi * static_cast<float>(i + 1)) / static_cast<float>(kSegs);
            const glm::vec3 p0 = origin + (basis_a[a] * std::cos(t0) + basis_b[a] * std::sin(t0)) * radius;
            const glm::vec3 p1 = origin + (basis_a[a] * std::cos(t1) + basis_b[a] * std::sin(t1)) * radius;
            ring.push_back({p0, col});
            ring.push_back({p1, col});
        }
        draw_lines(ring, hot ? 4.2f : 2.4f);
    }

    glEnable(GL_DEPTH_TEST);
}

void OpenGLRenderBackend::draw_scale_gizmo(const glm::vec3& origin,
                                           float length,
                                           int hovered_axis,
                                           int active_axis) {
    glDisable(GL_DEPTH_TEST);

    const glm::vec3 dirs[3] = {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
    const glm::vec3 base_cols[3] = {
        {0.96f, 0.28f, 0.28f},
        {0.28f, 0.94f, 0.40f},
        {0.32f, 0.60f, 0.98f}
    };
    const float h = length * 0.09f;

    for (int a = 0; a < 3; ++a) {
        const bool hot = (a == hovered_axis || a == active_axis);
        const glm::vec3 col = hot ? glm::vec3(1.0f, 0.92f, 0.26f) : base_cols[a];
        const glm::vec3 tip = origin + dirs[a] * length;
        draw_lines({{origin, col}, {tip, col}}, hot ? 4.2f : 2.8f);

        // Little cube handle at the end of the scale shaft
        const glm::vec3 p000 = tip + glm::vec3(-h, -h, -h);
        const glm::vec3 p100 = tip + glm::vec3( h, -h, -h);
        const glm::vec3 p110 = tip + glm::vec3( h,  h, -h);
        const glm::vec3 p010 = tip + glm::vec3(-h,  h, -h);
        const glm::vec3 p001 = tip + glm::vec3(-h, -h,  h);
        const glm::vec3 p101 = tip + glm::vec3( h, -h,  h);
        const glm::vec3 p111 = tip + glm::vec3( h,  h,  h);
        const glm::vec3 p011 = tip + glm::vec3(-h,  h,  h);

        glColor4f(col.r, col.g, col.b, 0.95f);
        glBegin(GL_QUADS);
        glVertex3fv(glm::value_ptr(p001)); glVertex3fv(glm::value_ptr(p101)); glVertex3fv(glm::value_ptr(p111)); glVertex3fv(glm::value_ptr(p011));
        glVertex3fv(glm::value_ptr(p000)); glVertex3fv(glm::value_ptr(p010)); glVertex3fv(glm::value_ptr(p110)); glVertex3fv(glm::value_ptr(p100));
        glVertex3fv(glm::value_ptr(p010)); glVertex3fv(glm::value_ptr(p011)); glVertex3fv(glm::value_ptr(p111)); glVertex3fv(glm::value_ptr(p110));
        glVertex3fv(glm::value_ptr(p000)); glVertex3fv(glm::value_ptr(p100)); glVertex3fv(glm::value_ptr(p101)); glVertex3fv(glm::value_ptr(p001));
        glVertex3fv(glm::value_ptr(p100)); glVertex3fv(glm::value_ptr(p110)); glVertex3fv(glm::value_ptr(p111)); glVertex3fv(glm::value_ptr(p101));
        glVertex3fv(glm::value_ptr(p000)); glVertex3fv(glm::value_ptr(p001)); glVertex3fv(glm::value_ptr(p011)); glVertex3fv(glm::value_ptr(p010));
        glEnd();
    }

    glEnable(GL_DEPTH_TEST);
}

// OpenGL 1.3 texture-env combine constants (not always defined in Windows SDK GL/gl.h)
#ifndef GL_COMBINE
#define GL_COMBINE 0x8570
#endif
#ifndef GL_COMBINE_RGB
#define GL_COMBINE_RGB 0x8571
#endif
#ifndef GL_RGB_SCALE
#define GL_RGB_SCALE 0x8573
#endif
#ifndef GL_SOURCE0_RGB
#define GL_SOURCE0_RGB 0x8580
#endif
#ifndef GL_SOURCE1_RGB
#define GL_SOURCE1_RGB 0x8581
#endif
#ifndef GL_PRIMARY_COLOR
#define GL_PRIMARY_COLOR 0x8577
#endif

void OpenGLRenderBackend::set_viewport_exposure(float exposure) {
    exposure_ = std::clamp(exposure, 0.35f, 3.8f);
}

void OpenGLRenderBackend::draw_point_cloud(const std::vector<RenderPoint>& points, float point_size) {
    if (points.empty()) return;

    glPointSize(point_size);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);

    if (std::abs(exposure_ - 1.0f) > 0.01f) {
        std::vector<RenderPoint> boosted;
        boosted.reserve(points.size());
        for (const auto& p : points) {
            boosted.push_back({p.position, glm::clamp(p.color * exposure_, glm::vec3(0.0f), glm::vec3(1.0f))});
        }
        glVertexPointer(3, GL_FLOAT, static_cast<GLsizei>(sizeof(RenderPoint)), &boosted[0].position);
        glColorPointer(3, GL_FLOAT, static_cast<GLsizei>(sizeof(RenderPoint)), &boosted[0].color);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(boosted.size()));
    } else {
        glVertexPointer(3, GL_FLOAT, static_cast<GLsizei>(sizeof(RenderPoint)), &points[0].position);
        glColorPointer(3, GL_FLOAT, static_cast<GLsizei>(sizeof(RenderPoint)), &points[0].color);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(points.size()));
    }

    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
}

void OpenGLRenderBackend::draw_lines(const std::vector<RenderLineVertex>& line_vertices, float line_width) {
    if (line_vertices.size() < 2) return;

    glLineWidth(line_width);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);

    glVertexPointer(3, GL_FLOAT, static_cast<GLsizei>(sizeof(RenderLineVertex)), &line_vertices[0].position);
    glColorPointer(3, GL_FLOAT, static_cast<GLsizei>(sizeof(RenderLineVertex)), &line_vertices[0].color);
    glDrawArrays(GL_LINES, 0, static_cast<GLsizei>(line_vertices.size()));

    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
}

void OpenGLRenderBackend::draw_camera_frustum(const glm::mat4& camera_to_world,
                                              float fov_y_deg,
                                              float aspect_ratio,
                                              float depth,
                                              const glm::vec3& color,
                                              bool highlight,
                                              std::uint32_t preview_texture_id) {
    const float half_h = depth * std::tan(glm::radians(fov_y_deg) * 0.5f);
    const float half_w = half_h * (aspect_ratio > 0.1f ? aspect_ratio : 1.5f);

    const auto xform = [&](float lx, float ly, float lz) {
        return glm::vec3(camera_to_world * glm::vec4(lx, ly, lz, 1.0f));
    };

    const glm::vec3 origin = xform(0.0f, 0.0f, 0.0f);
    const glm::vec3 tl = xform(-half_w,  half_h, -depth);
    const glm::vec3 tr = xform( half_w,  half_h, -depth);
    const glm::vec3 br = xform( half_w, -half_h, -depth);
    const glm::vec3 bl = xform(-half_w, -half_h, -depth);
    const glm::vec3 up_tip = xform(0.0f, half_h * 1.35f, -depth);
    const glm::vec3 up_l = xform(-half_w * 0.25f, half_h, -depth);
    const glm::vec3 up_r = xform( half_w * 0.25f, half_h, -depth);

    // Optional photo thumbnail mapped onto the frustum image plane
    if (preview_texture_id != 0) {
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(preview_texture_id));
        glColor4f(1.0f, 1.0f, 1.0f, highlight ? 0.96f : 0.82f);
        glBegin(GL_QUADS);
        glTexCoord2f(0.0f, 0.0f); glVertex3fv(glm::value_ptr(tl));
        glTexCoord2f(1.0f, 0.0f); glVertex3fv(glm::value_ptr(tr));
        glTexCoord2f(1.0f, 1.0f); glVertex3fv(glm::value_ptr(br));
        glTexCoord2f(0.0f, 1.0f); glVertex3fv(glm::value_ptr(bl));
        glEnd();
        glBindTexture(GL_TEXTURE_2D, 0);
        glDisable(GL_TEXTURE_2D);
    }

    const std::vector<RenderLineVertex> lines = {
        {origin, color}, {tl, color},
        {origin, color}, {tr, color},
        {origin, color}, {br, color},
        {origin, color}, {bl, color},
        {tl, color}, {tr, color},
        {tr, color}, {br, color},
        {br, color}, {bl, color},
        {bl, color}, {tl, color},
        {up_l, color}, {up_tip, color},
        {up_r, color}, {up_tip, color},
    };
    draw_lines(lines, highlight ? 2.6f : 1.5f);
}

void OpenGLRenderBackend::draw_mesh_shaded(const std::vector<glm::vec3>& vertices,
                                           const std::vector<std::uint32_t>& indices,
                                           const glm::mat4& world_transform,
                                           const glm::vec3& base_color,
                                           float alpha) {
    if (vertices.empty() || indices.size() < 3) return;

    const glm::vec3 light_dir = glm::normalize(glm::vec3(0.45f, 0.80f, 0.35f));

    const bool translucent = (alpha < 0.99f);
    if (translucent) {
        glDepthMask(GL_FALSE);
    }

    glBegin(GL_TRIANGLES);
    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        const auto i0 = indices[i];
        const auto i1 = indices[i + 1];
        const auto i2 = indices[i + 2];
        if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) continue;

        const glm::vec3 v0 = glm::vec3(world_transform * glm::vec4(vertices[i0], 1.0f));
        const glm::vec3 v1 = glm::vec3(world_transform * glm::vec4(vertices[i1], 1.0f));
        const glm::vec3 v2 = glm::vec3(world_transform * glm::vec4(vertices[i2], 1.0f));

        glm::vec3 n = glm::cross(v1 - v0, v2 - v0);
        const float len = glm::length(n);
        const float ndotl = (len > 1e-6f) ? std::abs(glm::dot(n / len, light_dir)) : 0.6f;
        const float shade = 0.38f + 0.62f * ndotl;
        const glm::vec3 c = glm::clamp(base_color * shade, glm::vec3(0.0f), glm::vec3(1.0f));

        glColor4f(c.r, c.g, c.b, alpha);
        glVertex3fv(glm::value_ptr(v0));
        glVertex3fv(glm::value_ptr(v1));
        glVertex3fv(glm::value_ptr(v2));
    }
    glEnd();

    if (translucent) {
        glDepthMask(GL_TRUE);
    }
}

void OpenGLRenderBackend::draw_mesh_colored(const std::vector<glm::vec3>& vertices,
                                            const std::vector<glm::vec3>& normals,
                                            const std::vector<glm::vec3>& colors,
                                            const std::vector<std::uint32_t>& indices,
                                            const glm::mat4& world_transform,
                                            float alpha) {
    if (vertices.empty() || indices.size() < 3) return;
    if (colors.size() != vertices.size()) {
        draw_mesh_shaded(vertices, indices, world_transform, {0.72f, 0.76f, 0.82f}, alpha);
        return;
    }

    const std::size_t nv = vertices.size();
    const glm::mat3 m3(world_transform);
    const float det = glm::determinant(m3);
    const glm::mat3 normal_mat = (std::abs(det) > 1e-8f) ? glm::transpose(glm::inverse(m3)) : m3;
    const glm::vec3 key_dir = glm::normalize(glm::vec3(0.42f, 0.82f, 0.38f));
    const glm::vec3 fill_dir = glm::normalize(glm::vec3(-0.65f, 0.40f, -0.64f));

    // Smooth per-vertex normals (use precomputed mesh normals when available, else compute area-weighted once)
    std::vector<glm::vec3> smooth_n;
    const std::vector<glm::vec3>* n_ptr = nullptr;
    if (normals.size() == nv) {
        n_ptr = &normals;
    } else {
        smooth_n.assign(nv, glm::vec3(0.0f));
        for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
            const auto i0 = indices[i];
            const auto i1 = indices[i + 1];
            const auto i2 = indices[i + 2];
            if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
            const glm::vec3 fn = glm::cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0]);
            smooth_n[i0] += fn;
            smooth_n[i1] += fn;
            smooth_n[i2] += fn;
        }
        for (auto& n : smooth_n) {
            const float l = glm::length(n);
            n = (l > 1e-7f) ? (n / l) : glm::vec3(0.0f, 1.0f, 0.0f);
        }
        n_ptr = &smooth_n;
    }

    // Studio Gouraud shading: clear 3D curvature & depth cues while preserving authentic photo colors
    std::vector<glm::vec4> shaded_rgba(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        glm::vec3 wn = normal_mat * (*n_ptr)[i];
        const float wl = glm::length(wn);
        wn = (wl > 1e-6f) ? (wn / wl) : glm::vec3(0.0f, 1.0f, 0.0f);
        const float kd = glm::dot(wn, key_dir);
        const float fd = glm::dot(wn, fill_dir);
        const float key = std::max(0.0f, kd) + 0.18f * std::max(0.0f, -kd);
        const float fill = std::max(0.0f, fd) + 0.12f * std::max(0.0f, -fd);
        const float hemi = 0.5f + 0.5f * wn.y;
        const float shade = std::clamp(0.46f + 0.42f * key + 0.14f * fill + 0.12f * hemi, 0.42f, 1.08f) * exposure_;
        const glm::vec3 c = glm::clamp(colors[i] * shade, glm::vec3(0.0f), glm::vec3(1.0f));
        shaded_rgba[i] = glm::vec4(c, alpha);
    }

    const bool translucent = (alpha < 0.99f);
    if (translucent) {
        glDepthMask(GL_FALSE);
    }

    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.0f, 1.0f);
    glPushMatrix();
    glMultMatrixf(glm::value_ptr(world_transform));
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);

    glVertexPointer(3, GL_FLOAT, 0, vertices.data());
    glColorPointer(4, GL_FLOAT, 0, shaded_rgba.data());
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indices.size()), GL_UNSIGNED_INT, indices.data());

    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glPopMatrix();
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (translucent) {
        glDepthMask(GL_TRUE);
    }
}

void OpenGLRenderBackend::draw_mesh_textured(const std::vector<glm::vec3>& vertices,
                                             const std::vector<glm::vec3>& normals,
                                             const std::vector<glm::vec2>& uvs,
                                             const std::vector<std::uint32_t>& indices,
                                             std::uint32_t texture_id,
                                             const glm::mat4& world_transform,
                                             float alpha) {
    if (vertices.empty() || indices.size() < 3) return;
    if (texture_id == 0 || uvs.size() != vertices.size()) {
        draw_mesh_shaded(vertices, indices, world_transform, {0.72f, 0.76f, 0.82f}, alpha);
        return;
    }

    const std::size_t nv = vertices.size();
    const glm::mat3 m3(world_transform);
    const float det = glm::determinant(m3);
    const glm::mat3 normal_mat = (std::abs(det) > 1e-8f) ? glm::transpose(glm::inverse(m3)) : m3;
    const glm::vec3 key_dir = glm::normalize(glm::vec3(0.42f, 0.82f, 0.38f));
    const glm::vec3 fill_dir = glm::normalize(glm::vec3(-0.65f, 0.40f, -0.64f));

    std::vector<glm::vec3> smooth_n;
    const std::vector<glm::vec3>* n_ptr = nullptr;
    if (normals.size() == nv) {
        n_ptr = &normals;
    } else {
        smooth_n.assign(nv, glm::vec3(0.0f));
        for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
            const auto i0 = indices[i];
            const auto i1 = indices[i + 1];
            const auto i2 = indices[i + 2];
            if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
            const glm::vec3 fn = glm::cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0]);
            smooth_n[i0] += fn;
            smooth_n[i1] += fn;
            smooth_n[i2] += fn;
        }
        for (auto& n : smooth_n) {
            const float l = glm::length(n);
            n = (l > 1e-7f) ? (n / l) : glm::vec3(0.0f, 1.0f, 0.0f);
        }
        n_ptr = &smooth_n;
    }

    // Gentle studio lighting modulation + hardware GL_RGB_SCALE exposure boost (up to 4x for low-light scans)
    const bool use_hw_scale = (exposure_ > 1.01f);
    const float hw_scale = use_hw_scale ? 4.0f : 1.0f;
    const float exp_factor = exposure_ / hw_scale;
    std::vector<glm::vec4> light_rgba(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        glm::vec3 wn = normal_mat * (*n_ptr)[i];
        const float wl = glm::length(wn);
        wn = (wl > 1e-6f) ? (wn / wl) : glm::vec3(0.0f, 1.0f, 0.0f);
        const float kd = glm::dot(wn, key_dir);
        const float fd = glm::dot(wn, fill_dir);
        const float key = std::max(0.0f, kd) + 0.25f * std::max(0.0f, -kd);
        const float fill = std::max(0.0f, fd) + 0.18f * std::max(0.0f, -fd);
        const float hemi = 0.5f + 0.5f * wn.y;
        const float shade = std::clamp(
            std::clamp(0.70f + 0.24f * key + 0.08f * fill + 0.06f * hemi, 0.66f, 1.05f) * exp_factor,
            0.0f, 1.0f);
        light_rgba[i] = glm::vec4(shade, shade, shade, alpha);
    }

    const bool translucent = (alpha < 0.99f);
    if (translucent) {
        glDepthMask(GL_FALSE);
    }

    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.0f, 1.0f);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(texture_id));
    if (use_hw_scale) {
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_COMBINE);
        glTexEnvi(GL_TEXTURE_ENV, GL_COMBINE_RGB, GL_MODULATE);
        glTexEnvi(GL_TEXTURE_ENV, GL_SOURCE0_RGB, GL_TEXTURE);
        glTexEnvi(GL_TEXTURE_ENV, GL_SOURCE1_RGB, GL_PRIMARY_COLOR);
        glTexEnvf(GL_TEXTURE_ENV, GL_RGB_SCALE, hw_scale);
    } else {
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    }

    glPushMatrix();
    glMultMatrixf(glm::value_ptr(world_transform));
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);

    glVertexPointer(3, GL_FLOAT, 0, vertices.data());
    glTexCoordPointer(2, GL_FLOAT, 0, uvs.data());
    glColorPointer(4, GL_FLOAT, 0, light_rgba.data());
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indices.size()), GL_UNSIGNED_INT, indices.data());

    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_TEXTURE_COORD_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glPopMatrix();

    if (use_hw_scale) {
        glTexEnvf(GL_TEXTURE_ENV, GL_RGB_SCALE, 1.0f);
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    glDisable(GL_TEXTURE_2D);
    glDisable(GL_POLYGON_OFFSET_FILL);

    if (translucent) {
        glDepthMask(GL_TRUE);
    }
}

void OpenGLRenderBackend::draw_mesh_wireframe(const std::vector<glm::vec3>& vertices,
                                              const std::vector<std::uint32_t>& indices,
                                              const glm::mat4& world_transform,
                                              const glm::vec3& color) {
    if (vertices.empty() || indices.size() < 3) return;

    std::vector<RenderLineVertex> edges;
    edges.reserve((indices.size() / 3) * 6);

    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
        const auto i0 = indices[i];
        const auto i1 = indices[i + 1];
        const auto i2 = indices[i + 2];
        if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) continue;

        const glm::vec3 v0 = glm::vec3(world_transform * glm::vec4(vertices[i0], 1.0f));
        const glm::vec3 v1 = glm::vec3(world_transform * glm::vec4(vertices[i1], 1.0f));
        const glm::vec3 v2 = glm::vec3(world_transform * glm::vec4(vertices[i2], 1.0f));

        edges.push_back({v0, color}); edges.push_back({v1, color});
        edges.push_back({v1, color}); edges.push_back({v2, color});
        edges.push_back({v2, color}); edges.push_back({v0, color});
    }

    draw_lines(edges, 1.2f);
}

void OpenGLRenderBackend::end_frame() {
    glFlush();
}

} // namespace observe::render
