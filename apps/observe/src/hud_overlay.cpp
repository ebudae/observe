#include "hud_overlay.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <GL/gl.h>

#include <stb_easy_font.h>

#include <string>
#include <vector>

namespace observe::app {

void HudOverlay::begin(int viewport_width, int viewport_height) {
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    glOrtho(0.0, static_cast<double>(viewport_width > 0 ? viewport_width : 1),
            static_cast<double>(viewport_height > 0 ? viewport_height : 1), 0.0,
            -1.0, 1.0);

    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();
}

void HudOverlay::draw_panel(float x,
                            float y,
                            float w,
                            float h,
                            const glm::vec4& bg_color,
                            const glm::vec4& border_color) {
    glColor4f(bg_color.r, bg_color.g, bg_color.b, bg_color.a);
    glBegin(GL_QUADS);
    glVertex2f(x, y);
    glVertex2f(x + w, y);
    glVertex2f(x + w, y + h);
    glVertex2f(x, y + h);
    glEnd();

    glLineWidth(1.0f);
    glColor4f(border_color.r, border_color.g, border_color.b, border_color.a);
    glBegin(GL_LINE_LOOP);
    glVertex2f(x, y);
    glVertex2f(x + w, y);
    glVertex2f(x + w, y + h);
    glVertex2f(x, y + h);
    glEnd();
}

void HudOverlay::draw_text(float x, float y, std::string_view text, const glm::vec3& color, float scale) {
    if (text.empty()) return;

    std::string owned(text);
    // stb_easy_font writes 4 vertices * 16 bytes per quad; reserve generous buffer
    std::vector<char> buffer(owned.size() * 270 + 1024);
    const int num_quads = stb_easy_font_print(0.0f, 0.0f, owned.data(), nullptr,
                                              buffer.data(), static_cast<int>(buffer.size()));
    if (num_quads <= 0) return;

    glPushMatrix();
    glTranslatef(x, y, 0.0f);
    glScalef(scale, scale, 1.0f);
    glColor3f(color.r, color.g, color.b);

    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, 16, buffer.data());
    glDrawArrays(GL_QUADS, 0, num_quads * 4);
    glDisableClientState(GL_VERTEX_ARRAY);

    glPopMatrix();
}

void HudOverlay::end() {
    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glEnable(GL_DEPTH_TEST);
}

} // namespace observe::app
