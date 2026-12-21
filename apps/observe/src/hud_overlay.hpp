#pragma once

#include <glm/glm.hpp>

#include <string_view>

namespace observe::app {

class HudOverlay {
public:
    void begin(int viewport_width, int viewport_height);
    void draw_panel(float x, float y, float w, float h, const glm::vec4& bg_color, const glm::vec4& border_color);
    void draw_text(float x, float y, std::string_view text, const glm::vec3& color, float scale = 1.4f);
    void end();
};

} // namespace observe::app
