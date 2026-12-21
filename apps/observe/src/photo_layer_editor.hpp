#pragma once

#include "asset_importers.hpp"
#include "observe/core/project.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace observe::app {

struct PhotoLayerEditorState {
    std::array<bool, observe::core::kSemanticClassCount> layer_visible{
        true, true, true, true, true, true, true, true, true};
    float overlay_opacity = 0.34f;
    bool drawing_polygon = false;
    observe::core::SemanticClass active_draw_class = observe::core::SemanticClass::Static;
    char active_instance_id[64] = "";
    std::vector<glm::vec2> draft_polygon_uv;
    int selected_region_idx = -1;
};

// Renders the 2D photo & semantic layers editor inside the current ImGui child/panel.
// Returns true if the photo's semantic regions were modified (so callers can mark merged groups dirty).
bool draw_photo_layer_editor(observe::core::Project& project,
                             observe::core::Photo* photo,
                             PhotoTextureCache& tex_cache,
                             const std::filesystem::path& project_root,
                             PhotoLayerEditorState& editor_state,
                             std::string& status_out);

} // namespace observe::app
