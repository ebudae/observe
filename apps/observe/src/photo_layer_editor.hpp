#pragma once

#include "asset_importers.hpp"
#include "observe/core/project.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace observe::app {

enum class BitmapPaintTool {
    Brush = 0,
    Eraser = 1,
    Line = 2,
    Rect = 3,
    Polygon = 4,
    Fill = 5,
    GuideVertical = 6,
    GuideHorizontal = 7,
    FlatFace = 8
};

struct PhotoLayerEditorState {
    std::array<bool, observe::core::kSemanticClassCount> layer_visible{
        true, true, true, true, true, true, true, true, true, true};
    float overlay_opacity = 0.45f;

    BitmapPaintTool tool = BitmapPaintTool::Brush;
    observe::core::SemanticClass active_class = observe::core::SemanticClass::Static;
    char active_instance_id[64] = "";
    float brush_radius_px = 18.0f;
    bool protect_assigned = false;
    bool show_structural_guides = true;
    observe::core::StructuralConstraintKind flat_face_kind = observe::core::StructuralConstraintKind::FlatHorizontalPlane;
    float guide_known_length_m = 0.0f;

    // Interactive stroke/shape state
    bool stroke_active = false;
    glm::vec2 last_mask_pos{0.0f, 0.0f};
    bool shape_dragging = false;
    glm::vec2 shape_start_mask{0.0f, 0.0f};
    std::vector<glm::vec2> draft_polygon_uv;
    int selected_region_idx = -1;

    // GPU overlay texture (GL_NEAREST) updated lazily when revision/visibility/opacity changes
    std::uint32_t overlay_gl_tex = 0;
    std::string cached_photo_id;
    std::string active_photo_id; // Detects photo switches immediately to clear draft polygons/strokes
    std::uint64_t cached_revision = 0;
    std::uint32_t cached_vis_bits = 0;
    float cached_opacity = -1.0f;
    bool right_erase_active = false;
    bool request_next_photo = false; // Set when user presses 'Revisada (Enter)' to advance automatically

    ~PhotoLayerEditorState();
    void release_gpu_resources();
};

// Renders the 2D Panoptic Bitmap Layer Editor inside the current ImGui panel.
// Returns true if the photo's semantic bitmap was modified.
bool draw_photo_layer_editor(observe::core::Project& project,
                             observe::core::Photo* photo,
                             PhotoTextureCache& tex_cache,
                             const std::filesystem::path& project_root,
                             PhotoLayerEditorState& editor_state,
                             std::string& status_out);

} // namespace observe::app
