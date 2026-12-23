#pragma once

#include "observe/core/semantics.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace observe::core {

// Pixel label encoding for Panoptic Semantic Bitmap Masks (Brain Rule R-05):
//   0 = Unassigned (falls back to Project/Group default_unassigned_class, e.g. Static)
//   1 = Sky, 2 = Static, 3 = Intermittent, 4 = Dynamic, 5 = Person,
//   6 = Tree, 7 = Ground, 8 = Identified, 9 = Repetitive, 10 = Reflective
constexpr std::uint8_t kUnassignedLabel = 0;

[[nodiscard]] constexpr std::uint8_t encode_semantic_label(SemanticClass cls) noexcept {
    return static_cast<std::uint8_t>(static_cast<std::size_t>(cls) + 1);
}

[[nodiscard]] constexpr std::optional<SemanticClass> decode_semantic_label(std::uint8_t label) noexcept {
    if (label == kUnassignedLabel) {
        return std::nullopt;
    }
    const std::size_t idx = static_cast<std::size_t>(label - 1);
    if (idx >= kSemanticClassCount) {
        return std::nullopt;
    }
    return static_cast<SemanticClass>(idx);
}

// Resolves a raw pixel label (0..10), mapping 0 (Unassigned) to the configured default base class.
[[nodiscard]] constexpr SemanticClass resolve_semantic_label(std::uint8_t label,
                                                             SemanticClass fallback = SemanticClass::Static) noexcept {
    if (const auto decoded = decode_semantic_label(label)) {
        return *decoded;
    }
    return fallback;
}

struct MaskSnapshot {
    std::vector<std::uint8_t> class_map;
    std::vector<std::uint16_t> instance_map;
};

// Panoptic per-pixel bitmap mask: O(1) lookup for SfM/MVS/texturing & AI (SAM 2) interoperability.
// Always sampled with NEAREST neighbor (never linear interpolation).
class SemanticBitmapMask {
public:
    SemanticBitmapMask() = default;
    SemanticBitmapMask(int width, int height);

    void reset(int width, int height);
    [[nodiscard]] bool empty() const noexcept { return width_ <= 0 || height_ <= 0 || class_map_.empty(); }
    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }
    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }

    [[nodiscard]] const std::vector<std::uint8_t>& class_map() const noexcept { return class_map_; }
    [[nodiscard]] const std::vector<std::uint16_t>& instance_map() const noexcept { return instance_map_; }
    [[nodiscard]] const std::vector<std::string>& instance_palette() const noexcept { return instance_palette_; }

    // Direct load from raw 8-bit class buffer (e.g., PNG grayscale label image)
    bool load_class_buffer(int width, int height, const std::uint8_t* data);
    // Load panoptic instance index buffer + palette matching current mask dimensions
    bool load_instance_buffer(int width, int height,
                              const std::uint16_t* indices,
                              const std::vector<std::string>& palette);

    // Instance palette management (0 = no instance, 1..65535 = interned InstanceId)
    [[nodiscard]] std::uint16_t intern_instance_id(std::string_view instance_id);
    [[nodiscard]] std::string_view instance_id_for_index(std::uint16_t idx) const noexcept;

    // O(1) Nearest-neighbor pixel queries
    [[nodiscard]] std::uint8_t label_at(int x, int y) const noexcept;
    [[nodiscard]] std::uint16_t instance_index_at(int x, int y) const noexcept;
    [[nodiscard]] std::optional<SemanticClass> class_at_uv(float u, float v) const noexcept;
    [[nodiscard]] std::string_view instance_id_at_uv(float u, float v) const noexcept;

    // Undo / Redo snapshots (call push_undo_snapshot() right before a stroke/shape)
    void push_undo_snapshot();
    bool undo();
    bool redo();
    [[nodiscard]] bool can_undo() const noexcept { return !undo_stack_.empty(); }
    [[nodiscard]] bool can_redo() const noexcept { return !redo_stack_.empty(); }

    // Raster painting tools (label == 0 erases to Unassigned; protect_assigned skips non-zero pixels when painting)
    void clear_all();
    void fill_all(std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned = false);
    void paint_disc(float cx, float cy, float radius_px,
                    std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned);
    void paint_stroke(float x0, float y0, float x1, float y1, float radius_px,
                      std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned);
    void paint_rect(int x0, int y0, int x1, int y1,
                    std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned);
    void paint_polygon_uv(const std::vector<glm::vec2>& polygon_uv,
                          std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned);
    std::size_t flood_fill(int seed_x, int seed_y,
                           std::uint8_t label, std::uint16_t instance_idx);

    // Rasterize legacy/vector SemanticRegions into this bitmap mask
    void rasterize_regions(const std::vector<SemanticRegion>& regions);

    // Rule R-03 safe batch AI suggestion painter: pushes undo snapshot and paints ONLY kUnassignedLabel (0) pixels!
    std::size_t apply_ai_class_suggestions(const std::uint8_t* suggested_labels, std::size_t count);

    // Batch pixel-index painter (for 1-click SmartBrush region growing): pushes 1 undo snapshot and honors protect_assigned.
    std::size_t paint_pixel_indices(const std::vector<std::size_t>& pixel_indices,
                                    std::uint8_t label,
                                    std::uint16_t instance_idx,
                                    bool protect_assigned);

    // Returns counts for labels 0..10 (index 0 = Unassigned, 1..10 = classes)
    [[nodiscard]] std::array<std::size_t, kSemanticClassCount + 1> count_pixels_by_label() const noexcept;
    // Returns unique active InstanceIds currently present in instance_map_
    [[nodiscard]] std::vector<std::string> active_instance_ids() const;

private:
    void write_pixel(int x, int y, std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned) noexcept;

    int width_ = 0;
    int height_ = 0;
    std::uint64_t revision_ = 0;
    std::vector<std::uint8_t> class_map_;
    std::vector<std::uint16_t> instance_map_;
    std::vector<std::string> instance_palette_{""}; // Index 0 = empty / no instance

    std::vector<MaskSnapshot> undo_stack_;
    std::vector<MaskSnapshot> redo_stack_;
    static constexpr std::size_t kMaxUndoSteps = 25;
};

} // namespace observe::core
