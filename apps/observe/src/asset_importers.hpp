#pragma once

#include "observe/core/environment.hpp"
#include "observe/core/project.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace observe::app {

struct ImportedModelResult {
    observe::core::ModelAsset model;
    std::vector<observe::core::EnvironmentPoint> extracted_points; // Populated for point clouds or sampled vertices
    glm::vec3 bbox_min{0.0f};
    glm::vec3 bbox_max{0.0f};
    std::size_t triangle_count = 0;
};

[[nodiscard]] std::optional<ImportedModelResult> import_3d_model_file(
    const std::filesystem::path& file_path,
    observe::core::ModelLayer layer,
    std::string* error_out = nullptr);

[[nodiscard]] bool probe_photo_dimensions(const std::filesystem::path& file_path, int& out_w, int& out_h);

// Saves/loads an indexed 8-bit grayscale PNG where pixel value = class label (0=Unassigned, 1..9=classes).
bool save_class_mask_png(const observe::core::SemanticBitmapMask& mask,
                         const std::filesystem::path& output_path,
                         std::string* error_out = nullptr);
bool load_class_mask_png(observe::core::SemanticBitmapMask& mask,
                         const std::filesystem::path& input_path,
                         std::string* error_out = nullptr);

struct LoadedTexture {
    std::uint32_t gl_id = 0;
    int width = 0;
    int height = 0;
    bool is_placeholder = false;
    double sharpness_score = -1.0; // Computed on center full-res crop during image load
};

class PhotoTextureCache {
public:
    ~PhotoTextureCache();

    // Resets per-frame lazy thumbnail upload budget (call once per frame before UI)
    void begin_frame(int max_thumb_loads_per_frame = 3);

    // Lightweight thumbnail (~180px max) for scrollable strips with hundreds/thousands of photos.
    // Returns nullptr if budget for this frame was reached (will load smoothly on subsequent frames).
    const LoadedTexture* get_thumbnail_lazy(const observe::core::Photo& photo,
                                            const std::filesystem::path& project_root);

    // High-res texture (~1600px max) for the single active photo in the 2D Layer Editor.
    const LoadedTexture& get_or_load(const observe::core::Photo& photo,
                                     const std::filesystem::path& project_root);
    void clear();

private:
    std::unordered_map<std::string, LoadedTexture> thumb_cache_;
    std::string active_full_key_;
    LoadedTexture active_full_tex_;
    int thumb_budget_remaining_ = 3;
};

} // namespace observe::app
