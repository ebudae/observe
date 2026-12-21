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

struct LoadedTexture {
    std::uint32_t gl_id = 0;
    int width = 0;
    int height = 0;
    bool is_placeholder = false;
};

class PhotoTextureCache {
public:
    ~PhotoTextureCache();

    const LoadedTexture& get_or_load(const observe::core::Photo& photo,
                                     const std::filesystem::path& project_root);
    void clear();

private:
    std::unordered_map<std::string, LoadedTexture> cache_;
};

} // namespace observe::app
