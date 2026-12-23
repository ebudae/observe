#pragma once

#include "observe/core/project.hpp"
#include "observe/sfm/sfm_engine.hpp"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace observe::sfm {

struct TextureBakeOptions {
    int atlas_size = 2048;          // Output PNG atlas dimension (1024, 2048, or 4096)
    int max_photo_dim = 1600;       // Working max photo dimension for sharp photographic projection
    int gutter_px = 3;              // Chart margin & edge dilation bleed passes to avoid UV seams
    int label_smooth_iters = 2;     // Potts MRF view-label smoothing strength (0 = off)
    bool equalize_exposure = true;  // Cross-seam per-view RGB exposure/white-balance equalization
    bool bake_normal_map = true;    // Also bakes companion tangent-space detail normal map (*_normal.png, Observe 1.1)
    float normal_map_strength = 1.6f; // Relief strength for tangent-space detail normal map
    int max_threads = 0;            // 0 = auto (clamped 1..16)
};

struct TextureBakeResult {
    bool success = false;
    bool cancelled = false;
    std::string group_id;
    std::string summary;
    std::string error;
    std::vector<std::string> logs;

    observe::core::MeshPreview textured_mesh; // Seam-split mesh with UVs + texture_path + optional normal_texture_path
    std::filesystem::path atlas_png_path;
    std::filesystem::path normal_png_path;
    std::size_t charts_packed = 0;
    std::size_t textured_triangles = 0;
    std::size_t total_triangles = 0;
    int atlas_width = 0;
    int atlas_height = 0;
    double elapsed_seconds = 0.0;
};

class MeshTextureBaker {
public:
    // Projects calibrated original photos onto the active group's reconstructed 3D mesh,
    // honoring Brain Rule R-05 (include_in_texture) and Z-buffer occlusion visibility,
    // packs seamless charts into a PNG texture atlas, and returns the UV-mapped mesh.
    [[nodiscard]] static TextureBakeResult bake_group_mesh_texture(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::filesystem::path& project_root,
        const std::filesystem::path& out_atlas_png,
        const TextureBakeOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);

    // Deterministic in-memory RGBA entry point (used by unit/integration tests).
    [[nodiscard]] static TextureBakeResult bake_mesh_texture_from_rgba(
        const observe::core::Project& project,
        std::string_view group_id,
        const observe::core::MeshPreview& input_mesh,
        const std::vector<InMemoryImageView>& images,
        const std::filesystem::path& out_atlas_png,
        const TextureBakeOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);
};

// Applies the baked UV-mapped mesh and registers the TextureSet asset in the target group.
void apply_texture_bake_to_project(observe::core::Project& project,
                                   std::string_view group_id,
                                   const TextureBakeResult& result);

} // namespace observe::sfm
