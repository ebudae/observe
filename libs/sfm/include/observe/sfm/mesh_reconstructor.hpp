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

struct MeshReconstructOptions {
    std::string target_island_id;     // Empty = all visible islands in group; non-empty = single island
    int grid_resolution = 112;        // Max voxel divisions along longest axis (32..176)
    float trunc_voxels = 2.6f;        // TSDF truncation band in voxels
    float tangential_voxels = 1.65f;  // Tangential splat radius in voxels (auto-widened for sparse clouds)
    int taubin_iterations = 6;        // Edge-preserving non-shrinking Taubin smoothing passes (removes roughness)
    bool flatten_ground_planes = true;// Gently levels Ground-labeled / near-horizontal surfaces
    bool estimate_missing_normals = true; // Estimates & camera-orients normals when input points lack normals
};

struct MeshReconstructResult {
    bool success = false;
    bool cancelled = false;
    std::string group_id;
    std::string summary;
    std::string error;
    std::vector<std::string> logs;

    observe::core::ModelAsset model;
    std::size_t input_points_used = 0;
    std::size_t vertex_count = 0;
    std::size_t triangle_count = 0;
    double elapsed_seconds = 0.0;
};

class MeshReconstructor {
public:
    // Reconstructs a colored, edge-preserving smoothed 3D mesh from a group's environment point cloud
    // (respecting semantic include_in_mesh policy R-05 and island visibility).
    [[nodiscard]] static MeshReconstructResult reconstruct_group_mesh(
        const observe::core::Project& project,
        std::string_view group_id,
        const MeshReconstructOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);

    // Direct entry point from an explicit oriented/unoriented point cloud + optional camera centers (used in tests).
    [[nodiscard]] static MeshReconstructResult reconstruct_from_points(
        const std::vector<observe::core::EnvironmentPoint>& points,
        const std::vector<glm::dvec3>& camera_centers,
        const MeshReconstructOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);
};

// Attaches or replaces the group's reconstructed ModelAsset without overwriting manually imported models.
void apply_mesh_result_to_project(observe::core::Project& project,
                                  std::string_view group_id,
                                  const MeshReconstructResult& result);

// Exports a point cloud (positions, normals, RGB colors) to standard ASCII PLY (Blender / CloudCompare / MeshLab).
[[nodiscard]] bool export_point_cloud_ply(const std::vector<observe::core::EnvironmentPoint>& points,
                                          const std::filesystem::path& out_path,
                                          std::string* error_out = nullptr);

// Exports a colored triangle mesh (positions, normals, RGB vertex colors, faces) to standard ASCII PLY.
[[nodiscard]] bool export_mesh_ply(const observe::core::MeshPreview& mesh,
                                   const std::filesystem::path& out_path,
                                   std::string* error_out = nullptr);

// Exports a colored triangle mesh to Wavefront OBJ (with per-vertex RGB `v x y z r g b` + normals `vn`).
[[nodiscard]] bool export_mesh_obj(const observe::core::MeshPreview& mesh,
                                   const std::filesystem::path& out_path,
                                   std::string* error_out = nullptr);

} // namespace observe::sfm
