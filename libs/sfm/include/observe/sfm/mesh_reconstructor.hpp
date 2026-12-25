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
    std::string target_island_id;         // Empty = all visible islands (each in its own tight TSDF grid)
    int grid_resolution = 176;            // Target voxel divisions per island along longest axis (32..512 sparse TSDF)
    float trunc_voxels = 2.4f;            // TSDF truncation band in voxels
    float tangential_voxels = 1.65f;      // Tangential splat radius in voxels (auto-widened for sparse clouds)
    int taubin_iterations = 8;            // Edge-preserving non-shrinking Taubin smoothing passes
    int max_hole_edges = 48;              // Max boundary loop edges to close with smooth faired patch (0 = off)
    std::size_t target_triangles = 0;     // Optional QEM decimation target (0 = keep full TSDF resolution)
    bool flatten_ground_planes = true;    // Gently levels Ground-labeled / near-horizontal surfaces
    bool apply_structural_flat_planes = true; // Enforces FlatHorizontal/Vertical/ArbitraryPlane constraints from 2D guides
    bool estimate_missing_normals = true; // Estimates & camera-orients normals when input points lack normals
    bool reestimate_coherent_normals = true; // Local k-NN PCA normal coherence + gentle MLS denoising
    bool filter_outliers = true;          // Spatial k-NN outlier removal before TSDF splatting
    bool remove_small_components = true;  // Prunes tiny floating disconnected triangle shards
    bool use_roi_box = false;             // Restricts TSDF volume strictly to points inside 3D Focus Box (Observe 1.4)
    glm::dvec3 roi_min{-1e9, -1e9, -1e9};
    glm::dvec3 roi_max{ 1e9,  1e9,  1e9};
};

struct CropBoxResult {
    std::size_t kept_vertices = 0;
    std::size_t kept_triangles = 0;
    std::size_t kept_points = 0;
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
    std::size_t outliers_removed = 0;
    std::size_t vertex_count = 0;
    std::size_t triangle_count = 0;
    float voxel_size = 0.0f;
    double elapsed_seconds = 0.0;
};

class MeshReconstructor {
public:
    // Reconstructs a colored, smooth, cleaned 3D mesh from a group's environment point cloud
    // (reconstructing each visible SfM island in its own tight TSDF grid & honoring Rule R-05).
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

    // Extracts a standalone ModelLayer::InstanceSubmesh for a specific #InstanceId from tagged points
    // and/or calibrated 2D panoptic masks/regions (honoring Rule R-05).
    [[nodiscard]] static MeshReconstructResult extract_instance_submesh(
        const observe::core::Project& project,
        std::string_view group_id,
        std::string_view instance_id,
        const MeshReconstructOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);
};

// Crops a MeshPreview (preserving UVs, normals, vertex colors & texture_path) and/or point cloud to an AABB.
CropBoxResult crop_mesh_and_points_to_aabb(observe::core::MeshPreview* mesh,
                                           std::vector<observe::core::EnvironmentPoint>* points,
                                           const glm::vec3& bmin,
                                           const glm::vec3& bmax);

// Garland-Heckbert Quadric Error Metric (QEM) mesh decimation preserving boundaries, colors & UVs (Observe 1.1).
// Returns final triangle count after decimation.
std::size_t decimate_mesh_qem(observe::core::MeshPreview& mesh, std::size_t target_triangles);

// Closes open boundary loops up to `max_hole_edges` edges with smooth 2-ring harmonic patches (Observe 1.1).
// Returns the number of triangles added.
std::size_t close_mesh_holes(observe::core::MeshPreview& mesh, int max_hole_edges = 48);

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
                                   std::string* error_out = nullptr,
                                   const std::filesystem::path& texture_search_root = {});

// Exports a self-contained binary glTF 2.0 (.glb) mesh with embedded PNG albedo texture (or vertex colors if untextured).
[[nodiscard]] bool export_mesh_glb(const observe::core::MeshPreview& mesh,
                                   const std::filesystem::path& out_path,
                                   std::string* error_out = nullptr,
                                   const std::filesystem::path& texture_search_root = {});

} // namespace observe::sfm
