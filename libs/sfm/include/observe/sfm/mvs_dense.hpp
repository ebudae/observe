#pragma once

#include "observe/core/project.hpp"
#include "observe/sfm/sfm_engine.hpp"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace observe::sfm {

// Optional monocular relative inverse-depth predictor callback (keeps observe_sfm pure C++20, zero ONNX dependency — Rule R-02).
// Receives rectified working RGB float [0..1] (w * h glm::vec3), writes w * h relative inverse depth values (higher = closer).
using MonoDepthCallback = std::function<bool(const std::string& photo_id,
                                             const glm::vec3* rgb01,
                                             int w,
                                             int h,
                                             std::vector<float>& out_rel_inv_depth)>;

struct MvsDenseOptions {
    std::string target_island_id;     // Empty = reconstruct all visible islands; non-empty = single island
    int max_image_dim = 400;          // Working depth-map dimension (fast & clean: 30k-140k fused points)
    int max_source_views = 5;         // Neighboring cameras per reference view
    int patch_radius = 2;             // 5x5 ZNCC patch
    int iterations = 3;               // Alternating PatchMatch propagation sweeps
    double min_zncc = 0.46;           // Minimum photometric ZNCC score (stricter 0.62 for Reflective pixels)
    int min_consistent_views = 2;     // Multi-view geometric depth-consistency votes required
    double depth_consistency_rel = 0.028; // Max relative depth mismatch between views (2.8%)
    double reproj_consistency_px = 1.5;   // Max forward-backward reprojection error (working px)
    double voxel_size = 0.0;              // 0.0 = auto-computed from median physical pixel footprint
    std::size_t max_output_points = 140000;
    bool enable_coarse_to_fine = true;    // 2-level pyramid (0.5x -> 1.0x) fills smooth/low-texture walls & tabletops (Observe 1.1)
    bool enable_planar_prior = true;      // 8-direction color-gated ACMP planar prior fills & flattens blank walls/paper/panels (Observe 1.6)
    bool enable_ai_depth_fill = true;     // Metric-calibrated monocular depth fills smooth/dark MVS holes (Observe 1.3)
    MonoDepthCallback mono_depth_cb;      // Optional callback (e.g. Depth Anything V2 Small Apache-2.0); nullptr = pure classical MVS
    bool use_roi_box = false;             // 3D Reconstruction Region / Focus Box (Observe 1.4 — native-res optical virtual crop!)
    glm::dvec3 roi_min{-1e9, -1e9, -1e9}; // World-space AABB min when use_roi_box == true
    glm::dvec3 roi_max{ 1e9,  1e9,  1e9}; // World-space AABB max when use_roi_box == true
    int max_reference_views = 72;         // Smart MVS keyframe budget (0 = all views; Observe 1.5 — 3-4x faster on 200f videos!)
    int max_threads = 0;              // 0 = auto (clamped 1..16)
};

struct MvsDenseResult {
    bool success = false;
    bool cancelled = false;
    std::string group_id;
    std::string summary;
    std::string error;
    std::vector<std::string> logs;

    // Oriented, semantic, full-RGB dense 3D point cloud (normals oriented toward observing cameras)
    std::vector<observe::core::EnvironmentPoint> dense_points;
    std::size_t views_processed = 0;
    std::size_t views_skipped_outside_roi = 0;
    std::size_t views_pruned_keyframes = 0;
    std::size_t planar_prior_pixels = 0;
    std::size_t ai_depth_views_calibrated = 0;
    std::size_t ai_filled_points = 0;
    double elapsed_seconds = 0.0;
};

class MvsDenseEngine {
public:
    // Runs Semantic PatchMatch MVS loading images from disk for all registered photos in an atomic group.
    [[nodiscard]] static MvsDenseResult reconstruct_dense_group(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::filesystem::path& project_root,
        const MvsDenseOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);

    // Runs Semantic PatchMatch MVS from in-memory RGBA views (for deterministic unit/integration tests).
    [[nodiscard]] static MvsDenseResult reconstruct_dense_from_rgba(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::vector<InMemoryImageView>& images,
        const MvsDenseOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);
};

// Replaces or updates Group::environment.points with the dense oriented cloud and refreshes island bounds.
void apply_mvs_dense_to_project(observe::core::Project& project,
                                std::string_view group_id,
                                const MvsDenseResult& result);

} // namespace observe::sfm
