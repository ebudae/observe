#pragma once

#include "observe/core/project.hpp"
#include "observe/sfm/feature_extractor.hpp"
#include "observe/sfm/sfm_math.hpp"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace observe::sfm {

struct SfmOptions {
    bool additive_only = false;       // Rule R-09: seed from existing computed poses and register new photos
    int max_image_dim = 1200;         // Max working resolution for feature extraction
    int max_keypoints = 1600;         // Target multi-scale keypoints per image
    int seq_window = 12;              // Sequential neighbor window (both list order and filename order)
    int max_loop_neighbors = 24;      // Coarse visual loop-closure neighbors per image
    int min_inliers = 12;             // Minimum verified Essential Matrix inliers per pair
    int min_pnp_inliers = 8;          // Minimum PnP inliers to accept camera registration
    double reproj_thresh_px = 5.0;    // Geometric inlier reprojection threshold in pixels
    double min_triangulation_angle_deg = 1.0;
    bool enable_focal_refinement = true; // Shared CameraProfile focal self-calibration (Rule R-10)
    int ba_iterations = 18;           // Global Bundle Adjustment iterations
    int max_threads = 0;              // 0 = auto-detect (clamped 1..8)
};

struct SfmProgress {
    float fraction = 0.0f; // [0.0, 1.0]
    std::string stage;
    std::string detail;
};

using SfmProgressCallback = std::function<void(const SfmProgress&)>;

struct SfmResult {
    bool success = false;
    bool cancelled = false;
    bool additive_used = false;
    bool used_prior_alignment = false;
    std::string group_id;
    std::string summary;
    std::string error;
    std::vector<std::string> logs;

    // Reconstructed camera poses (Provenance::Computed, never overwrites manual prior_pose — Rule R-03)
    std::map<std::string, observe::core::CameraPose> computed_poses;
    std::map<std::string, double> refined_profile_focals_px;
    std::map<std::string, double> refined_photo_focals_px;

    // Reconstructed RGB + semantic 3D point cloud
    std::vector<observe::core::EnvironmentPoint> points;

    std::size_t total_active_photos = 0;
    std::size_t registered_photos = 0;
    std::size_t candidate_pairs = 0;
    std::size_t verified_pairs = 0;
    std::size_t triangulated_points = 0;
    double mean_reprojection_error_px = 0.0;
    double elapsed_seconds = 0.0;
};

struct InMemoryImageView {
    std::string photo_id;
    const unsigned char* rgba = nullptr;
    int width = 0;
    int height = 0;
};

// Conversions between Observe's CameraPose (camera-to-world, -Z forward, +Y up) and SfM Extrinsics (world-to-cam).
[[nodiscard]] Extrinsics camera_pose_to_extrinsics(const observe::core::CameraPose& pose) noexcept;
[[nodiscard]] observe::core::CameraPose extrinsics_to_camera_pose(
    const Extrinsics& ext,
    double reproj_error_px = 0.0,
    observe::core::Provenance prov = observe::core::Provenance::Computed) noexcept;

// Resolves pinhole intrinsics matrix for a photo, honoring shared CameraProfile scaling when present.
[[nodiscard]] IntrinsicsMatrix resolve_photo_intrinsics(
    const observe::core::Project& project,
    const observe::core::Photo& photo,
    int actual_width = 0,
    int actual_height = 0) noexcept;

class SfmEngine {
public:
    // Full pipeline loading images from disk (Unicode-safe + EXIF oriented) for an atomic group.
    [[nodiscard]] static SfmResult reconstruct_group(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::filesystem::path& project_root,
        const SfmOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);

    // Full pipeline from in-memory RGBA buffers (ideal for deterministic synthetic tests & live captures).
    [[nodiscard]] static SfmResult reconstruct_from_rgba(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::vector<InMemoryImageView>& images,
        const SfmOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);

    // Core matching, incremental PnP registration, triangulation, Bundle Adjustment & alignment on extracted features.
    [[nodiscard]] static SfmResult reconstruct_from_features(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::vector<std::string>& active_photo_ids,
        std::vector<ImageFeatures> features,
        const SfmOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);
};

// Applies a completed SfmResult to Project safely:
// - Writes ONLY Photo::computed_pose (Provenance::Computed), preserving manual prior_pose (Rule R-03).
// - Updates CameraProfile/Photo focal lengths if self-calibrated.
// - Replaces or merges reconstructed 3D points into Group::environment.points and marks dependent groups dirty.
void apply_sfm_result_to_project(observe::core::Project& project,
                                 std::string_view group_id,
                                 const SfmResult& result,
                                 bool additive_merge_points = false);

} // namespace observe::sfm
