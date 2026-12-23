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
#include <utility>
#include <vector>

namespace observe::sfm {

struct SfmOptions {
    bool additive_only = false;       // Rule R-09: seed from existing computed poses and register new photos
    int max_image_dim = 1280;         // Max working resolution for RootSIFT extraction
    int max_keypoints = 3200;         // Target multi-octave DoG + RootSIFT keypoints per image
    int seq_window = 12;              // Sequential neighbor window (both list order and filename order)
    int max_loop_neighbors = 24;      // SimHash coarse visual loop-closure neighbors per image
    int max_islands = 6;              // Max disconnected SfM islands to reconstruct side-by-side
    int min_inliers = 12;             // Minimum verified Essential Matrix inliers per pair
    int min_pnp_inliers = 8;          // Minimum PnP inliers to accept camera registration
    double reproj_thresh_px = 5.0;    // Geometric inlier reprojection threshold in working pixels
    double min_triangulation_angle_deg = 1.0;
    bool enable_focal_refinement = true;      // Shared CameraProfile focal self-calibration (Rule R-10)
    bool enable_distortion_refinement = true; // Joint radial distortion (k1, k2) self-calibration in BA
    int ba_iterations = 24;                   // Global Bundle Adjustment iterations per island
    int max_threads = 0;              // 0 = auto-detect (clamped 1..16)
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
    std::map<std::string, double> refined_profile_k1;
    std::map<std::string, double> refined_profile_k2;
    std::map<std::string, double> refined_photo_focals_px;
    std::map<std::string, double> refined_photo_k1;
    std::map<std::string, double> refined_photo_k2;

    // Reconstructed RGB + semantic 3D point cloud (each tagged with island_id)
    std::vector<observe::core::EnvironmentPoint> points;

    // Reconstructed connected-component islands laid out cleanly side-by-side in 3D
    std::vector<observe::core::SfmIsland> islands;

    // Triangulated 3D positions of manual ControlPoints / Tie Points (Observe 1.1)
    std::map<std::string, glm::dvec3> triangulated_control_points;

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

struct IslandStitchOptions {
    std::string island_a_id; // Target anchor island (stays fixed)
    std::string island_b_id; // Moving island (transformed onto A)
    // Optional explicit shared InstanceIds; if empty, auto-detects all shared #InstanceIds between A & B
    std::vector<std::string> shared_instance_ids;
    // If true and only 1 shared #ID exists, snaps centroid onto A without merging so user can spin Yaw/Scale cleanly
    bool keep_separate_on_single_id = true;
};

struct IslandStitchResult {
    bool success = false;
    bool merged = false;
    std::string method; // "sim3_3ids" | "upright_2ids" | "centroid_1id"
    std::string summary;
    std::string error;
    double scale = 1.0;
    glm::dmat3 R{1.0};
    glm::dvec3 t{0.0};
    std::size_t shared_id_count = 0;
    std::vector<std::string> used_instance_ids;
    std::vector<std::string> logs;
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
    // Full multi-island pipeline loading images from disk (Unicode-safe + EXIF oriented) for an atomic group.
    [[nodiscard]] static SfmResult reconstruct_group(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::filesystem::path& project_root,
        const SfmOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);

    // Full multi-island pipeline from in-memory RGBA buffers (ideal for deterministic synthetic tests).
    [[nodiscard]] static SfmResult reconstruct_from_rgba(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::vector<InMemoryImageView>& images,
        const SfmOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);

    // Core matching, multi-island incremental PnP registration, triangulation, Bundle Adjustment & side-by-side layout.
    [[nodiscard]] static SfmResult reconstruct_from_features(
        const observe::core::Project& project,
        std::string_view group_id,
        const std::vector<std::string>& active_photo_ids,
        std::vector<ImageFeatures> features,
        const SfmOptions& opts = {},
        const std::atomic<bool>* cancel_flag = nullptr,
        const SfmProgressCallback& progress = nullptr);
};

// Applies a completed SfmResult to Project safely (preserves manual prior_pose — Rule R-03).
void apply_sfm_result_to_project(observe::core::Project& project,
                                 std::string_view group_id,
                                 const SfmResult& result,
                                 bool additive_merge_points = false);

// Rigid + uniform-scale Sim(3) transform of all cameras & 3D points belonging to a single SfmIsland.
void transform_sfm_island(observe::core::Project& project,
                          std::string_view group_id,
                          std::string_view island_id,
                          double scale,
                          const glm::dmat3& R,
                          const glm::dvec3& t);

// Recomputes bbox_min, bbox_max, and point_count of an SfmIsland from current poses & environment points.
void recompute_island_bounds(observe::core::Project& project,
                             std::string_view group_id,
                             std::string_view island_id);

// Merges island_b into island_a at their current 3D positions (useful after manual Gizmo alignment).
bool merge_sfm_islands_in_place(observe::core::Project& project,
                                std::string_view group_id,
                                std::string_view island_a_id,
                                std::string_view island_b_id);

// Lists unique #InstanceIds present in an island (from both 3D points and 2D photo masks/regions).
[[nodiscard]] std::vector<std::string> collect_island_instance_ids(
    const observe::core::Project& project,
    std::string_view group_id,
    std::string_view island_id);

// Aligns (and stitches) island_b onto island_a using shared #InstanceId 3D landmarks
// (from existing 3D points and/or triangulated 2D mask/region rays: 3+ IDs -> Sim(3), 2 IDs -> upright Sim, 1 ID -> centroid snap).
[[nodiscard]] IslandStitchResult stitch_sfm_islands_by_instance_ids(
    observe::core::Project& project,
    std::string_view group_id,
    const IslandStitchOptions& opts);

// Automatically aligns & merges island_b onto island_a using pooled cross-island RootSIFT 2D-3D PnP + 3D-3D Sim(3) RANSAC.
[[nodiscard]] IslandStitchResult auto_stitch_sfm_islands_visual(
    observe::core::Project& project,
    std::string_view group_id,
    const std::filesystem::path& project_root,
    std::string_view island_a_id,
    std::string_view island_b_id,
    const std::atomic<bool>* cancel_flag = nullptr,
    const SfmProgressCallback& progress = nullptr);

struct IslandIcpOptions {
    std::string island_a_id;           // Anchor island (stays fixed)
    std::string island_b_id;           // Moving island (transformed onto A)
    bool use_current_position = false; // false = auto global multi-yaw + scale search; true = refine from Gizmo position
    bool allow_scale = true;           // Optimize uniform Sim(3) scale in addition to rotation & translation
    bool merge_after = true;           // Merge island_b into island_a after alignment
    int max_iterations = 28;
};

// Aligns (and optionally merges) island_b onto island_a using Trimmed Colored Sim(3) ICP
// (geometry + RGB color + normal consistency, with global upright multi-yaw initializer for partial overlaps).
[[nodiscard]] IslandStitchResult align_sfm_islands_icp(
    observe::core::Project& project,
    std::string_view group_id,
    const IslandIcpOptions& opts);

// ==================== Manual Tie Points / Control Points API (Observe 1.1) ====================

struct PhotoRescueResult {
    bool success = false;
    std::string summary;
    std::string error;
    double mean_reproj_error_px = 0.0;
    std::size_t used_tie_points = 0;
};

// Triangulates all Project::control_points observed by >= 2 registered cameras in group_id (or a specific island).
std::size_t triangulate_project_control_points(observe::core::Project& project,
                                               std::string_view group_id,
                                               std::string_view island_id = {});

// Aligns & stitches island_b onto island_a using shared manual ControlPoints (3+ -> exact Sim(3), 2 -> upright Sim, 1 -> snap,
// or 4+ Tie Points observed on a single Island-B photo via direct PnP!).
[[nodiscard]] IslandStitchResult stitch_sfm_islands_by_control_points(
    observe::core::Project& project,
    std::string_view group_id,
    std::string_view island_a_id,
    std::string_view island_b_id,
    bool merge_after = true);

// Registers an unregistered ("orphan") photo immediately via PnP using >= 4 triangulated ControlPoints.
[[nodiscard]] PhotoRescueResult rescue_photo_by_control_points(
    observe::core::Project& project,
    std::string_view group_id,
    std::string_view photo_id);

// Rescales the reconstructed group (cameras, points, islands, meshes, control points) to exact metric meters
// using Project::distance_constraints between triangulated ControlPoints.
[[nodiscard]] bool apply_control_point_metric_scale(
    observe::core::Project& project,
    std::string_view group_id,
    std::string* summary_out = nullptr);

} // namespace observe::sfm
