#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace observe::sfm {

// Camera extrinsic representation: X_cam = R * X_world + t
// Observe camera convention: +X right, +Y up, -Z forward (matches observe::core::CameraPose).
struct Extrinsics {
    glm::dmat3 R{1.0};
    glm::dvec3 t{0.0};

    [[nodiscard]] glm::dvec3 camera_center() const noexcept { return -(glm::transpose(R) * t); }
    [[nodiscard]] glm::dvec3 world_to_cam(const glm::dvec3& Xw) const noexcept { return R * Xw + t; }
    [[nodiscard]] glm::dvec3 cam_to_world(const glm::dvec3& Xc) const noexcept { return glm::transpose(R) * (Xc - t); }
};

struct IntrinsicsMatrix {
    double fx = 1000.0;
    double fy = 1000.0;
    double cx = 640.0;
    double cy = 360.0;

    // Pixel (u right, v down) -> normalized camera ray direction (x_n, y_n, -1) in Observe (-Z forward, +Y up)
    [[nodiscard]] glm::dvec2 pixel_to_norm(const glm::dvec2& px) const noexcept {
        return {(px.x - cx) / fx, (cy - px.y) / fy};
    }

    // Normalized camera point Xc (with Xc.z < 0 in front of camera) -> pixel (u right, v down)
    [[nodiscard]] glm::dvec2 project_cam(const glm::dvec3& Xc) const noexcept {
        const double inv_d = 1.0 / (-Xc.z);
        return {cx + fx * Xc.x * inv_d, cy - fy * Xc.y * inv_d};
    }
};

// Small dense symmetric/general Jacobi SVD for M x N matrices (N <= 12).
// Computes A = U * diag(S) * V^T with singular values sorted descending.
struct SmallSvd {
    int rows = 0;
    int cols = 0;
    std::vector<double> U; // rows x cols (row-major)
    std::vector<double> S; // cols
    std::vector<double> V; // cols x cols (row-major)
    bool ok = false;
};

[[nodiscard]] SmallSvd compute_small_svd(const double* A, int rows, int cols);

// Solves symmetric positive-definite linear system A * x = b (N x N) via Cholesky / LDLT with damping fallback.
[[nodiscard]] bool solve_spd_system(const std::vector<double>& A,
                                    const std::vector<double>& b,
                                    int n,
                                    std::vector<double>& x);

// Computes Fundamental matrix F (in normalized coordinates, i.e. Essential Matrix E) via Hartley-normalized 8-point algorithm.
// Inputs are normalized rays (x, y) where ray = (x, y, -1) -> internally uses standard +Z pinhole (x, y, 1) with flipped Y/Z cleanly.
[[nodiscard]] bool estimate_essential_8point(const std::vector<glm::dvec2>& pts1_norm,
                                             const std::vector<glm::dvec2>& pts2_norm,
                                             glm::dmat3& E_out);

struct RansacEssentialResult {
    bool ok = false;
    glm::dmat3 E{0.0};
    Extrinsics cam2_rel; // Relative pose of cam2 w.r.t. cam1 = Identity
    std::vector<std::size_t> inliers;
    double median_parallax_deg = 0.0;
};

// RANSAC Essential Matrix estimation + 4-way cheirality decomposition + triangulation parallax check.
[[nodiscard]] RansacEssentialResult estimate_essential_ransac(
    const std::vector<glm::dvec2>& pts1_px,
    const std::vector<glm::dvec2>& pts2_px,
    const IntrinsicsMatrix& K1,
    const IntrinsicsMatrix& K2,
    double inlier_thresh_px = 3.0,
    int max_iterations = 800,
    std::uint32_t seed = 2026u);

// Linear DLT triangulation of a 3D point from 2 camera views (Observe -Z forward convention).
[[nodiscard]] bool triangulate_point_two_view(const Extrinsics& cam1,
                                              const Extrinsics& cam2,
                                              const glm::dvec2& norm1,
                                              const glm::dvec2& norm2,
                                              glm::dvec3& Xw_out);

// Multi-view linear DLT triangulation (>= 2 views).
[[nodiscard]] bool triangulate_point_multi_view(const std::vector<Extrinsics>& cams,
                                                const std::vector<glm::dvec2>& norms,
                                                glm::dvec3& Xw_out);

// Triangulation parallax angle in degrees between two camera centers looking at Xw.
[[nodiscard]] double triangulation_angle_deg(const glm::dvec3& c1,
                                             const glm::dvec3& c2,
                                             const glm::dvec3& Xw) noexcept;

// Reprojection error in pixels (returns 1e9 if point is behind camera: Xc.z >= -1e-6).
[[nodiscard]] double reprojection_error_px(const Extrinsics& cam,
                                           const IntrinsicsMatrix& K,
                                           const glm::dvec3& Xw,
                                           const glm::dvec2& obs_px) noexcept;

// Exponential map from 3D rotation vector omega (Rodrigues) to SO(3).
[[nodiscard]] glm::dmat3 so3_exp(const glm::dvec3& omega) noexcept;

// Non-linear Levenberg-Marquardt 6-DOF pose refinement with Huber robust loss and optional soft prior.
struct PosePriorTerm {
    bool enabled = false;
    glm::dvec3 prior_center{0.0};
    double weight_pos = 0.0; // 1 / sigma_m
};

double refine_pose_lm(Extrinsics& pose,
                      const IntrinsicsMatrix& K,
                      const std::vector<glm::dvec3>& world_pts,
                      const std::vector<glm::dvec2>& obs_px,
                      const std::vector<double>& obs_weights,
                      const PosePriorTerm& prior = {},
                      int max_iters = 20);

struct RansacPnpResult {
    bool ok = false;
    Extrinsics pose;
    std::vector<std::size_t> inliers;
    double mean_error_px = 1e9;
};

// RANSAC PnP (Normalized DLT + SO(3) polar projection + LM refinement) for registering a new camera against 3D points.
[[nodiscard]] RansacPnpResult estimate_pnp_ransac(
    const std::vector<glm::dvec3>& world_pts,
    const std::vector<glm::dvec2>& obs_px,
    const std::vector<double>& obs_weights,
    const IntrinsicsMatrix& K,
    const PosePriorTerm& prior = {},
    double inlier_thresh_px = 6.0,
    int max_iterations = 600,
    std::uint32_t seed = 1337u);

// Umeyama Sim(3) similarity alignment: dst_i ~= scale * (R * src_i) + t (requires >= 3 non-collinear pairs, or >= 2 for scale+t).
struct Sim3Alignment {
    bool ok = false;
    double scale = 1.0;
    glm::dmat3 R{1.0};
    glm::dvec3 t{0.0};
};

[[nodiscard]] Sim3Alignment estimate_sim3_umeyama(const std::vector<glm::dvec3>& src,
                                                  const std::vector<glm::dvec3>& dst);

} // namespace observe::sfm
