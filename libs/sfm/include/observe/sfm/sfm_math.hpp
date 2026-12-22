#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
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
    double k1 = 0.0; // Radial lens distortion (2nd-order)
    double k2 = 0.0; // Radial lens distortion (4th-order)

    // Undistorts pixel (u right, v down) -> normalized pinhole ray (x_n, y_n, -1) in Observe (-Z forward, +Y up)
    [[nodiscard]] glm::dvec2 pixel_to_norm(const glm::dvec2& px) const noexcept {
        const double xd = (px.x - cx) / fx;
        const double yd = (cy - px.y) / fy;
        if (std::abs(k1) < 1e-10 && std::abs(k2) < 1e-10) {
            return {xd, yd};
        }
        const double rd = std::hypot(xd, yd);
        if (rd < 1e-10) return {xd, yd};
        double r = std::min(rd, 1.8);
        for (int it = 0; it < 6; ++it) {
            const double r2 = r * r;
            const double f = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd;
            const double df = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2;
            if (std::abs(df) < 1e-6) break;
            const double step = std::clamp(f / df, -0.35, 0.35);
            r = std::clamp(r - step, 0.0, 2.2);
            if (std::abs(step) < 1e-10) break;
        }
        const double s = r / rd;
        return {xd * s, yd * s};
    }

    // Returns true iff Xc lies strictly in front of the camera AND within the physically monotonic
    // undistorted field-of-view cone (prevents negative-k2 Brown-Conrady fold-back of wide off-axis points!).
    [[nodiscard]] bool is_in_fov_cam(const glm::dvec3& Xc, int img_w, int img_h, double margin_scale = 1.35) const noexcept {
        if (Xc.z >= -1e-3 || img_w <= 0 || img_h <= 0 || fx <= 1e-6 || fy <= 1e-6) return false;
        const double inv_d = 1.0 / (-Xc.z);
        const double xn = Xc.x * inv_d;
        const double yn = Xc.y * inv_d;
        const double max_xn = std::max(cx, static_cast<double>(img_w) - cx) / fx;
        const double max_yn = std::max(cy, static_cast<double>(img_h) - cy) / fy;
        if (std::abs(xn) > max_xn * margin_scale || std::abs(yn) > max_yn * margin_scale) return false;
        const double r2 = xn * xn + yn * yn;
        if (r2 > (max_xn * max_xn + max_yn * max_yn) * (margin_scale * margin_scale)) return false;
        if (std::abs(k1) >= 1e-10 || std::abs(k2) >= 1e-10) {
            const double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
            const double d_rad = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2;
            if (rad <= 0.30 || d_rad <= 0.15) return false;
        }
        return true;
    }

    // Projects camera point Xc (with Xc.z < 0 in front of camera) -> distorted pixel (u right, v down).
    // Monotonicity-guarded so extreme off-axis rays with negative k2 never fold back into the image center!
    [[nodiscard]] glm::dvec2 project_cam(const glm::dvec3& Xc) const noexcept {
        const double inv_d = 1.0 / (-Xc.z);
        const double xn = Xc.x * inv_d;
        const double yn = Xc.y * inv_d;
        if (std::abs(k1) < 1e-10 && std::abs(k2) < 1e-10) {
            return {cx + fx * xn, cy - fy * yn};
        }
        const double r2_raw = xn * xn + yn * yn;
        if (r2_raw > 3.0) {
            // Far off-axis ray: extrapolate outward with positive pinhole scale so it never folds back
            return {cx + fx * xn, cy - fy * yn};
        }
        const double rad = 1.0 + k1 * r2_raw + k2 * r2_raw * r2_raw;
        const double d_rad = 1.0 + 3.0 * k1 * r2_raw + 5.0 * k2 * r2_raw * r2_raw;
        if (rad <= 0.30 || d_rad <= 0.15) {
            // Past Brown-Conrady polynomial turnaround: keep ray strictly outward outside the sensor
            return {cx + fx * xn, cy - fy * yn};
        }
        return {cx + fx * (xn * rad), cy - fy * (yn * rad)};
    }

    // Exact 2x3 analytical Jacobian d(u, v) / d(Xc) including radial distortion (k1, k2)
    void project_jacobian_cam(const glm::dvec3& Xc, double Jp[2][3]) const noexcept {
        const double inv_d = 1.0 / (-Xc.z);
        const double xn = Xc.x * inv_d;
        const double yn = Xc.y * inv_d;
        if (std::abs(k1) < 1e-10 && std::abs(k2) < 1e-10) {
            Jp[0][0] = fx * inv_d;
            Jp[0][1] = 0.0;
            Jp[0][2] = fx * xn * inv_d;
            Jp[1][0] = 0.0;
            Jp[1][1] = -fy * inv_d;
            Jp[1][2] = -fy * yn * inv_d;
            return;
        }
        const double r2_raw = xn * xn + yn * yn;
        const double r2 = std::min(r2_raw, 4.0);
        const double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        const double drad_dr2 = (r2_raw < 4.0) ? (k1 + 2.0 * k2 * r2) : 0.0;
        const double dxd_dxn = rad + 2.0 * xn * xn * drad_dr2;
        const double dxd_dyn = 2.0 * xn * yn * drad_dr2;
        const double dyd_dxn = dxd_dyn;
        const double dyd_dyn = rad + 2.0 * yn * yn * drad_dr2;

        Jp[0][0] = fx * dxd_dxn * inv_d;
        Jp[0][1] = fx * dxd_dyn * inv_d;
        Jp[0][2] = fx * (dxd_dxn * xn + dxd_dyn * yn) * inv_d;
        Jp[1][0] = -fy * dyd_dxn * inv_d;
        Jp[1][1] = -fy * dyd_dyn * inv_d;
        Jp[1][2] = -fy * (dyd_dxn * xn + dyd_dyn * yn) * inv_d;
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
    std::uint32_t seed = 2026u,
    int min_inliers = 12);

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
    std::uint32_t seed = 1337u,
    int min_inliers = 8);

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
