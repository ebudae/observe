#include "observe/sfm/sfm_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace observe::sfm {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct FastRng {
    std::uint32_t state = 2026u;
    std::uint32_t next_u32() noexcept {
        std::uint32_t x = state ? state : 2463534242u;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }
    std::size_t next_index(std::size_t n) noexcept {
        return static_cast<std::size_t>(next_u32()) % n;
    }
};

// Standard OpenCV-style +Z forward normalized coords from Observe (-Z forward, +Y up):
// x_std = x_obs, y_std = -y_obs, z_std = +1 (which equals -z_obs when z_obs = -1)
// Notice: X_std = diag(1, -1, -1) * X_obs!
// That keeps det(diag(1,-1,-1)) = +1 (a proper SO(3) rotation S = diag(1,-1,-1) = S^T = S^{-1}!)
// So E_std operates on (x_obs, -y_obs, 1), and R_obs = S * R_std * S, t_obs = S * t_std!
inline glm::dvec2 to_std_norm(const glm::dvec2& obs_norm) noexcept {
    return {obs_norm.x, -obs_norm.y};
}

inline glm::dmat3 convert_R_std_to_obs(const glm::dmat3& R_std) noexcept {
    // S = diag(1, -1, -1) -> S * R * S flips signs on (0,1), (0,2), (1,0), (2,0)
    glm::dmat3 R = R_std;
    R[1][0] = -R[1][0];
    R[2][0] = -R[2][0];
    R[0][1] = -R[0][1];
    R[0][2] = -R[0][2];
    return R;
}

inline glm::dvec3 convert_t_std_to_obs(const glm::dvec3& t_std) noexcept {
    return {t_std.x, -t_std.y, -t_std.z};
}

// Nearest proper rotation matrix R in SO(3) to arbitrary 3x3 matrix M via SVD.
glm::dmat3 project_to_so3(const glm::dmat3& M) {
    // Pack column-major glm::dmat3 into row-major 3x3
    double A[9] = {
        M[0][0], M[1][0], M[2][0],
        M[0][1], M[1][1], M[2][1],
        M[0][2], M[1][2], M[2][2]
    };
    const SmallSvd svd = compute_small_svd(A, 3, 3);
    if (!svd.ok) return glm::dmat3(1.0);

    glm::dmat3 U, V;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            U[c][r] = svd.U[static_cast<std::size_t>(r) * 3 + c];
            V[c][r] = svd.V[static_cast<std::size_t>(r) * 3 + c];
        }
    }
    glm::dmat3 R = U * glm::transpose(V);
    if (glm::determinant(R) < 0.0) {
        U[2] = -U[2];
        R = U * glm::transpose(V);
    }
    return R;
}

bool pick_distinct_indices(FastRng& rng, std::size_t n, std::size_t k, std::vector<std::size_t>& out) {
    if (n < k) return false;
    out.clear();
    out.reserve(k);
    for (std::size_t attempt = 0; attempt < k * 20 && out.size() < k; ++attempt) {
        const std::size_t idx = rng.next_index(n);
        if (std::find(out.begin(), out.end(), idx) == out.end()) {
            out.push_back(idx);
        }
    }
    return out.size() == k;
}

// Linear DLT PnP from >= 6 3D-2D correspondences (in Observe -Z forward coords)
bool solve_pnp_dlt(const std::vector<glm::dvec3>& Xw,
                   const std::vector<glm::dvec2>& obs_norm,
                   Extrinsics& out_pose) {
    const std::size_t n = Xw.size();
    if (n < 6 || obs_norm.size() != n) return false;

    // Normalize 3D points for numerical stability
    glm::dvec3 mean(0.0);
    for (const auto& p : Xw) mean += p;
    mean /= static_cast<double>(n);

    double avg_dist = 0.0;
    for (const auto& p : Xw) avg_dist += glm::length(p - mean);
    avg_dist /= static_cast<double>(n);
    if (avg_dist < 1e-9) return false;
    const double s = std::sqrt(3.0) / avg_dist;

    // Build 2N x 12 matrix for standard +Z pinhole: u_s = (P0 . X)/(P2 . X), v_s = (P1 . X)/(P2 . X)
    const int rows = static_cast<int>(n * 2);
    std::vector<double> A(static_cast<std::size_t>(rows) * 12, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::dvec3 Xn = (Xw[i] - mean) * s;
        const glm::dvec2 uv = to_std_norm(obs_norm[i]);
        const std::size_t r0 = (2 * i) * 12;
        const std::size_t r1 = (2 * i + 1) * 12;

        A[r0 + 0] = Xn.x; A[r0 + 1] = Xn.y; A[r0 + 2] = Xn.z; A[r0 + 3] = 1.0;
        A[r0 + 8] = -uv.x * Xn.x; A[r0 + 9] = -uv.x * Xn.y; A[r0 + 10] = -uv.x * Xn.z; A[r0 + 11] = -uv.x;

        A[r1 + 4] = Xn.x; A[r1 + 5] = Xn.y; A[r1 + 6] = Xn.z; A[r1 + 7] = 1.0;
        A[r1 + 8] = -uv.y * Xn.x; A[r1 + 9] = -uv.y * Xn.y; A[r1 + 10] = -uv.y * Xn.z; A[r1 + 11] = -uv.y;
    }

    const SmallSvd svd = compute_small_svd(A.data(), rows, 12);
    if (!svd.ok) return false;

    // Last column of V corresponds to smallest singular value
    double p[12];
    for (int j = 0; j < 12; ++j) {
        p[j] = svd.V[static_cast<std::size_t>(j) * 12 + 11];
    }

    // Denormalize: P = [M_n | t_n] * [s*I, -s*mean; 0, 1] = [s*M_n | t_n - s*M_n*mean]
    glm::dmat3 M_n(
        p[0], p[4], p[8],
        p[1], p[5], p[9],
        p[2], p[6], p[10]);
    glm::dvec3 t_n(p[3], p[7], p[11]);

    // Check sign so points have positive depth in +Z std camera
    int pos_z = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const glm::dvec3 Xn = (Xw[i] - mean) * s;
        if ((M_n * Xn + t_n).z > 0.0) ++pos_z;
    }
    if (pos_z < static_cast<int>(n / 2)) {
        M_n = -M_n;
        t_n = -t_n;
    }

    // Extract rotation and scale via SVD of M_n (since M_n = alpha * R_std)
    double M_arr[9] = {
        M_n[0][0], M_n[1][0], M_n[2][0],
        M_n[0][1], M_n[1][1], M_n[2][1],
        M_n[0][2], M_n[1][2], M_n[2][2]
    };
    const SmallSvd msvd = compute_small_svd(M_arr, 3, 3);
    if (!msvd.ok) return false;

    const double scale_est = (msvd.S[0] + msvd.S[1] + msvd.S[2]) / 3.0;
    if (scale_est < 1e-12) return false;

    glm::dmat3 R_std = project_to_so3(M_n);
    glm::dvec3 t_std = (t_n / scale_est) / s - R_std * mean;

    // Convert +Z std camera extrinsics back to Observe (-Z forward, +Y up):
    // X_std = R_std * X_world + t_std, and X_obs = S * X_std -> R_obs = S * R_std, t_obs = S * t_std
    const glm::dmat3 S(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    out_pose.R = S * R_std;
    out_pose.t = S * t_std;
    return true;
}

// Planar Homography PnP solver from >= 4 coplanar (or near-coplanar) 3D-2D correspondences.
// Completely immune to the planar degeneracy that breaks 6-point linear DLT on flat walls, shelves, and desks!
bool solve_pnp_planar_homography(const std::vector<glm::dvec3>& Xw,
                                 const std::vector<glm::dvec2>& obs_norm,
                                 Extrinsics& out_pose) {
    const std::size_t n = Xw.size();
    if (n < 4 || obs_norm.size() != n) return false;

    glm::dvec3 mean(0.0);
    for (const auto& p : Xw) mean += p;
    mean /= static_cast<double>(n);

    // Fit local orthonormal plane basis [e1, e2, e3] via SVD of centered 3D points
    std::vector<double> D(n * 3, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::dvec3 d = Xw[i] - mean;
        D[i * 3 + 0] = d.x;
        D[i * 3 + 1] = d.y;
        D[i * 3 + 2] = d.z;
    }
    const SmallSvd psvd = compute_small_svd(D.data(), static_cast<int>(n), 3);
    if (!psvd.ok || psvd.S[0] < 1e-8 || psvd.S[1] < 1e-8) return false;

    glm::dvec3 e1(psvd.V[0 * 3 + 0], psvd.V[1 * 3 + 0], psvd.V[2 * 3 + 0]);
    glm::dvec3 e2(psvd.V[0 * 3 + 1], psvd.V[1 * 3 + 1], psvd.V[2 * 3 + 1]);
    glm::dvec3 e3 = glm::cross(e1, e2);
    const double e3_len = glm::length(e3);
    if (e3_len < 1e-6) return false;
    e3 /= e3_len;
    const glm::dmat3 R_plane(e1, e2, e3); // columns are e1, e2, e3 (det = +1)

    // Project onto local 2D plane coords (u, v) and normalize scale for numerical stability
    std::vector<glm::dvec2> uv(n);
    double avg_r = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const glm::dvec3 d = Xw[i] - mean;
        uv[i] = {glm::dot(d, e1), glm::dot(d, e2)};
        avg_r += glm::length(uv[i]);
    }
    avg_r /= static_cast<double>(n);
    if (avg_r < 1e-8) return false;
    const double s_p = std::sqrt(2.0) / avg_r;

    // Solve 2n x 9 homography DLT: lambda * [x_std, y_std, 1]^T = H_n * [s_p*u, s_p*v, 1]^T
    std::vector<double> A(n * 18, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double u = uv[i].x * s_p;
        const double v = uv[i].y * s_p;
        const glm::dvec2 p = to_std_norm(obs_norm[i]);
        const std::size_t r0 = (2 * i) * 9;
        const std::size_t r1 = (2 * i + 1) * 9;
        A[r0 + 0] = -u; A[r0 + 1] = -v; A[r0 + 2] = -1.0;
        A[r0 + 6] = p.x * u; A[r0 + 7] = p.x * v; A[r0 + 8] = p.x;
        A[r1 + 3] = -u; A[r1 + 4] = -v; A[r1 + 5] = -1.0;
        A[r1 + 6] = p.y * u; A[r1 + 7] = p.y * v; A[r1 + 8] = p.y;
    }

    const SmallSvd hsv = compute_small_svd(A.data(), static_cast<int>(n * 2), 9);
    if (!hsv.ok) return false;

    double h[9];
    for (int j = 0; j < 9; ++j) h[j] = hsv.V[static_cast<std::size_t>(j) * 9 + 8];
    // Un-normalize columns 0 and 1 by s_p: H = H_n * diag(s_p, s_p, 1)
    glm::dvec3 h1(h[0] * s_p, h[3] * s_p, h[6] * s_p);
    glm::dvec3 h2(h[1] * s_p, h[4] * s_p, h[7] * s_p);
    glm::dvec3 h3(h[2], h[5], h[8]);

    // Enforce positive depth at plane centroid (h3.z > 0 in +Z std camera)
    if (h3.z < 0.0) {
        h1 = -h1;
        h2 = -h2;
        h3 = -h3;
    }
    const double n1 = glm::length(h1);
    const double n2 = glm::length(h2);
    const double alpha = 0.5 * (n1 + n2);
    if (alpha < 1e-10 || n1 < 1e-10 || n2 < 1e-10) return false;

    const glm::dvec3 c1 = h1 / n1;
    const glm::dvec3 c2 = h2 / n2;
    const glm::dvec3 c3 = glm::cross(c1, c2);
    const glm::dmat3 R_local = project_to_so3(glm::dmat3(c1, c2, c3));
    const glm::dvec3 t_plane = h3 / alpha;

    const glm::dmat3 R_std = R_local * glm::transpose(R_plane);
    const glm::dvec3 t_std = t_plane - R_std * mean;

    const glm::dmat3 S(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    out_pose.R = S * R_std;
    out_pose.t = S * t_std;
    return std::isfinite(out_pose.t.x) && std::isfinite(out_pose.t.y) && std::isfinite(out_pose.t.z);
}

} // namespace

// One-sided Jacobi SVD on M x N matrix (robust, accurate, zero external dependencies)
SmallSvd compute_small_svd(const double* A, int rows, int cols) {
    SmallSvd res;
    if (!A || rows <= 0 || cols <= 0 || cols > 16) return res;
    res.rows = rows;
    res.cols = cols;

    // Store columns of B = A (each column has `rows` elements) for fast dot products
    std::vector<std::vector<double>> B(static_cast<std::size_t>(cols), std::vector<double>(static_cast<std::size_t>(rows), 0.0));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            B[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)] = A[static_cast<std::size_t>(r) * cols + c];
        }
    }

    // V starts as Identity (cols x cols, stored column-wise as Vcol[c][r])
    std::vector<std::vector<double>> Vcol(static_cast<std::size_t>(cols), std::vector<double>(static_cast<std::size_t>(cols), 0.0));
    for (int c = 0; c < cols; ++c) {
        Vcol[static_cast<std::size_t>(c)][static_cast<std::size_t>(c)] = 1.0;
    }

    constexpr int kMaxSweeps = 40;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        bool converged = true;
        for (int p = 0; p < cols - 1; ++p) {
            for (int q = p + 1; q < cols; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                const auto& Bp = B[static_cast<std::size_t>(p)];
                const auto& Bq = B[static_cast<std::size_t>(q)];
                for (int r = 0; r < rows; ++r) {
                    app += Bp[static_cast<std::size_t>(r)] * Bp[static_cast<std::size_t>(r)];
                    aqq += Bq[static_cast<std::size_t>(r)] * Bq[static_cast<std::size_t>(r)];
                    apq += Bp[static_cast<std::size_t>(r)] * Bq[static_cast<std::size_t>(r)];
                }
                const double denom = std::sqrt(app * aqq);
                if (denom < 1e-18 || std::abs(apq) <= 1e-13 * denom) continue;

                converged = false;
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double cs = 1.0 / std::sqrt(1.0 + t * t);
                const double sn = t * cs;

                auto& Bpm = B[static_cast<std::size_t>(p)];
                auto& Bqm = B[static_cast<std::size_t>(q)];
                for (int r = 0; r < rows; ++r) {
                    const double vp = Bpm[static_cast<std::size_t>(r)];
                    const double vq = Bqm[static_cast<std::size_t>(r)];
                    Bpm[static_cast<std::size_t>(r)] = cs * vp - sn * vq;
                    Bqm[static_cast<std::size_t>(r)] = sn * vp + cs * vq;
                }

                auto& Vpm = Vcol[static_cast<std::size_t>(p)];
                auto& Vqm = Vcol[static_cast<std::size_t>(q)];
                for (int r = 0; r < cols; ++r) {
                    const double vp = Vpm[static_cast<std::size_t>(r)];
                    const double vq = Vqm[static_cast<std::size_t>(r)];
                    Vpm[static_cast<std::size_t>(r)] = cs * vp - sn * vq;
                    Vqm[static_cast<std::size_t>(r)] = sn * vp + cs * vq;
                }
            }
        }
        if (converged) break;
    }

    std::vector<double> sigmas(static_cast<std::size_t>(cols), 0.0);
    std::vector<int> order(static_cast<std::size_t>(cols));
    std::iota(order.begin(), order.end(), 0);
    for (int c = 0; c < cols; ++c) {
        double n2 = 0.0;
        for (int r = 0; r < rows; ++r) {
            const double v = B[static_cast<std::size_t>(c)][static_cast<std::size_t>(r)];
            n2 += v * v;
        }
        sigmas[static_cast<std::size_t>(c)] = std::sqrt(n2);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return sigmas[static_cast<std::size_t>(a)] > sigmas[static_cast<std::size_t>(b)];
    });

    res.S.resize(static_cast<std::size_t>(cols));
    res.U.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.0);
    res.V.assign(static_cast<std::size_t>(cols) * static_cast<std::size_t>(cols), 0.0);

    for (int j = 0; j < cols; ++j) {
        const int src_c = order[static_cast<std::size_t>(j)];
        const double s = sigmas[static_cast<std::size_t>(src_c)];
        res.S[static_cast<std::size_t>(j)] = s;
        for (int r = 0; r < rows; ++r) {
            res.U[static_cast<std::size_t>(r) * cols + j] = (s > 1e-12)
                ? (B[static_cast<std::size_t>(src_c)][static_cast<std::size_t>(r)] / s)
                : 0.0;
        }
        for (int r = 0; r < cols; ++r) {
            res.V[static_cast<std::size_t>(r) * cols + j] = Vcol[static_cast<std::size_t>(src_c)][static_cast<std::size_t>(r)];
        }
    }

    // Complete orthonormal basis of U for rank-deficient square matrices (critical for rank-2 Essential Matrix decomposition!)
    if (rows == cols) {
        for (int j = 0; j < cols; ++j) {
            if (res.S[static_cast<std::size_t>(j)] > 1e-12) continue;
            // Find canonical basis vector e_k least aligned with existing columns 0..j-1 and Gram-Schmidt orthogonalize
            int best_k = 0;
            double best_norm2 = -1.0;
            std::vector<double> best_vec(static_cast<std::size_t>(rows), 0.0);
            for (int k = 0; k < rows; ++k) {
                std::vector<double> v(static_cast<std::size_t>(rows), 0.0);
                v[static_cast<std::size_t>(k)] = 1.0;
                for (int prev = 0; prev < j; ++prev) {
                    double dot = 0.0;
                    for (int r = 0; r < rows; ++r) {
                        dot += v[static_cast<std::size_t>(r)] * res.U[static_cast<std::size_t>(r) * cols + prev];
                    }
                    for (int r = 0; r < rows; ++r) {
                        v[static_cast<std::size_t>(r)] -= dot * res.U[static_cast<std::size_t>(r) * cols + prev];
                    }
                }
                double n2 = 0.0;
                for (double val : v) n2 += val * val;
                if (n2 > best_norm2) {
                    best_norm2 = n2;
                    best_k = k;
                    best_vec = std::move(v);
                }
            }
            (void)best_k;
            const double inv_n = (best_norm2 > 1e-18) ? (1.0 / std::sqrt(best_norm2)) : 0.0;
            for (int r = 0; r < rows; ++r) {
                res.U[static_cast<std::size_t>(r) * cols + j] = best_vec[static_cast<std::size_t>(r)] * inv_n;
            }
        }
    }
    res.ok = true;
    return res;
}

bool solve_spd_system(const std::vector<double>& A,
                      const std::vector<double>& b,
                      int n,
                      std::vector<double>& x) {
    if (n <= 0 || A.size() < static_cast<std::size_t>(n) * n || b.size() < static_cast<std::size_t>(n)) {
        return false;
    }
    // Gaussian elimination with partial pivoting (numerically rock-solid for small dense systems <= 16)
    std::vector<double> M(static_cast<std::size_t>(n) * static_cast<std::size_t>(n + 1));
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            M[static_cast<std::size_t>(r) * (n + 1) + c] = A[static_cast<std::size_t>(r) * n + c];
        }
        M[static_cast<std::size_t>(r) * (n + 1) + n] = b[static_cast<std::size_t>(r)];
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = std::abs(M[static_cast<std::size_t>(col) * (n + 1) + col]);
        for (int r = col + 1; r < n; ++r) {
            const double val = std::abs(M[static_cast<std::size_t>(r) * (n + 1) + col]);
            if (val > max_abs) {
                max_abs = val;
                pivot = r;
            }
        }
        if (max_abs < 1e-14 || !std::isfinite(max_abs)) return false;
        if (pivot != col) {
            for (int c = col; c <= n; ++c) {
                std::swap(M[static_cast<std::size_t>(col) * (n + 1) + c],
                          M[static_cast<std::size_t>(pivot) * (n + 1) + c]);
            }
        }
        const double diag = M[static_cast<std::size_t>(col) * (n + 1) + col];
        for (int r = col + 1; r < n; ++r) {
            const double factor = M[static_cast<std::size_t>(r) * (n + 1) + col] / diag;
            for (int c = col; c <= n; ++c) {
                M[static_cast<std::size_t>(r) * (n + 1) + c] -= factor * M[static_cast<std::size_t>(col) * (n + 1) + c];
            }
        }
    }

    x.assign(static_cast<std::size_t>(n), 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double sum = M[static_cast<std::size_t>(r) * (n + 1) + n];
        for (int c = r + 1; c < n; ++c) {
            sum -= M[static_cast<std::size_t>(r) * (n + 1) + c] * x[static_cast<std::size_t>(c)];
        }
        const double diag = M[static_cast<std::size_t>(r) * (n + 1) + r];
        if (std::abs(diag) < 1e-14) return false;
        x[static_cast<std::size_t>(r)] = sum / diag;
        if (!std::isfinite(x[static_cast<std::size_t>(r)])) return false;
    }
    return true;
}

bool estimate_essential_8point(const std::vector<glm::dvec2>& pts1_norm,
                               const std::vector<glm::dvec2>& pts2_norm,
                               glm::dmat3& E_out) {
    const std::size_t n = pts1_norm.size();
    if (n < 8 || pts2_norm.size() != n) return false;

    // Convert Observe normalized coords to standard +Z pinhole coords & apply Hartley normalization
    auto normalize_2d = [](const std::vector<glm::dvec2>& obs_pts,
                           std::vector<glm::dvec2>& out_pts,
                           glm::dmat3& T_out) -> bool {
        glm::dvec2 mean(0.0);
        out_pts.resize(obs_pts.size());
        for (std::size_t i = 0; i < obs_pts.size(); ++i) {
            out_pts[i] = to_std_norm(obs_pts[i]);
            mean += out_pts[i];
        }
        mean /= static_cast<double>(obs_pts.size());
        double avg_d = 0.0;
        for (const auto& p : out_pts) avg_d += glm::length(p - mean);
        avg_d /= static_cast<double>(obs_pts.size());
        if (avg_d < 1e-9) return false;
        const double s = std::sqrt(2.0) / avg_d;
        for (auto& p : out_pts) p = (p - mean) * s;
        T_out = glm::dmat3(
            s, 0.0, 0.0,
            0.0, s, 0.0,
            -s * mean.x, -s * mean.y, 1.0);
        return true;
    };

    std::vector<glm::dvec2> p1, p2;
    glm::dmat3 T1, T2;
    if (!normalize_2d(pts1_norm, p1, T1) || !normalize_2d(pts2_norm, p2, T2)) {
        return false;
    }

    // Build N x 9 constraint matrix: x2^T * E * x1 = 0
    std::vector<double> A(n * 9, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double x1 = p1[i].x, y1 = p1[i].y;
        const double x2 = p2[i].x, y2 = p2[i].y;
        const std::size_t r = i * 9;
        A[r + 0] = x2 * x1; A[r + 1] = x2 * y1; A[r + 2] = x2;
        A[r + 3] = y2 * x1; A[r + 4] = y2 * y1; A[r + 5] = y2;
        A[r + 6] = x1;      A[r + 7] = y1;      A[r + 8] = 1.0;
    }

    const SmallSvd svd = compute_small_svd(A.data(), static_cast<int>(n), 9);
    if (!svd.ok) return false;

    double e[9];
    for (int j = 0; j < 9; ++j) e[j] = svd.V[static_cast<std::size_t>(j) * 9 + 8];
    // Row-major e -> column-major glm::dmat3
    glm::dmat3 E_norm(
        e[0], e[3], e[6],
        e[1], e[4], e[7],
        e[2], e[5], e[8]);

    glm::dmat3 E_raw = glm::transpose(T2) * E_norm * T1;

    // Enforce Essential Matrix rank-2 constraint: singular values (s, s, 0)
    double Er[9] = {
        E_raw[0][0], E_raw[1][0], E_raw[2][0],
        E_raw[0][1], E_raw[1][1], E_raw[2][1],
        E_raw[0][2], E_raw[1][2], E_raw[2][2]
    };
    const SmallSvd esvd = compute_small_svd(Er, 3, 3);
    if (!esvd.ok || esvd.S[0] < 1e-12) return false;

    glm::dmat3 U, V;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            U[c][r] = esvd.U[static_cast<std::size_t>(r) * 3 + c];
            V[c][r] = esvd.V[static_cast<std::size_t>(r) * 3 + c];
        }
    }
    const double s_avg = 0.5 * (esvd.S[0] + esvd.S[1]);
    glm::dmat3 D(0.0);
    D[0][0] = s_avg;
    D[1][1] = s_avg;
    E_out = U * D * glm::transpose(V);
    return true;
}

bool triangulate_point_two_view(const Extrinsics& cam1,
                                const Extrinsics& cam2,
                                const glm::dvec2& norm1,
                                const glm::dvec2& norm2,
                                glm::dvec3& Xw_out) {
    // Convert both cameras and normalized rays to +Z pinhole for standard DLT
    const glm::dmat3 S(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    const glm::dmat3 R1 = S * cam1.R;
    const glm::dvec3 t1 = S * cam1.t;
    const glm::dmat3 R2 = S * cam2.R;
    const glm::dvec3 t2 = S * cam2.t;
    const glm::dvec2 p1 = to_std_norm(norm1);
    const glm::dvec2 p2 = to_std_norm(norm2);

    auto row_of = [](const glm::dmat3& R, const glm::dvec3& t, int r) -> glm::dvec4 {
        return {R[0][r], R[1][r], R[2][r], t[r]};
    };
    const glm::dvec4 rows[4] = {
        p1.x * row_of(R1, t1, 2) - row_of(R1, t1, 0),
        p1.y * row_of(R1, t1, 2) - row_of(R1, t1, 1),
        p2.x * row_of(R2, t2, 2) - row_of(R2, t2, 0),
        p2.y * row_of(R2, t2, 2) - row_of(R2, t2, 1)
    };
    double A[16];
    for (int r = 0; r < 4; ++r) {
        A[r * 4 + 0] = rows[r].x;
        A[r * 4 + 1] = rows[r].y;
        A[r * 4 + 2] = rows[r].z;
        A[r * 4 + 3] = rows[r].w;
    }
    const SmallSvd svd = compute_small_svd(A, 4, 4);
    if (!svd.ok) return false;
    const double w = svd.V[3 * 4 + 3];
    if (std::abs(w) < 1e-12) return false;
    Xw_out = {svd.V[0 * 4 + 3] / w, svd.V[1 * 4 + 3] / w, svd.V[2 * 4 + 3] / w};
    return std::isfinite(Xw_out.x) && std::isfinite(Xw_out.y) && std::isfinite(Xw_out.z);
}

bool triangulate_point_multi_view(const std::vector<Extrinsics>& cams,
                                  const std::vector<glm::dvec2>& norms,
                                  glm::dvec3& Xw_out) {
    const std::size_t n = cams.size();
    if (n < 2 || norms.size() != n) return false;
    if (n == 2) return triangulate_point_two_view(cams[0], cams[1], norms[0], norms[1], Xw_out);

    const glm::dmat3 S(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    std::vector<double> A(n * 8, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::dmat3 Ri = S * cams[i].R;
        const glm::dvec3 ti = S * cams[i].t;
        const glm::dvec2 pi = to_std_norm(norms[i]);
        auto row_of = [&](int r) -> glm::dvec4 { return {Ri[0][r], Ri[1][r], Ri[2][r], ti[r]}; };
        const glm::dvec4 r0 = pi.x * row_of(2) - row_of(0);
        const glm::dvec4 r1 = pi.y * row_of(2) - row_of(1);
        const std::size_t o0 = (2 * i) * 4;
        const std::size_t o1 = (2 * i + 1) * 4;
        A[o0 + 0] = r0.x; A[o0 + 1] = r0.y; A[o0 + 2] = r0.z; A[o0 + 3] = r0.w;
        A[o1 + 0] = r1.x; A[o1 + 1] = r1.y; A[o1 + 2] = r1.z; A[o1 + 3] = r1.w;
    }
    const SmallSvd svd = compute_small_svd(A.data(), static_cast<int>(n * 2), 4);
    if (!svd.ok) return false;
    const double w = svd.V[3 * 4 + 3];
    if (std::abs(w) < 1e-12) return false;
    Xw_out = {svd.V[0 * 4 + 3] / w, svd.V[1 * 4 + 3] / w, svd.V[2 * 4 + 3] / w};
    return std::isfinite(Xw_out.x) && std::isfinite(Xw_out.y) && std::isfinite(Xw_out.z);
}

double triangulation_angle_deg(const glm::dvec3& c1,
                               const glm::dvec3& c2,
                               const glm::dvec3& Xw) noexcept {
    const glm::dvec3 v1 = Xw - c1;
    const glm::dvec3 v2 = Xw - c2;
    const double l1 = glm::length(v1);
    const double l2 = glm::length(v2);
    if (l1 < 1e-9 || l2 < 1e-9) return 0.0;
    const double cos_a = std::clamp(glm::dot(v1, v2) / (l1 * l2), -1.0, 1.0);
    return std::acos(cos_a) * (180.0 / kPi);
}

double reprojection_error_px(const Extrinsics& cam,
                             const IntrinsicsMatrix& K,
                             const glm::dvec3& Xw,
                             const glm::dvec2& obs_px) noexcept {
    const glm::dvec3 Xc = cam.world_to_cam(Xw);
    if (Xc.z >= -1e-6) return 1e9;
    const glm::dvec2 pred = K.project_cam(Xc);
    return glm::length(pred - obs_px);
}

RansacEssentialResult estimate_essential_ransac(const std::vector<glm::dvec2>& pts1_px,
                                                const std::vector<glm::dvec2>& pts2_px,
                                                const IntrinsicsMatrix& K1,
                                                const IntrinsicsMatrix& K2,
                                                double inlier_thresh_px,
                                                int max_iterations,
                                                std::uint32_t seed,
                                                int min_inliers) {
    RansacEssentialResult best;
    const std::size_t n = pts1_px.size();
    const std::size_t req_inliers = static_cast<std::size_t>(std::max(8, min_inliers));
    if (n < req_inliers || pts2_px.size() != n) return best;

    std::vector<glm::dvec2> n1(n), n2(n);
    std::vector<glm::dvec3> x1_std(n), x2_std(n);
    for (std::size_t i = 0; i < n; ++i) {
        n1[i] = K1.pixel_to_norm(pts1_px[i]);
        n2[i] = K2.pixel_to_norm(pts2_px[i]);
        const glm::dvec2 s1 = to_std_norm(n1[i]);
        const glm::dvec2 s2 = to_std_norm(n2[i]);
        x1_std[i] = {s1.x, s1.y, 1.0};
        x2_std[i] = {s2.x, s2.y, 1.0};
    }

    const double avg_f = 0.5 * (K1.fx + K2.fx);
    const double thresh_norm_sq = (inlier_thresh_px / std::max(1.0, avg_f)) *
                                  (inlier_thresh_px / std::max(1.0, avg_f));

    FastRng rng{seed};
    std::vector<std::size_t> sample;
    std::vector<glm::dvec2> s1(8), s2(8);
    std::vector<std::size_t> best_inliers;
    glm::dmat3 best_E(0.0);

    for (int iter = 0; iter < max_iterations; ++iter) {
        if (!pick_distinct_indices(rng, n, 8, sample)) break;
        for (std::size_t k = 0; k < 8; ++k) {
            s1[k] = n1[sample[k]];
            s2[k] = n2[sample[k]];
        }
        glm::dmat3 E;
        if (!estimate_essential_8point(s1, s2, E)) continue;

        const glm::dmat3 Et = glm::transpose(E);
        std::vector<std::size_t> inliers;
        inliers.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const glm::dvec3 Ex1 = E * x1_std[i];
            const glm::dvec3 Etx2 = Et * x2_std[i];
            const double num = glm::dot(x2_std[i], Ex1);
            const double denom = Ex1.x * Ex1.x + Ex1.y * Ex1.y + Etx2.x * Etx2.x + Etx2.y * Etx2.y;
            if (denom > 1e-18 && (num * num / denom) <= thresh_norm_sq) {
                inliers.push_back(i);
            }
        }
        if (inliers.size() > best_inliers.size()) {
            best_inliers = std::move(inliers);
            best_E = E;
            // Adaptive RANSAC early exit when inlier ratio is high
            const double ratio = static_cast<double>(best_inliers.size()) / static_cast<double>(n);
            if (ratio > 0.75 && iter > 120) break;
        }
    }

    if (best_inliers.size() < req_inliers) return best;

    // Refit Essential Matrix on all inliers and only accept if inlier count does not degrade
    std::vector<glm::dvec2> in_n1, in_n2;
    in_n1.reserve(best_inliers.size());
    in_n2.reserve(best_inliers.size());
    for (std::size_t idx : best_inliers) {
        in_n1.push_back(n1[idx]);
        in_n2.push_back(n2[idx]);
    }
    glm::dmat3 E_ref = best_E;
    if (estimate_essential_8point(in_n1, in_n2, E_ref)) {
        const glm::dmat3 Et_ref = glm::transpose(E_ref);
        std::vector<std::size_t> ref_inliers;
        ref_inliers.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const glm::dvec3 Ex1 = E_ref * x1_std[i];
            const glm::dvec3 Etx2 = Et_ref * x2_std[i];
            const double num = glm::dot(x2_std[i], Ex1);
            const double denom = Ex1.x * Ex1.x + Ex1.y * Ex1.y + Etx2.x * Etx2.x + Etx2.y * Etx2.y;
            if (denom > 1e-18 && (num * num / denom) <= thresh_norm_sq) {
                ref_inliers.push_back(i);
            }
        }
        if (ref_inliers.size() >= best_inliers.size()) {
            best_E = E_ref;
            best_inliers = std::move(ref_inliers);
        }
    }

    // Decompose E_std into 4 candidate (R_std, t_std) pairs and test cheirality in Observe coords
    double Ear[9] = {
        best_E[0][0], best_E[1][0], best_E[2][0],
        best_E[0][1], best_E[1][1], best_E[2][1],
        best_E[0][2], best_E[1][2], best_E[2][2]
    };
    const SmallSvd svd = compute_small_svd(Ear, 3, 3);
    if (!svd.ok) return best;

    glm::dmat3 U, V;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            U[c][r] = svd.U[static_cast<std::size_t>(r) * 3 + c];
            V[c][r] = svd.V[static_cast<std::size_t>(r) * 3 + c];
        }
    }
    if (glm::length(U[2]) < 0.5) {
        U[2] = glm::normalize(glm::cross(U[0], U[1]));
    }
    if (glm::determinant(U) < 0.0) U[2] = -U[2];
    if (glm::determinant(V) < 0.0) V[2] = -V[2];

    const glm::dmat3 W(
        0.0, 1.0, 0.0,
        -1.0, 0.0, 0.0,
        0.0, 0.0, 1.0);
    const glm::dmat3 R_a = U * W * glm::transpose(V);
    const glm::dmat3 R_b = U * glm::transpose(W) * glm::transpose(V);
    const glm::dvec3 t_u = glm::normalize(U[2]);

    const Extrinsics cam1_id;
    const std::array<Extrinsics, 4> cands = {{
        {convert_R_std_to_obs(R_a), convert_t_std_to_obs( t_u)},
        {convert_R_std_to_obs(R_a), convert_t_std_to_obs(-t_u)},
        {convert_R_std_to_obs(R_b), convert_t_std_to_obs( t_u)},
        {convert_R_std_to_obs(R_b), convert_t_std_to_obs(-t_u)}
    }};

    std::size_t best_cheirality = 0;
    Extrinsics chosen;
    std::vector<double> best_angles;
    std::vector<std::size_t> best_cheirality_inliers;

    for (const auto& cand : cands) {
        std::size_t valid = 0;
        std::vector<double> angles;
        std::vector<std::size_t> valid_inliers;
        angles.reserve(best_inliers.size());
        valid_inliers.reserve(best_inliers.size());
        const glm::dvec3 c1 = cam1_id.camera_center();
        const glm::dvec3 c2 = cand.camera_center();
        for (std::size_t idx : best_inliers) {
            glm::dvec3 Xw;
            if (!triangulate_point_two_view(cam1_id, cand, n1[idx], n2[idx], Xw)) continue;
            const glm::dvec3 Xc1 = cam1_id.world_to_cam(Xw);
            const glm::dvec3 Xc2 = cand.world_to_cam(Xw);
            if (Xc1.z < -1e-4 && Xc2.z < -1e-4 && glm::length(Xw) < 500.0) {
                ++valid;
                angles.push_back(triangulation_angle_deg(c1, c2, Xw));
                valid_inliers.push_back(idx);
            }
        }
        if (valid > best_cheirality) {
            best_cheirality = valid;
            chosen = cand;
            best_angles = std::move(angles);
            best_cheirality_inliers = std::move(valid_inliers);
        }
    }

    const std::size_t min_cheirality = std::max<std::size_t>(8, (req_inliers * 3) / 4);
    if (best_cheirality < min_cheirality) return best;

    best.ok = true;
    best.E = best_E;
    best.cam2_rel = chosen;
    best.inliers = (best_cheirality_inliers.size() >= req_inliers)
        ? std::move(best_cheirality_inliers)
        : std::move(best_inliers);
    if (!best_angles.empty()) {
        std::sort(best_angles.begin(), best_angles.end());
        best.median_parallax_deg = best_angles[best_angles.size() / 2];
    }
    return best;
}

glm::dmat3 so3_exp(const glm::dvec3& omega) noexcept {
    const double theta = glm::length(omega);
    if (theta < 1e-10) {
        return glm::dmat3(
            1.0, omega.z, -omega.y,
            -omega.z, 1.0, omega.x,
            omega.y, -omega.x, 1.0);
    }
    const glm::dvec3 a = omega / theta;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const double ic = 1.0 - c;
    // Column-major glm::dmat3 for Rodrigues R = I + sin(t)[a]_x + (1-cos(t))[a]_x^2
    return glm::dmat3(
        c + a.x * a.x * ic,         a.y * a.x * ic + a.z * s,   a.z * a.x * ic - a.y * s,
        a.x * a.y * ic - a.z * s,   c + a.y * a.y * ic,         a.z * a.y * ic + a.x * s,
        a.x * a.z * ic + a.y * s,   a.y * a.z * ic - a.x * s,   c + a.z * a.z * ic);
}

double refine_pose_lm(Extrinsics& pose,
                      const IntrinsicsMatrix& K,
                      const std::vector<glm::dvec3>& world_pts,
                      const std::vector<glm::dvec2>& obs_px,
                      const std::vector<double>& obs_weights,
                      const PosePriorTerm& prior,
                      int max_iters) {
    const std::size_t n = world_pts.size();
    if (n < 4 || obs_px.size() != n) return 1e9;

    // Scale Huber delta smoothly for high-resolution phone photos (>1280px) while keeping 3.0px on <=1280px
    const double approx_dim = std::max(K.cx * 2.0, K.cy * 2.0);
    const double huber_delta = std::max(3.0, 3.0 * (approx_dim / 1280.0));
    double lambda = 1e-3;

    auto eval_cost = [&](const Extrinsics& p, double* out_mean_err) -> double {
        double cost = 0.0;
        double err_sum = 0.0;
        std::size_t valid = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double w = (i < obs_weights.size()) ? obs_weights[i] : 1.0;
            const glm::dvec3 Xc = p.world_to_cam(world_pts[i]);
            if (Xc.z >= -1e-4) {
                cost += 1e4 * w;
                continue;
            }
            const glm::dvec2 r = K.project_cam(Xc) - obs_px[i];
            const double e = glm::length(r);
            err_sum += e;
            ++valid;
            if (e <= huber_delta) {
                cost += 0.5 * w * e * e;
            } else {
                cost += w * huber_delta * (e - 0.5 * huber_delta);
            }
        }
        if (prior.enabled && prior.weight_pos > 0.0) {
            const glm::dvec3 dc = p.camera_center() - prior.prior_center;
            cost += 0.5 * prior.weight_pos * prior.weight_pos * glm::dot(dc, dc);
        }
        if (out_mean_err) *out_mean_err = valid > 0 ? (err_sum / static_cast<double>(valid)) : 1e9;
        return cost;
    };

    double mean_err = 1e9;
    double cur_cost = eval_cost(pose, &mean_err);

    // Parameterization: left perturbation on camera coordinates: Xc' = exp([w]_x) * Xc + dt
    for (int iter = 0; iter < max_iters; ++iter) {
        std::vector<double> H(36, 0.0);
        std::vector<double> g(6, 0.0);

        for (std::size_t i = 0; i < n; ++i) {
            const glm::dvec3 Xc = pose.world_to_cam(world_pts[i]);
            if (Xc.z >= -1e-4) continue;

            const glm::dvec2 r = K.project_cam(Xc) - obs_px[i];
            const double e = glm::length(r);
            double w = (i < obs_weights.size()) ? obs_weights[i] : 1.0;
            if (e > huber_delta) w *= (huber_delta / e);

            // Exact 2x3 Jacobian d(u, v) / d(Xc) including radial distortion (k1, k2)
            double Jp[2][3];
            K.project_jacobian_cam(Xc, Jp);
            // d(Xc) / d(omega, dt) = [ -[Xc]_x | I ]
            // -[Xc]_x = [ 0, Z, -Y; -Z, 0, X; Y, -X, 0 ]
            const double skew[3][3] = {
                {0.0, Xc.z, -Xc.y},
                {-Xc.z, 0.0, Xc.x},
                {Xc.y, -Xc.x, 0.0}
            };

            double J[2][6];
            for (int row = 0; row < 2; ++row) {
                for (int col = 0; col < 3; ++col) {
                    J[row][col] = Jp[row][0] * skew[0][col] + Jp[row][1] * skew[1][col] + Jp[row][2] * skew[2][col];
                    J[row][col + 3] = Jp[row][col];
                }
            }

            for (int a = 0; a < 6; ++a) {
                g[static_cast<std::size_t>(a)] += w * (J[0][a] * r.x + J[1][a] * r.y);
                for (int b = 0; b < 6; ++b) {
                    H[static_cast<std::size_t>(a) * 6 + b] += w * (J[0][a] * J[0][b] + J[1][a] * J[1][b]);
                }
            }
        }

        // Soft camera center prior: C = -R^T * t -> dC/dt = -R^T, dC/domega = R^T * [t]_x (approx small)
        if (prior.enabled && prior.weight_pos > 0.0) {
            const double wp2 = prior.weight_pos * prior.weight_pos;
            const glm::dvec3 dc = pose.camera_center() - prior.prior_center;
            const glm::dmat3 Rt = glm::transpose(pose.R);
            const glm::dvec3 grad_t = -(pose.R * dc); // (-R^T)^T * dc = -R * dc
            for (int a = 0; a < 3; ++a) {
                g[static_cast<std::size_t>(a + 3)] += wp2 * grad_t[a];
                H[static_cast<std::size_t>(a + 3) * 6 + (a + 3)] += wp2;
            }
            (void)Rt;
        }

        for (int a = 0; a < 6; ++a) {
            H[static_cast<std::size_t>(a) * 6 + a] += lambda * (1.0 + H[static_cast<std::size_t>(a) * 6 + a]);
        }

        std::vector<double> rhs(6);
        for (int a = 0; a < 6; ++a) rhs[static_cast<std::size_t>(a)] = -g[static_cast<std::size_t>(a)];

        std::vector<double> step;
        if (!solve_spd_system(H, rhs, 6, step)) {
            lambda *= 10.0;
            continue;
        }

        const glm::dvec3 dw(step[0], step[1], step[2]);
        const glm::dvec3 dt(step[3], step[4], step[5]);
        if (glm::length(dw) < 1e-8 && glm::length(dt) < 1e-8) break;

        Extrinsics cand;
        const glm::dmat3 dR = so3_exp(dw);
        cand.R = project_to_so3(dR * pose.R);
        cand.t = dR * pose.t + dt;

        double cand_err = 1e9;
        const double cand_cost = eval_cost(cand, &cand_err);
        if (cand_cost < cur_cost) {
            pose = cand;
            cur_cost = cand_cost;
            mean_err = cand_err;
            lambda = std::max(1e-6, lambda * 0.35);
        } else {
            lambda = std::min(1e6, lambda * 5.0);
        }
    }

    return mean_err;
}

RansacPnpResult estimate_pnp_ransac(const std::vector<glm::dvec3>& world_pts,
                                    const std::vector<glm::dvec2>& obs_px,
                                    const std::vector<double>& obs_weights,
                                    const IntrinsicsMatrix& K,
                                    const PosePriorTerm& prior,
                                    double inlier_thresh_px,
                                    int max_iterations,
                                    std::uint32_t seed,
                                    int min_inliers) {
    RansacPnpResult best;
    const std::size_t n = world_pts.size();
    const std::size_t req_inliers = static_cast<std::size_t>(std::max(5, min_inliers));
    if (n < req_inliers || obs_px.size() != n) return best;

    std::vector<glm::dvec2> norms(n);
    for (std::size_t i = 0; i < n; ++i) {
        norms[i] = K.pixel_to_norm(obs_px[i]);
    }

    FastRng rng{seed};
    std::vector<std::size_t> sample;
    std::vector<glm::dvec3> s_pts6(6);
    std::vector<glm::dvec2> s_norms6(6);
    std::vector<glm::dvec3> s_pts4(4);
    std::vector<glm::dvec2> s_norms4(4);

    for (int iter = 0; iter < max_iterations; ++iter) {
        Extrinsics cand;
        bool solved = false;
        const bool use_planar = (n < 6) || ((iter % 3) == 2);
        if (use_planar) {
            if (!pick_distinct_indices(rng, n, 4, sample)) break;
            for (std::size_t k = 0; k < 4; ++k) {
                s_pts4[k] = world_pts[sample[k]];
                s_norms4[k] = norms[sample[k]];
            }
            solved = solve_pnp_planar_homography(s_pts4, s_norms4, cand);
        } else {
            if (!pick_distinct_indices(rng, n, 6, sample)) break;
            for (std::size_t k = 0; k < 6; ++k) {
                s_pts6[k] = world_pts[sample[k]];
                s_norms6[k] = norms[sample[k]];
            }
            solved = solve_pnp_dlt(s_pts6, s_norms6, cand);
        }
        if (!solved) continue;

        std::vector<std::size_t> inliers;
        inliers.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (reprojection_error_px(cand, K, world_pts[i], obs_px[i]) <= inlier_thresh_px) {
                inliers.push_back(i);
            }
        }
        if (inliers.size() > best.inliers.size()) {
            best.inliers = std::move(inliers);
            best.pose = cand;
            if (static_cast<double>(best.inliers.size()) / static_cast<double>(n) > 0.72 && iter > 120) {
                break;
            }
        }
    }

    if (best.inliers.size() < 4) return best;

    // Refine pose on all inliers using Levenberg-Marquardt + Huber + soft prior
    std::vector<glm::dvec3> in_pts;
    std::vector<glm::dvec2> in_px;
    std::vector<double> in_w;
    in_pts.reserve(best.inliers.size());
    in_px.reserve(best.inliers.size());
    in_w.reserve(best.inliers.size());
    for (std::size_t idx : best.inliers) {
        in_pts.push_back(world_pts[idx]);
        in_px.push_back(obs_px[idx]);
        in_w.push_back(idx < obs_weights.size() ? obs_weights[idx] : 1.0);
    }

    best.mean_error_px = refine_pose_lm(best.pose, K, in_pts, in_px, in_w, prior, 25);

    // Re-collect final inliers after refinement
    std::vector<std::size_t> final_inliers;
    double err_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = reprojection_error_px(best.pose, K, world_pts[i], obs_px[i]);
        if (e <= inlier_thresh_px) {
            final_inliers.push_back(i);
            err_sum += e;
        }
    }
    if (final_inliers.size() < req_inliers) return {};
    best.inliers = std::move(final_inliers);
    best.mean_error_px = err_sum / static_cast<double>(best.inliers.size());
    best.ok = true;
    return best;
}

Sim3Alignment estimate_sim3_umeyama(const std::vector<glm::dvec3>& src,
                                    const std::vector<glm::dvec3>& dst) {
    Sim3Alignment res;
    const std::size_t n = src.size();
    if (n < 2 || dst.size() != n) return res;

    glm::dvec3 mu_s(0.0), mu_d(0.0);
    for (std::size_t i = 0; i < n; ++i) {
        mu_s += src[i];
        mu_d += dst[i];
    }
    mu_s /= static_cast<double>(n);
    mu_d /= static_cast<double>(n);

    double var_s = 0.0;
    glm::dmat3 cov(0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::dvec3 ds = src[i] - mu_s;
        const glm::dvec3 dd = dst[i] - mu_d;
        var_s += glm::dot(ds, ds);
        // cov += dd * ds^T
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                cov[c][r] += dd[r] * ds[c];
            }
        }
    }
    if (var_s < 1e-12) return res;
    cov /= static_cast<double>(n);
    var_s /= static_cast<double>(n);

    double C[9] = {
        cov[0][0], cov[1][0], cov[2][0],
        cov[0][1], cov[1][1], cov[2][1],
        cov[0][2], cov[1][2], cov[2][2]
    };
    const SmallSvd svd = compute_small_svd(C, 3, 3);
    if (!svd.ok) return res;

    glm::dmat3 U, V;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            U[c][r] = svd.U[static_cast<std::size_t>(r) * 3 + c];
            V[c][r] = svd.V[static_cast<std::size_t>(r) * 3 + c];
        }
    }
    glm::dmat3 D(1.0);
    if (glm::determinant(U) * glm::determinant(V) < 0.0) {
        D[2][2] = -1.0;
    }
    res.R = U * D * glm::transpose(V);
    const double trace_ds = svd.S[0] * D[0][0] + svd.S[1] * D[1][1] + svd.S[2] * D[2][2];
    res.scale = std::max(1e-4, trace_ds / var_s);
    res.t = mu_d - res.scale * (res.R * mu_s);
    res.ok = std::isfinite(res.scale);
    return res;
}

} // namespace observe::sfm
