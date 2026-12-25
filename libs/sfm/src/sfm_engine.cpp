#include "observe/sfm/sfm_engine.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace observe::sfm {

namespace {

using namespace observe::core;

constexpr std::array<glm::vec3, 6> kIslandPalette = {{
    {0.24f, 0.84f, 0.46f}, // Island 1: Emerald Green
    {0.26f, 0.72f, 0.98f}, // Island 2: Sky Cyan
    {0.96f, 0.66f, 0.22f}, // Island 3: Warm Amber
    {0.84f, 0.42f, 0.94f}, // Island 4: Violet Magenta
    {0.96f, 0.38f, 0.42f}, // Island 5: Coral Red
    {0.78f, 0.92f, 0.26f}, // Island 6: Lime Yellow
}};

bool is_cancelled(const std::atomic<bool>* cancel_flag) noexcept {
    return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
}

void report_progress(const SfmProgressCallback& cb, float frac, std::string stage, std::string detail = {}) {
    if (!cb) return;
    SfmProgress p;
    p.fraction = std::clamp(frac, 0.0f, 1.0f);
    p.stage = std::move(stage);
    p.detail = std::move(detail);
    cb(p);
}

int choose_thread_count(int requested, std::size_t work_items) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    int t = requested > 0 ? requested : std::clamp(hw, 1, 16);
    t = std::clamp(t, 1, 16);
    if (work_items < static_cast<std::size_t>(t)) {
        t = std::max(1, static_cast<int>(work_items));
    }
    return t;
}

template <typename Fn>
void parallel_for_index(std::size_t count, int max_threads, const std::atomic<bool>* cancel_flag, Fn&& fn) {
    if (count == 0) return;
    const int threads = choose_thread_count(max_threads, count);
    if (threads <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            if (is_cancelled(cancel_flag)) break;
            fn(i);
        }
        return;
    }

    std::atomic<std::size_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            while (!is_cancelled(cancel_flag)) {
                const std::size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                fn(i);
            }
        });
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
}

bool is_finite_vec3(const glm::dvec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool is_finite_mat3(const glm::dmat3& M) noexcept {
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            if (!std::isfinite(M[c][r])) return false;
        }
    }
    return true;
}

struct PairGeometry {
    int i = -1;
    int j = -1;
    std::vector<FeatureMatch> inliers;
    Extrinsics rel_pose; // Pose of j relative to i = Identity
    double median_parallax_deg = 0.0;
};

struct Track3D {
    glm::dvec3 xyz{0.0};
    bool valid = false;
    std::vector<std::pair<int, std::uint32_t>> obs;

    bool has_photo(int photo_idx) const noexcept {
        for (const auto& [pi, _] : obs) {
            if (pi == photo_idx) return true;
        }
        return false;
    }
};

bool solve_3x3(const double A[3][3], const double b[3], double x[3]) noexcept {
    double M[3][4] = {
        {A[0][0], A[0][1], A[0][2], b[0]},
        {A[1][0], A[1][1], A[1][2], b[1]},
        {A[2][0], A[2][1], A[2][2], b[2]},
    };
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double max_a = std::abs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(M[r][col]) > max_a) {
                max_a = std::abs(M[r][col]);
                piv = r;
            }
        }
        if (max_a < 1e-14) return false;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(M[col][c], M[piv][c]);
        }
        const double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; ++r) {
            const double f = M[r][col] * inv;
            for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int r = 2; r >= 0; --r) {
        double s = M[r][3];
        for (int c = r + 1; c < 3; ++c) s -= M[r][c] * x[c];
        if (std::abs(M[r][r]) < 1e-14) return false;
        x[r] = s / M[r][r];
    }
    return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

void refine_track_point_lm(Track3D& track,
                           const std::vector<Extrinsics>& cams,
                           const std::vector<IntrinsicsMatrix>& Ks,
                           const std::vector<ImageFeatures>& features,
                           const std::vector<bool>& registered,
                           int max_iters = 6) {
    if (!track.valid || track.obs.size() < 2) return;

    double max_dim = 1280.0;
    for (const auto& [pi, _kpi] : track.obs) {
        const std::size_t p = static_cast<std::size_t>(pi);
        if (registered[p]) {
            max_dim = std::max(max_dim, std::max(Ks[p].cx * 2.0, Ks[p].cy * 2.0));
        }
    }
    const double kHuberDelta = std::max(2.0, 2.0 * (max_dim / 1280.0));
    auto eval_cost = [&](const glm::dvec3& X) -> double {
        double cost = 0.0;
        for (const auto& [pi, kpi] : track.obs) {
            const std::size_t p = static_cast<std::size_t>(pi);
            if (!registered[p]) continue;
            const glm::dvec3 Xc = cams[p].world_to_cam(X);
            if (Xc.z >= -1e-5) return 1e18;
            const glm::dvec2 r = Ks[p].project_cam(Xc) - features[p].keypoints[kpi].px;
            const double e = glm::length(r);
            cost += (e <= kHuberDelta) ? (0.5 * e * e) : (kHuberDelta * (e - 0.5 * kHuberDelta));
        }
        return cost;
    };

    double cur_cost = eval_cost(track.xyz);
    if (!std::isfinite(cur_cost) || cur_cost >= 1e17) return;
    double lambda = 1e-3;

    for (int it = 0; it < max_iters; ++it) {
        double H[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        double g[3] = {0, 0, 0};

        for (const auto& [pi, kpi] : track.obs) {
            const std::size_t p = static_cast<std::size_t>(pi);
            if (!registered[p]) continue;
            const Extrinsics& cam = cams[p];
            const IntrinsicsMatrix& K = Ks[p];
            const glm::dvec3 Xc = cam.world_to_cam(track.xyz);
            if (Xc.z >= -1e-5) continue;

            const glm::dvec2 pred = K.project_cam(Xc);
            const glm::dvec2 obs = features[p].keypoints[kpi].px;
            const double ru = pred.x - obs.x;
            const double rv = pred.y - obs.y;
            const double e = std::sqrt(ru * ru + rv * rv);
            const double w = (e > kHuberDelta && e > 1e-9) ? (kHuberDelta / e) : 1.0;

            double Jp[2][3];
            K.project_jacobian_cam(Xc, Jp);

            double Ju[3], Jv[3];
            for (int c = 0; c < 3; ++c) {
                Ju[c] = Jp[0][0] * cam.R[c][0] + Jp[0][1] * cam.R[c][1] + Jp[0][2] * cam.R[c][2];
                Jv[c] = Jp[1][0] * cam.R[c][0] + Jp[1][1] * cam.R[c][1] + Jp[1][2] * cam.R[c][2];
            }

            for (int a = 0; a < 3; ++a) {
                g[a] += w * (Ju[a] * ru + Jv[a] * rv);
                for (int b = 0; b < 3; ++b) {
                    H[a][b] += w * (Ju[a] * Ju[b] + Jv[a] * Jv[b]);
                }
            }
        }

        double Hd[3][3];
        double rhs[3];
        for (int a = 0; a < 3; ++a) {
            rhs[a] = -g[a];
            for (int b = 0; b < 3; ++b) Hd[a][b] = H[a][b];
            Hd[a][a] += lambda * std::max(1.0, H[a][a]) + 1e-6;
        }

        double dx[3] = {0, 0, 0};
        if (!solve_3x3(Hd, rhs, dx)) {
            lambda *= 10.0;
            continue;
        }

        const glm::dvec3 cand = track.xyz + glm::dvec3(dx[0], dx[1], dx[2]);
        if (!is_finite_vec3(cand)) {
            lambda *= 10.0;
            continue;
        }
        const double cand_cost = eval_cost(cand);
        if (cand_cost < cur_cost) {
            const double improv = cur_cost - cand_cost;
            track.xyz = cand;
            cur_cost = cand_cost;
            lambda = std::max(1e-6, lambda * 0.35);
            if (improv < 1e-6) break;
        } else {
            lambda = std::min(1e6, lambda * 5.0);
        }
    }
}

double track_max_parallax_deg(const Track3D& track,
                              const std::vector<Extrinsics>& cams,
                              const std::vector<bool>& registered) {
    double max_ang = 0.0;
    const std::size_t n = track.obs.size();
    for (std::size_t a = 0; a < n; ++a) {
        const std::size_t pa = static_cast<std::size_t>(track.obs[a].first);
        if (!registered[pa]) continue;
        const glm::dvec3 ca = cams[pa].camera_center();
        for (std::size_t b = a + 1; b < n; ++b) {
            const std::size_t pb = static_cast<std::size_t>(track.obs[b].first);
            if (!registered[pb]) continue;
            const double ang = triangulation_angle_deg(ca, cams[pb].camera_center(), track.xyz);
            if (ang > max_ang) max_ang = ang;
        }
    }
    return max_ang;
}

void prune_outliers(std::vector<Track3D>& tracks,
                    std::vector<std::vector<int>>& kp_to_track,
                    const std::vector<Extrinsics>& cams,
                    const std::vector<IntrinsicsMatrix>& Ks,
                    const std::vector<ImageFeatures>& features,
                    const std::vector<bool>& registered,
                    double max_reproj_px,
                    double min_angle_deg) {
    for (std::size_t tid = 0; tid < tracks.size(); ++tid) {
        Track3D& tr = tracks[tid];
        if (!tr.valid) continue;

        if (!is_finite_vec3(tr.xyz)) {
            for (const auto& [pi, kpi] : tr.obs) kp_to_track[static_cast<std::size_t>(pi)][kpi] = -1;
            tr.obs.clear();
            tr.valid = false;
            continue;
        }

        std::vector<std::pair<int, std::uint32_t>> kept;
        kept.reserve(tr.obs.size());
        for (const auto& [pi, kpi] : tr.obs) {
            const std::size_t p = static_cast<std::size_t>(pi);
            if (!registered[p]) {
                kept.emplace_back(pi, kpi);
                continue;
            }
            const double err = reprojection_error_px(cams[p], Ks[p], tr.xyz, features[p].keypoints[kpi].px);
            if (err <= max_reproj_px) {
                kept.emplace_back(pi, kpi);
            } else {
                kp_to_track[p][kpi] = -1;
            }
        }
        tr.obs = std::move(kept);

        int reg_obs = 0;
        for (const auto& [pi, _] : tr.obs) {
            if (registered[static_cast<std::size_t>(pi)]) ++reg_obs;
        }
        if (reg_obs < 2 || track_max_parallax_deg(tr, cams, registered) < min_angle_deg) {
            for (const auto& [pi, kpi] : tr.obs) kp_to_track[static_cast<std::size_t>(pi)][kpi] = -1;
            tr.obs.clear();
            tr.valid = false;
        }
    }
}

// Analytical 3x3 symmetric positive-definite inverse (returns false if near-singular)
bool invert_sym_3x3(const double A[3][3], double inv[3][3]) noexcept {
    const double c00 = A[1][1] * A[2][2] - A[1][2] * A[2][1];
    const double c01 = -(A[1][0] * A[2][2] - A[1][2] * A[2][0]);
    const double c02 = A[1][0] * A[2][1] - A[1][1] * A[2][0];
    const double det = A[0][0] * c00 + A[0][1] * c01 + A[0][2] * c02;
    if (!std::isfinite(det) || det <= 1e-18) return false;
    const double id = 1.0 / det;
    inv[0][0] = c00 * id;
    inv[0][1] = c01 * id;
    inv[0][2] = c02 * id;
    inv[1][0] = c01 * id;
    inv[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) * id;
    inv[1][2] = -(A[0][0] * A[2][1] - A[0][1] * A[2][0]) * id;
    inv[2][0] = c02 * id;
    inv[2][1] = inv[1][2];
    inv[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) * id;
    return true;
}

// 6x6 Cholesky factorization L*L^T = A (stored row-major lower triangular) for Block-Jacobi PCG preconditioner
bool cholesky_6x6(const double A[36], double L[36]) noexcept {
    std::fill(L, L + 36, 0.0);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * 6 + j];
            for (int k = 0; k < j; ++k) sum -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) {
                if (!std::isfinite(sum) || sum <= 1e-12) return false;
                L[i * 6 + j] = std::sqrt(sum);
            } else {
                L[i * 6 + j] = sum / L[j * 6 + j];
            }
        }
    }
    return true;
}

void solve_cholesky_6x6(const double L[36], const double b[6], double x[6]) noexcept {
    double y[6];
    for (int i = 0; i < 6; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[i * 6 + k] * y[k];
        y[i] = sum / L[i * 6 + i];
    }
    for (int i = 5; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < 6; ++k) sum -= L[k * 6 + i] * x[k];
        x[i] = sum / L[i * 6 + i];
    }
}

// Matrix-Free Implicit Schur-Complement PCG Joint Bundle Adjustment (Agarwal et al., Ceres/COLMAP formulation).
// Moves ALL free cameras and ALL 3D points simultaneously per LM step, eliminating sequential drift in long
// video sequences (150-600 frames) in <1s without ever allocating a dense O(N^2) camera Hessian!
void run_joint_schur_pcg_ba(std::vector<Extrinsics>& cams,
                            const std::vector<IntrinsicsMatrix>& Ks,
                            std::vector<Track3D>& tracks,
                            const std::vector<ImageFeatures>& features,
                            const std::vector<bool>& registered,
                            const std::vector<bool>& locked_cams,
                            int gauge_cam,
                            double reproj_thresh_px,
                            int lm_steps,
                            int max_threads,
                            const std::atomic<bool>* cancel_flag) {
    (void)max_threads;
    const std::size_t N = cams.size();
    std::vector<int> cam_to_free(N, -1);
    std::vector<std::size_t> free_to_cam;
    free_to_cam.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        if (registered[i] && static_cast<int>(i) != gauge_cam && !locked_cams[i]) {
            cam_to_free[i] = static_cast<int>(free_to_cam.size());
            free_to_cam.push_back(i);
        }
    }
    const std::size_t M = free_to_cam.size();
    if (M < 2) return;

    const double huber_delta = std::max(2.0, reproj_thresh_px * 0.40);

    // Collect valid track indices with >= 2 registered observations
    std::vector<std::size_t> active_tids;
    active_tids.reserve(tracks.size());
    for (std::size_t tid = 0; tid < tracks.size(); ++tid) {
        if (!tracks[tid].valid || tracks[tid].obs.size() < 2) continue;
        int cnt = 0;
        for (const auto& [pi, _kpi] : tracks[tid].obs) {
            if (registered[static_cast<std::size_t>(pi)]) ++cnt;
        }
        if (cnt >= 2) active_tids.push_back(tid);
    }
    const std::size_t P = active_tids.size();
    if (P < 8) return;

    auto eval_total_huber = [&](const std::vector<Extrinsics>& ec,
                                const std::vector<Track3D>& et) -> double {
        double total = 0.0;
        for (std::size_t tid : active_tids) {
            const glm::dvec3& Xw = et[tid].xyz;
            for (const auto& [pi, kpi] : et[tid].obs) {
                const std::size_t ci = static_cast<std::size_t>(pi);
                if (!registered[ci]) continue;
                const glm::dvec3 Xc = ec[ci].world_to_cam(Xw);
                if (Xc.z >= -1e-4) {
                    total += 1e4;
                    continue;
                }
                const glm::dvec2 r = Ks[ci].project_cam(Xc) - features[ci].keypoints[kpi].px;
                const double e = glm::length(r);
                total += (e <= huber_delta) ? (0.5 * e * e) : (huber_delta * (e - 0.5 * huber_delta));
            }
        }
        return total;
    };

    struct TrackBlock {
        std::size_t tid = 0;
        bool ok = false;
        double V_inv[3][3]{};
        double g_p[3]{};
        std::size_t w_begin = 0;
        std::size_t w_end = 0;
    };
    struct CamPtBlock {
        int free_cam = -1;
        double W[18]{}; // 6x3 row-major: W[a*3 + b]
    };

    double cur_cost = eval_total_huber(cams, tracks);
    if (!std::isfinite(cur_cost)) return;
    double lambda = 1e-2;

    std::vector<std::array<double, 36>> U_d(M);
    std::vector<std::array<double, 36>> S_diag(M);
    std::vector<std::array<double, 36>> precond_L(M);
    std::vector<bool> precond_ok(M, false);
    std::vector<double> g_c(M * 6, 0.0);
    std::vector<double> b_schur(M * 6, 0.0);
    std::vector<TrackBlock> tblocks(P);
    std::vector<CamPtBlock> wblocks;
    wblocks.reserve(P * 5);

    std::vector<double> dx_c(M * 6, 0.0);
    std::vector<double> r_vec(M * 6, 0.0);
    std::vector<double> z_vec(M * 6, 0.0);
    std::vector<double> p_vec(M * 6, 0.0);
    std::vector<double> Ap_vec(M * 6, 0.0);

    for (int step = 0; step < lm_steps; ++step) {
        if (is_cancelled(cancel_flag)) return;

        for (std::size_t i = 0; i < M; ++i) U_d[i].fill(0.0);
        std::fill(g_c.begin(), g_c.end(), 0.0);
        wblocks.clear();

        // 1. Assemble camera blocks U_i, point blocks V_k (damped & inverted), and sparse cross-blocks W_{i,k}
        for (std::size_t tk = 0; tk < P; ++tk) {
            const std::size_t tid = active_tids[tk];
            const Track3D& tr = tracks[tid];
            TrackBlock& tb = tblocks[tk];
            tb.tid = tid;
            tb.ok = false;
            tb.w_begin = wblocks.size();

            double V[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            double gp[3] = {0, 0, 0};
            int valid_obs = 0;

            for (const auto& [pi, kpi] : tr.obs) {
                const std::size_t ci = static_cast<std::size_t>(pi);
                if (!registered[ci]) continue;
                const Extrinsics& cam = cams[ci];
                const IntrinsicsMatrix& K = Ks[ci];
                const glm::dvec3 Xc = cam.world_to_cam(tr.xyz);
                if (Xc.z >= -1e-4) continue;

                const glm::dvec2 r = K.project_cam(Xc) - features[ci].keypoints[kpi].px;
                const double e = glm::length(r);
                const double w = (e > huber_delta && e > 1e-9) ? (huber_delta / e) : 1.0;

                double Jp[2][3];
                K.project_jacobian_cam(Xc, Jp);

                double Jx[2][3];
                for (int c = 0; c < 3; ++c) {
                    Jx[0][c] = Jp[0][0] * cam.R[c][0] + Jp[0][1] * cam.R[c][1] + Jp[0][2] * cam.R[c][2];
                    Jx[1][c] = Jp[1][0] * cam.R[c][0] + Jp[1][1] * cam.R[c][1] + Jp[1][2] * cam.R[c][2];
                }

                for (int a = 0; a < 3; ++a) {
                    gp[a] += w * (Jx[0][a] * r.x + Jx[1][a] * r.y);
                    for (int b = 0; b < 3; ++b) {
                        V[a][b] += w * (Jx[0][a] * Jx[0][b] + Jx[1][a] * Jx[1][b]);
                    }
                }
                ++valid_obs;

                const int fc = cam_to_free[ci];
                if (fc >= 0) {
                    const double skew[3][3] = {
                        {0.0, Xc.z, -Xc.y},
                        {-Xc.z, 0.0, Xc.x},
                        {Xc.y, -Xc.x, 0.0}
                    };
                    double Jc[2][6];
                    for (int row = 0; row < 2; ++row) {
                        for (int col = 0; col < 3; ++col) {
                            Jc[row][col] = Jp[row][0] * skew[0][col] + Jp[row][1] * skew[1][col] + Jp[row][2] * skew[2][col];
                            Jc[row][col + 3] = Jp[row][col];
                        }
                    }

                    auto& Ui = U_d[static_cast<std::size_t>(fc)];
                    const std::size_t goff = static_cast<std::size_t>(fc) * 6u;
                    for (int a = 0; a < 6; ++a) {
                        g_c[goff + static_cast<std::size_t>(a)] += w * (Jc[0][a] * r.x + Jc[1][a] * r.y);
                        for (int b = 0; b < 6; ++b) {
                            Ui[static_cast<std::size_t>(a * 6 + b)] += w * (Jc[0][a] * Jc[0][b] + Jc[1][a] * Jc[1][b]);
                        }
                    }

                    CamPtBlock wb;
                    wb.free_cam = fc;
                    for (int a = 0; a < 6; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            wb.W[a * 3 + b] = w * (Jc[0][a] * Jx[0][b] + Jc[1][a] * Jx[1][b]);
                        }
                    }
                    wblocks.push_back(wb);
                }
            }
            tb.w_end = wblocks.size();
            if (valid_obs < 2) continue;

            for (int a = 0; a < 3; ++a) {
                V[a][a] += lambda * std::max(1.0, V[a][a]) + 1e-6;
                tb.g_p[a] = gp[a];
            }
            if (invert_sym_3x3(V, tb.V_inv)) {
                tb.ok = true;
            }
        }

        // 2. Damp U_d, assemble exact Schur RHS `b_schur` and exact 6x6 diagonal blocks `S_diag` for Block-Jacobi PCG
        for (std::size_t i = 0; i < M; ++i) {
            for (int a = 0; a < 6; ++a) {
                const double d = U_d[i][static_cast<std::size_t>(a * 6 + a)];
                U_d[i][static_cast<std::size_t>(a * 6 + a)] = d + lambda * std::max(1.0, d) + 1e-6;
                b_schur[i * 6u + static_cast<std::size_t>(a)] = -g_c[i * 6u + static_cast<std::size_t>(a)];
            }
            S_diag[i] = U_d[i];
        }

        for (const auto& tb : tblocks) {
            if (!tb.ok) continue;
            double vinv_gp[3] = {
                tb.V_inv[0][0] * tb.g_p[0] + tb.V_inv[0][1] * tb.g_p[1] + tb.V_inv[0][2] * tb.g_p[2],
                tb.V_inv[1][0] * tb.g_p[0] + tb.V_inv[1][1] * tb.g_p[1] + tb.V_inv[1][2] * tb.g_p[2],
                tb.V_inv[2][0] * tb.g_p[0] + tb.V_inv[2][1] * tb.g_p[1] + tb.V_inv[2][2] * tb.g_p[2]
            };
            for (std::size_t wi = tb.w_begin; wi < tb.w_end; ++wi) {
                const auto& wb = wblocks[wi];
                const std::size_t fc = static_cast<std::size_t>(wb.free_cam);
                double WVinv[18]; // 6x3
                for (int a = 0; a < 6; ++a) {
                    const double* wrow = wb.W + a * 3;
                    b_schur[fc * 6u + static_cast<std::size_t>(a)] +=
                        wrow[0] * vinv_gp[0] + wrow[1] * vinv_gp[1] + wrow[2] * vinv_gp[2];
                    for (int b = 0; b < 3; ++b) {
                        WVinv[a * 3 + b] = wrow[0] * tb.V_inv[0][b] + wrow[1] * tb.V_inv[1][b] + wrow[2] * tb.V_inv[2][b];
                    }
                }
                auto& Sd = S_diag[fc];
                for (int a = 0; a < 6; ++a) {
                    for (int b = 0; b < 6; ++b) {
                        Sd[static_cast<std::size_t>(a * 6 + b)] -=
                            WVinv[a * 3 + 0] * wb.W[b * 3 + 0] +
                            WVinv[a * 3 + 1] * wb.W[b * 3 + 1] +
                            WVinv[a * 3 + 2] * wb.W[b * 3 + 2];
                    }
                }
            }
        }

        for (std::size_t i = 0; i < M; ++i) {
            precond_ok[i] = cholesky_6x6(S_diag[i].data(), precond_L[i].data());
            if (!precond_ok[i]) {
                precond_ok[i] = cholesky_6x6(U_d[i].data(), precond_L[i].data());
            }
        }

        // 3. Matrix-free Schur operator y = (U_d - W * V_inv * W^T) * x
        auto apply_S = [&](const std::vector<double>& x, std::vector<double>& y) {
            for (std::size_t i = 0; i < M; ++i) {
                const auto& Ui = U_d[i];
                const double* xi = x.data() + i * 6u;
                double* yi = y.data() + i * 6u;
                for (int a = 0; a < 6; ++a) {
                    const double* urow = Ui.data() + a * 6;
                    yi[a] = urow[0] * xi[0] + urow[1] * xi[1] + urow[2] * xi[2] +
                            urow[3] * xi[3] + urow[4] * xi[4] + urow[5] * xi[5];
                }
            }
            for (const auto& tb : tblocks) {
                if (!tb.ok) continue;
                double tmp[3] = {0.0, 0.0, 0.0};
                for (std::size_t wi = tb.w_begin; wi < tb.w_end; ++wi) {
                    const auto& wb = wblocks[wi];
                    const double* xi = x.data() + static_cast<std::size_t>(wb.free_cam) * 6u;
                    for (int a = 0; a < 6; ++a) {
                        const double xa = xi[a];
                        tmp[0] += wb.W[a * 3 + 0] * xa;
                        tmp[1] += wb.W[a * 3 + 1] * xa;
                        tmp[2] += wb.W[a * 3 + 2] * xa;
                    }
                }
                const double v[3] = {
                    tb.V_inv[0][0] * tmp[0] + tb.V_inv[0][1] * tmp[1] + tb.V_inv[0][2] * tmp[2],
                    tb.V_inv[1][0] * tmp[0] + tb.V_inv[1][1] * tmp[1] + tb.V_inv[1][2] * tmp[2],
                    tb.V_inv[2][0] * tmp[0] + tb.V_inv[2][1] * tmp[1] + tb.V_inv[2][2] * tmp[2]
                };
                for (std::size_t wi = tb.w_begin; wi < tb.w_end; ++wi) {
                    const auto& wb = wblocks[wi];
                    double* yi = y.data() + static_cast<std::size_t>(wb.free_cam) * 6u;
                    for (int a = 0; a < 6; ++a) {
                        yi[a] -= wb.W[a * 3 + 0] * v[0] + wb.W[a * 3 + 1] * v[1] + wb.W[a * 3 + 2] * v[2];
                    }
                }
            }
        };

        auto apply_precond = [&](const std::vector<double>& r, std::vector<double>& z) {
            for (std::size_t i = 0; i < M; ++i) {
                const double* ri = r.data() + i * 6u;
                double* zi = z.data() + i * 6u;
                if (precond_ok[i]) {
                    solve_cholesky_6x6(precond_L[i].data(), ri, zi);
                } else {
                    for (int a = 0; a < 6; ++a) {
                        zi[a] = ri[a] / std::max(1e-6, U_d[i][static_cast<std::size_t>(a * 6 + a)]);
                    }
                }
            }
        };

        // 4. Solve S * dx_c = b_schur via Block-Jacobi PCG (max 64 iters)
        std::fill(dx_c.begin(), dx_c.end(), 0.0);
        r_vec = b_schur;
        double b_norm2 = 0.0;
        for (double v : b_schur) b_norm2 += v * v;
        if (b_norm2 <= 1e-18) break;

        apply_precond(r_vec, z_vec);
        p_vec = z_vec;
        double rz = 0.0;
        for (std::size_t i = 0; i < M * 6u; ++i) rz += r_vec[i] * z_vec[i];
        const double r_tol2 = b_norm2 * 1e-8;
        const int max_pcg = std::clamp(static_cast<int>(M) * 2, 24, 72);

        for (int pcg = 0; pcg < max_pcg; ++pcg) {
            if (rz <= 1e-24 || !std::isfinite(rz)) break;
            apply_S(p_vec, Ap_vec);
            double pAp = 0.0;
            for (std::size_t i = 0; i < M * 6u; ++i) pAp += p_vec[i] * Ap_vec[i];
            if (pAp <= 1e-20 || !std::isfinite(pAp)) break;
            const double alpha = rz / pAp;
            double r_norm2 = 0.0;
            for (std::size_t i = 0; i < M * 6u; ++i) {
                dx_c[i] += alpha * p_vec[i];
                r_vec[i] -= alpha * Ap_vec[i];
                r_norm2 += r_vec[i] * r_vec[i];
            }
            if (r_norm2 <= r_tol2) break;
            apply_precond(r_vec, z_vec);
            double rz_new = 0.0;
            for (std::size_t i = 0; i < M * 6u; ++i) rz_new += r_vec[i] * z_vec[i];
            if (rz_new <= 1e-24 || !std::isfinite(rz_new)) break;
            const double beta = rz_new / rz;
            for (std::size_t i = 0; i < M * 6u; ++i) p_vec[i] = z_vec[i] + beta * p_vec[i];
            rz = rz_new;
        }

        // 5. Build candidate cameras & back-substituted 3D points simultaneously
        std::vector<Extrinsics> cand_cams = cams;
        bool step_finite = true;
        double max_rot_step = 0.0;
        for (std::size_t i = 0; i < M; ++i) {
            const glm::dvec3 dw(dx_c[i * 6u + 0], dx_c[i * 6u + 1], dx_c[i * 6u + 2]);
            const glm::dvec3 dt(dx_c[i * 6u + 3], dx_c[i * 6u + 4], dx_c[i * 6u + 5]);
            if (!is_finite_vec3(dw) || !is_finite_vec3(dt)) {
                step_finite = false;
                break;
            }
            max_rot_step = std::max(max_rot_step, glm::length(dw));
            const std::size_t ci = free_to_cam[i];
            const glm::dmat3 dR = so3_exp(dw);
            glm::dmat3 Rn = dR * cams[ci].R;
            // Re-orthonormalize columns on SO(3) to prevent floating-point drift across LM steps
            const glm::dvec3 c0 = glm::normalize(Rn[0]);
            const glm::dvec3 c1 = glm::normalize(Rn[1] - glm::dot(Rn[1], c0) * c0);
            const glm::dvec3 c2 = glm::cross(c0, c1);
            cand_cams[ci].R = glm::dmat3(c0, c1, c2);
            cand_cams[ci].t = dR * cams[ci].t + dt;
        }
        if (!step_finite || max_rot_step > 0.75) {
            lambda = std::min(1e5, lambda * 5.0);
            continue;
        }

        std::vector<Track3D> cand_tracks = tracks;
        for (const auto& tb : tblocks) {
            if (!tb.ok) continue;
            double rhs_p[3] = {tb.g_p[0], tb.g_p[1], tb.g_p[2]};
            for (std::size_t wi = tb.w_begin; wi < tb.w_end; ++wi) {
                const auto& wb = wblocks[wi];
                const double* xi = dx_c.data() + static_cast<std::size_t>(wb.free_cam) * 6u;
                for (int a = 0; a < 6; ++a) {
                    const double xa = xi[a];
                    rhs_p[0] += wb.W[a * 3 + 0] * xa;
                    rhs_p[1] += wb.W[a * 3 + 1] * xa;
                    rhs_p[2] += wb.W[a * 3 + 2] * xa;
                }
            }
            const glm::dvec3 dx_p(
                -(tb.V_inv[0][0] * rhs_p[0] + tb.V_inv[0][1] * rhs_p[1] + tb.V_inv[0][2] * rhs_p[2]),
                -(tb.V_inv[1][0] * rhs_p[0] + tb.V_inv[1][1] * rhs_p[1] + tb.V_inv[1][2] * rhs_p[2]),
                -(tb.V_inv[2][0] * rhs_p[0] + tb.V_inv[2][1] * rhs_p[1] + tb.V_inv[2][2] * rhs_p[2]));
            if (is_finite_vec3(dx_p)) {
                cand_tracks[tb.tid].xyz += dx_p;
            }
        }

        const double cand_cost = eval_total_huber(cand_cams, cand_tracks);
        if (std::isfinite(cand_cost) && cand_cost < cur_cost) {
            const double rel_drop = (cur_cost - cand_cost) / std::max(1.0, cur_cost);
            cams = std::move(cand_cams);
            tracks = std::move(cand_tracks);
            cur_cost = cand_cost;
            lambda = std::max(1e-5, lambda * 0.35);
            if (rel_drop < 1e-5) break;
        } else {
            lambda = std::min(1e5, lambda * 4.0);
        }
    }
}

void run_bundle_adjustment(std::vector<Extrinsics>& cams,
                           std::vector<IntrinsicsMatrix>& Ks,
                           const std::vector<double>& init_focals,
                           const std::vector<std::string>& calib_groups,
                           std::vector<Track3D>& tracks,
                           std::vector<std::vector<int>>& kp_to_track,
                           const std::vector<ImageFeatures>& features,
                           const std::vector<bool>& registered,
                           const std::vector<bool>& locked_cams,
                           int gauge_cam,
                           bool normalize_scale,
                           bool refine_focal,
                           bool refine_distortion,
                           double reproj_thresh_px,
                           double min_angle_deg,
                           int iterations,
                           int max_threads,
                           const std::atomic<bool>* cancel_flag) {
    const std::size_t N = cams.size();
    std::vector<std::size_t> reg_cam_indices;
    reg_cam_indices.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        if (registered[i]) reg_cam_indices.push_back(i);
    }
    if (reg_cam_indices.size() < 2) return;

    std::map<std::string, std::vector<std::size_t>> focal_buckets;
    if ((refine_focal || refine_distortion) && reg_cam_indices.size() >= 4) {
        for (std::size_t ci : reg_cam_indices) {
            focal_buckets[calib_groups[ci]].push_back(ci);
        }
    }

    for (int iter = 0; iter < iterations; ++iter) {
        if (is_cancelled(cancel_flag)) return;

        std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>> cam_obs(N);
        for (std::size_t tid = 0; tid < tracks.size(); ++tid) {
            if (!tracks[tid].valid) continue;
            for (const auto& [pi, kpi] : tracks[tid].obs) {
                const std::size_t p = static_cast<std::size_t>(pi);
                if (registered[p]) cam_obs[p].emplace_back(tid, kpi);
            }
        }

        parallel_for_index(reg_cam_indices.size(), max_threads, cancel_flag, [&](std::size_t idx) {
            const std::size_t ci = reg_cam_indices[idx];
            if (static_cast<int>(ci) == gauge_cam || locked_cams[ci]) return;
            const auto& obs_list = cam_obs[ci];
            if (obs_list.size() < 4) return;

            std::vector<glm::dvec3> pts;
            std::vector<glm::dvec2> pxs;
            std::vector<double> wts;
            pts.reserve(obs_list.size());
            pxs.reserve(obs_list.size());
            wts.reserve(obs_list.size());
            for (const auto& [tid, kpi] : obs_list) {
                pts.push_back(tracks[tid].xyz);
                pxs.push_back(features[ci].keypoints[kpi].px);
                wts.push_back(1.0);
            }
            (void)refine_pose_lm(cams[ci], Ks[ci], pts, pxs, wts, PosePriorTerm{}, 5);
        });

        parallel_for_index(tracks.size(), max_threads, cancel_flag, [&](std::size_t tid) {
            if (tracks[tid].valid) {
                refine_track_point_lm(tracks[tid], cams, Ks, features, registered, 5);
            }
        });

        if (normalize_scale && gauge_cam >= 0 && static_cast<std::size_t>(gauge_cam) < N &&
            registered[static_cast<std::size_t>(gauge_cam)]) {
            const glm::dvec3 c0 = cams[static_cast<std::size_t>(gauge_cam)].camera_center();
            std::vector<double> dists;
            dists.reserve(reg_cam_indices.size());
            for (std::size_t ci : reg_cam_indices) {
                if (static_cast<int>(ci) == gauge_cam) continue;
                const double d = glm::length(cams[ci].camera_center() - c0);
                if (std::isfinite(d) && d > 1e-6) dists.push_back(d);
            }
            if (!dists.empty()) {
                std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
                const double med_d = dists[dists.size() / 2];
                if (med_d > 1e-5 && (med_d < 0.7 || med_d > 1.4)) {
                    const double s = 1.0 / med_d;
                    for (std::size_t ci : reg_cam_indices) {
                        const glm::dvec3 c_new = c0 + (cams[ci].camera_center() - c0) * s;
                        cams[ci].t = -(cams[ci].R * c_new);
                    }
                    for (auto& tr : tracks) {
                        if (tr.valid) tr.xyz = c0 + (tr.xyz - c0) * s;
                    }
                }
            }
        }

        if ((refine_focal || refine_distortion) && iter >= 2 && reg_cam_indices.size() >= 4) {
            const double kHuberDelta = std::max(2.0, reproj_thresh_px * 0.40);
            const bool do_dist = refine_distortion && (iter >= 3);

            // Fast joint 3x3 (df_rel, dk1, dk2) Gauss-Newton polish per shared camera bucket
            auto solve_bucket_intrinsics_step = [&](const std::vector<std::size_t>& cam_list,
                                                    std::vector<Extrinsics>& w_cams,
                                                    std::vector<IntrinsicsMatrix>& w_Ks,
                                                    const std::vector<Track3D>& w_tracks,
                                                    bool allow_f,
                                                    bool allow_k) {
                const double f0_init = std::max(1.0, init_focals[cam_list[0]]);
                const double f_cur = w_Ks[cam_list[0]].fx;
                const double k1_cur = w_Ks[cam_list[0]].k1;
                const double k2_cur = w_Ks[cam_list[0]].k2;

                auto bucket_cost = [&](double scale_mul, double k1_cand, double k2_cand) -> double {
                    double cost = 0.0;
                    for (std::size_t ci : cam_list) {
                        IntrinsicsMatrix Kt = w_Ks[ci];
                        Kt.fx *= scale_mul;
                        Kt.fy *= scale_mul;
                        Kt.k1 = k1_cand;
                        Kt.k2 = k2_cand;
                        for (const auto& [tid, kpi] : cam_obs[ci]) {
                            const glm::dvec3 Xc = w_cams[ci].world_to_cam(w_tracks[tid].xyz);
                            if (Xc.z >= -1e-5) {
                                cost += 1e4;
                                continue;
                            }
                            const glm::dvec2 r = Kt.project_cam(Xc) - features[ci].keypoints[kpi].px;
                            const double e = glm::length(r);
                            cost += (e <= kHuberDelta) ? (0.5 * e * e) : (kHuberDelta * (e - 0.5 * kHuberDelta));
                        }
                    }
                    const double ratio = (f_cur * scale_mul) / f0_init;
                    cost += 0.5 * (ratio - 1.0) * (ratio - 1.0);
                    cost += 0.5 * k1_cand * k1_cand + 6.0 * k2_cand * k2_cand;
                    return cost;
                };

                double H[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                double g[3] = {0, 0, 0};
                std::size_t obs_used = 0;

                const bool do_k2 = allow_k && (cam_list.size() >= 15);
                for (std::size_t ci : cam_list) {
                    const IntrinsicsMatrix& K = w_Ks[ci];
                    for (const auto& [tid, kpi] : cam_obs[ci]) {
                        const glm::dvec3 Xc = w_cams[ci].world_to_cam(w_tracks[tid].xyz);
                        if (Xc.z >= -1e-5) continue;
                        const double inv_d = 1.0 / (-Xc.z);
                        const double xn = Xc.x * inv_d;
                        const double yn = Xc.y * inv_d;
                        const double r2 = std::min(xn * xn + yn * yn, 4.0);
                        const double r4 = r2 * r2;
                        const double rad = 1.0 + K.k1 * r2 + K.k2 * r4;

                        const glm::dvec2 pred = K.project_cam(Xc);
                        const glm::dvec2 obs = features[ci].keypoints[kpi].px;
                        const double ru = pred.x - obs.x;
                        const double rv = pred.y - obs.y;
                        const double e = std::sqrt(ru * ru + rv * rv);
                        const double w = (e > kHuberDelta && e > 1e-9) ? (kHuberDelta / e) : 1.0;

                        const double ju[3] = {
                            allow_f ? (K.fx * xn * rad) : 0.0,
                            allow_k ? (K.fx * xn * r2) : 0.0,
                            do_k2 ? (K.fx * xn * r4) : 0.0
                        };
                        const double jv[3] = {
                            allow_f ? (-K.fy * yn * rad) : 0.0,
                            allow_k ? (-K.fy * yn * r2) : 0.0,
                            do_k2 ? (-K.fy * yn * r4) : 0.0
                        };

                        for (int a = 0; a < 3; ++a) {
                            g[a] += w * (ju[a] * ru + jv[a] * rv);
                            for (int b = 0; b < 3; ++b) {
                                H[a][b] += w * (ju[a] * ju[b] + jv[a] * jv[b]);
                            }
                        }
                        ++obs_used;
                    }
                }
                if (obs_used < 24) return;

                const double ratio0 = f_cur / f0_init;
                H[0][0] += 1.0 * ratio0 * ratio0 + (allow_f ? 10.0 : 1e9);
                g[0] += 1.0 * (ratio0 - 1.0) * ratio0;
                H[1][1] += 1.0 + (allow_k ? 3.0 : 1e9);
                g[1] += 1.0 * k1_cur;
                H[2][2] += 12.0 + (do_k2 ? 60.0 : 1e9);
                g[2] += 12.0 * k2_cur;

                double rhs[3] = {-g[0], -g[1], -g[2]};
                double dx[3] = {0.0, 0.0, 0.0};
                if (solve_3x3(H, rhs, dx)) {
                    const double df_step = allow_f ? std::clamp(dx[0], -0.10, 0.10) : 0.0;
                    const double dk1_step = allow_k ? std::clamp(dx[1], -0.12, 0.12) : 0.0;
                    const double dk2_step = do_k2 ? std::clamp(dx[2], -0.06, 0.06) : 0.0;

                    const double base_cost = bucket_cost(1.0, k1_cur, k2_cur);
                    for (double alpha : {1.0, 0.5, 0.25}) {
                        const double cand_mul = 1.0 + alpha * df_step;
                        const double new_ratio = ratio0 * cand_mul;
                        const double new_k1 = std::clamp(k1_cur + alpha * dk1_step, -0.45, 0.45);
                        const double new_k2 = std::clamp(k2_cur + alpha * dk2_step, -0.35, 0.35);
                        if (new_ratio < 0.45 || new_ratio > 2.20) continue;
                        if (bucket_cost(cand_mul, new_k1, new_k2) < base_cost) {
                            for (std::size_t ci : cam_list) {
                                w_Ks[ci].fx *= cand_mul;
                                w_Ks[ci].fy *= cand_mul;
                                w_Ks[ci].k1 = new_k1;
                                w_Ks[ci].k2 = new_k2;
                            }
                            break;
                        }
                    }
                }
            };

            for (const auto& [bucket_key, cam_list] : focal_buckets) {
                (void)bucket_key;
                if (cam_list.size() < 3) continue;
                solve_bucket_intrinsics_step(cam_list, cams, Ks, tracks, refine_focal, do_dist);
            }

            // Dolly-Zoom Variable Projection: breaks focal <-> camera-depth coupling valley during Global BA!
            const bool do_dolly_vp = refine_focal && iterations >= 12 &&
                                     (iter == 4 || iter == 9 || iter == 15) &&
                                     !focal_buckets.empty();
            if (do_dolly_vp) {
                // Compute scene centroid for depth-preserving Dolly-Zoom camera pullback
                glm::dvec3 scene_c(0.0);
                std::size_t valid_t = 0;
                for (const auto& tr : tracks) {
                    if (tr.valid && is_finite_vec3(tr.xyz)) {
                        scene_c += tr.xyz;
                        ++valid_t;
                    }
                }
                if (valid_t >= 20) {
                    scene_c /= static_cast<double>(valid_t);

                    auto eval_total_huber = [&](const std::vector<Extrinsics>& ec,
                                                const std::vector<IntrinsicsMatrix>& ek,
                                                const std::vector<Track3D>& et,
                                                const std::vector<std::size_t>& pri_cams,
                                                double pri_f0) -> double {
                        double total = 0.0;
                        for (std::size_t ci : reg_cam_indices) {
                            for (const auto& [tid, kpi] : cam_obs[ci]) {
                                const glm::dvec3 Xc = ec[ci].world_to_cam(et[tid].xyz);
                                if (Xc.z >= -1e-5) {
                                    total += 1e4;
                                    continue;
                                }
                                const double e = glm::length(ek[ci].project_cam(Xc) - features[ci].keypoints[kpi].px);
                                total += (e <= kHuberDelta) ? (0.5 * e * e) : (kHuberDelta * (e - 0.5 * kHuberDelta));
                            }
                        }
                        if (!pri_cams.empty()) {
                            const double ratio = ek[pri_cams[0]].fx / std::max(1.0, pri_f0);
                            const double k1v = ek[pri_cams[0]].k1;
                            const double k2v = ek[pri_cams[0]].k2;
                            total += 0.5 * (ratio - 1.0) * (ratio - 1.0) + 0.5 * k1v * k1v + 6.0 * k2v * k2v;
                        }
                        return total;
                    };

                    const std::vector<double> f_probes = (iter <= 5)
                        ? std::vector<double>{0.88, 0.94, 1.08, 1.18}
                        : ((iter <= 10) ? std::vector<double>{0.93, 0.965, 1.04, 1.09}
                                        : std::vector<double>{0.97, 1.03});
                    const std::vector<double> k1_probes = (iter <= 5)
                        ? std::vector<double>{-0.14, -0.07, 0.07, 0.14}
                        : ((iter <= 10) ? std::vector<double>{-0.08, -0.04, 0.04, 0.08}
                                        : std::vector<double>{-0.03, 0.03});

                    for (const auto& [bucket_key, cam_list] : focal_buckets) {
                        (void)bucket_key;
                        if (cam_list.size() < 4) continue;
                        const double f0_init = std::max(1.0, init_focals[cam_list[0]]);

                        auto run_vp_probe_batch = [&](const std::vector<std::pair<double, double>>& mul_dk1_list,
                                                      bool hold_k_relax_f) {
                            const double cur_ratio = Ks[cam_list[0]].fx / f0_init;
                            const double cur_k1 = Ks[cam_list[0]].k1;

                            // Always include the unperturbed (1.0, 0.0) candidate FIRST with identical relaxation sweeps
                            // so perturbed probes never win unfairly merely by getting 4 extra BA iterations!
                            std::vector<std::pair<double, double>> all_probes;
                            all_probes.reserve(mul_dk1_list.size() + 1);
                            all_probes.emplace_back(1.0, 0.0);
                            all_probes.insert(all_probes.end(), mul_dk1_list.begin(), mul_dk1_list.end());

                            double best_cost = std::numeric_limits<double>::max();
                            std::vector<Extrinsics> best_cams;
                            std::vector<IntrinsicsMatrix> best_Ks;
                            std::vector<Track3D> best_tracks;
                            bool improved = false;

                            for (std::size_t pidx = 0; pidx < all_probes.size(); ++pidx) {
                                const auto [mul, dk1] = all_probes[pidx];
                                if (is_cancelled(cancel_flag)) break;
                                const double new_k1 = std::clamp(cur_k1 + dk1, -0.45, 0.45);
                                if (cur_ratio * mul < 0.48 || cur_ratio * mul > 2.15) continue;
                                if (pidx > 0 && std::abs(mul - 1.0) < 1e-6 && std::abs(new_k1 - cur_k1) < 1e-6) continue;

                                auto c_cams = cams;
                                auto c_Ks = Ks;
                                auto c_tracks = tracks;

                                // Apply (f_mul, k1) + Dolly-Zoom pullback; preserve lens curve invariance (k1' = k1*mul^2, k2' = k2*mul^4)!
                                const double cur_k2 = Ks[cam_list[0]].k2;
                                const double scaled_k1 = (std::abs(dk1) < 1e-6)
                                    ? std::clamp(cur_k1 * mul * mul, -0.45, 0.45)
                                    : new_k1;
                                const double scaled_k2 = (std::abs(dk1) < 1e-6)
                                    ? std::clamp(cur_k2 * mul * mul * mul * mul, -0.35, 0.35)
                                    : cur_k2;
                                for (std::size_t ci : cam_list) {
                                    c_Ks[ci].fx *= mul;
                                    c_Ks[ci].fy *= mul;
                                    c_Ks[ci].k1 = scaled_k1;
                                    c_Ks[ci].k2 = scaled_k2;
                                    if (!locked_cams[ci] && std::abs(mul - 1.0) > 1e-5) {
                                        const glm::dvec3 C_old = c_cams[ci].camera_center();
                                        const glm::dvec3 C_new = scene_c + (C_old - scene_c) * mul;
                                        c_cams[ci].t = -(c_cams[ci].R * C_new);
                                    }
                                }

                                // Instant linear re-triangulation snaps 3D tracks onto the new undistorted rays before LM!
                                parallel_for_index(c_tracks.size(), max_threads, cancel_flag, [&](std::size_t tid) {
                                    auto& tr = c_tracks[tid];
                                    if (!tr.valid || tr.obs.size() < 2) return;
                                    std::vector<Extrinsics> oc;
                                    std::vector<glm::dvec2> on;
                                    oc.reserve(tr.obs.size());
                                    on.reserve(tr.obs.size());
                                    for (const auto& [pi, kpi] : tr.obs) {
                                        const std::size_t p = static_cast<std::size_t>(pi);
                                        if (!registered[p]) continue;
                                        oc.push_back(c_cams[p]);
                                        on.push_back(c_Ks[p].pixel_to_norm(features[p].keypoints[kpi].px));
                                    }
                                    if (oc.size() >= 2) {
                                        glm::dvec3 xnew{0.0};
                                        if (triangulate_point_multi_view(oc, on, xnew) && is_finite_vec3(xnew)) {
                                            bool front = true;
                                            for (const auto& cc : oc) {
                                                if (cc.world_to_cam(xnew).z >= -1e-4) { front = false; break; }
                                            }
                                            if (front) tr.xyz = xnew;
                                        }
                                    }
                                });

                                // Fast parallel pose+point+intrinsic relaxation sweeps so bowl deformation fully un-bends!
                                const int vp_sweeps = (reg_cam_indices.size() <= 24) ? 8 : 5;
                                for (int rel = 0; rel < vp_sweeps; ++rel) {
                                    parallel_for_index(reg_cam_indices.size(), max_threads, cancel_flag, [&](std::size_t idx) {
                                        const std::size_t ci = reg_cam_indices[idx];
                                        if (static_cast<int>(ci) == gauge_cam || locked_cams[ci]) return;
                                        const auto& obs_list = cam_obs[ci];
                                        if (obs_list.size() < 4) return;
                                        std::vector<glm::dvec3> pts;
                                        std::vector<glm::dvec2> pxs;
                                        std::vector<double> wts;
                                        pts.reserve(obs_list.size());
                                        pxs.reserve(obs_list.size());
                                        wts.reserve(obs_list.size());
                                        for (const auto& [tid, kpi] : obs_list) {
                                            pts.push_back(c_tracks[tid].xyz);
                                            pxs.push_back(features[ci].keypoints[kpi].px);
                                            wts.push_back(1.0);
                                        }
                                        (void)refine_pose_lm(c_cams[ci], c_Ks[ci], pts, pxs, wts, PosePriorTerm{}, 4);
                                    });
                                    parallel_for_index(c_tracks.size(), max_threads, cancel_flag, [&](std::size_t tid) {
                                        if (c_tracks[tid].valid) {
                                            refine_track_point_lm(c_tracks[tid], c_cams, c_Ks, features, registered, 4);
                                        }
                                    });
                                    if (hold_k_relax_f) {
                                        if (refine_focal) {
                                            solve_bucket_intrinsics_step(cam_list, c_cams, c_Ks, c_tracks, true, false);
                                        }
                                    } else if (refine_distortion) {
                                        solve_bucket_intrinsics_step(cam_list, c_cams, c_Ks, c_tracks, false, true);
                                    }
                                }

                                const double cand_cost = eval_total_huber(c_cams, c_Ks, c_tracks, cam_list, f0_init);
                                if (cand_cost + 1e-3 < best_cost) {
                                    best_cost = cand_cost;
                                    best_cams = std::move(c_cams);
                                    best_Ks = std::move(c_Ks);
                                    best_tracks = std::move(c_tracks);
                                    improved = true;
                                }
                            }

                            if (improved) {
                                cams = std::move(best_cams);
                                Ks = std::move(best_Ks);
                                tracks = std::move(best_tracks);
                            }
                        };

                        // Phase A: Dolly-Zoom focal length variable-projection probe (with lens-curve invariance)
                        {
                            std::vector<std::pair<double, double>> f_batch;
                            for (double mul : f_probes) {
                                f_batch.emplace_back(mul, 0.0);
                            }
                            run_vp_probe_batch(f_batch, false);
                        }
                        // Phase B: Scale-compensated radial k1 variable-projection probe (holds k1, relaxes f + poses + points!)
                        if (refine_distortion) {
                            std::vector<std::pair<double, double>> k_batch;
                            for (double dk1 : k1_probes) {
                                k_batch.emplace_back(std::clamp(1.0 - 0.30 * dk1, 0.85, 1.15), dk1);
                            }
                            run_vp_probe_batch(k_batch, true);
                        }
                    }
                }
            }
        }

        if (iter == iterations / 2 || iter == iterations - 1) {
            prune_outliers(tracks, kp_to_track, cams, Ks, features, registered,
                           reproj_thresh_px * 1.25, min_angle_deg * 0.75);
        }
    }

    // Joint Schur-Complement PCG Bundle Adjustment pass: simultaneously moves ALL cameras & 3D points
    // to eliminate long-chain sequential drift on video & wide multi-view datasets!
    if (!is_cancelled(cancel_flag) && reg_cam_indices.size() >= 4 && iterations >= 5) {
        const int joint_steps = (iterations >= 12) ? 14 : (iterations >= 8 ? 10 : 5);
        run_joint_schur_pcg_ba(cams, Ks, tracks, features, registered, locked_cams,
                               gauge_cam, reproj_thresh_px, joint_steps, max_threads, cancel_flag);
        if (iterations >= 12 && !is_cancelled(cancel_flag)) {
            prune_outliers(tracks, kp_to_track, cams, Ks, features, registered,
                           reproj_thresh_px * 1.15, min_angle_deg * 0.75);
            run_joint_schur_pcg_ba(cams, Ks, tracks, features, registered, locked_cams,
                                   gauge_cam, reproj_thresh_px, 6, max_threads, cancel_flag);
        }
    }
}

void apply_sim3_to_reconstruction(std::vector<Extrinsics>& cams,
                                  std::vector<Track3D>& tracks,
                                  const std::vector<bool>& registered,
                                  double scale,
                                  const glm::dmat3& R_sim,
                                  const glm::dvec3& t_sim) {
    const glm::dmat3 R_sim_T = glm::transpose(R_sim);
    for (std::size_t i = 0; i < cams.size(); ++i) {
        if (!registered[i]) continue;
        const glm::dvec3 C_old = cams[i].camera_center();
        const glm::dvec3 C_new = scale * (R_sim * C_old) + t_sim;
        const glm::dmat3 R_new = cams[i].R * R_sim_T;
        cams[i].R = R_new;
        cams[i].t = -(R_new * C_new);
    }
    for (auto& tr : tracks) {
        if (!tr.valid) continue;
        tr.xyz = scale * (R_sim * tr.xyz) + t_sim;
    }
}

glm::dmat3 rotation_align_up_to_y(const glm::dvec3& from_up) {
    const double len = glm::length(from_up);
    if (len < 1e-8) return glm::dmat3(1.0);
    const glm::dvec3 u = from_up / len;
    const glm::dvec3 target(0.0, 1.0, 0.0);
    const double c = std::clamp(glm::dot(u, target), -1.0, 1.0);
    if (c > 0.999999) return glm::dmat3(1.0);
    if (c < -0.999999) {
        return glm::dmat3(glm::dvec3(1, 0, 0), glm::dvec3(0, -1, 0), glm::dvec3(0, 0, -1));
    }
    const glm::dvec3 axis = glm::normalize(glm::cross(u, target));
    const double angle = std::acos(c);
    return so3_exp(axis * angle);
}

// Top-response 256-bit SimHash signatures for high-recall cross-pass loop closure!
// Selecting the highest-contrast corners deterministically guarantees overlapping views sample the SAME salient features.
std::vector<std::vector<std::array<std::uint64_t, 4>>> build_coarse_signatures(
    const std::vector<ImageFeatures>& features,
    std::size_t max_desc = 384) {
    std::vector<std::vector<std::array<std::uint64_t, 4>>> sigs(features.size());
    for (std::size_t i = 0; i < features.size(); ++i) {
        const auto& kps = features[i].keypoints;
        if (kps.empty()) continue;
        const std::size_t take = std::min(max_desc, kps.size());
        std::vector<std::size_t> order(kps.size());
        std::iota(order.begin(), order.end(), 0);
        if (order.size() > take) {
            std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(take), order.end(),
                             [&](std::size_t a, std::size_t b) { return kps[a].response > kps[b].response; });
            order.resize(take);
        }
        sigs[i].reserve(take);
        for (std::size_t idx : order) {
            sigs[i].push_back(kps[idx].binary_sig);
        }
    }
    return sigs;
}

int coarse_visual_overlap_score(const std::vector<std::array<std::uint64_t, 4>>& a,
                                const std::vector<std::array<std::uint64_t, 4>>& b,
                                int max_hamming = 68) noexcept {
    int hits = 0;
    for (const auto& da : a) {
        int d1 = 257, d2 = 257;
        for (const auto& db : b) {
            const int d = hamming_distance_256(da, db);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
        if (d1 <= max_hamming && d1 * 100 <= d2 * 88) {
            ++hits;
        }
    }
    return hits;
}

// Planar-immune 1-Point Scale RANSAC + 6-DOF LM registration using an already-verified relative pose edge (r -> u).
RansacPnpResult estimate_pose_from_relative_edge(const Extrinsics& cam_r,
                                                 const Extrinsics& rel_r_to_u,
                                                 const std::vector<glm::dvec3>& world_pts,
                                                 const std::vector<glm::dvec2>& obs_px,
                                                 const std::vector<double>& obs_w,
                                                 const IntrinsicsMatrix& K_u,
                                                 double inlier_thresh_px) {
    RansacPnpResult res;
    const std::size_t m = world_pts.size();
    if (m < 3 || obs_px.size() != m) return res;

    const glm::dmat3 R_u = rel_r_to_u.R * cam_r.R;
    const glm::dvec3 t0 = rel_r_to_u.R * cam_r.t;
    const glm::dvec3 v = rel_r_to_u.t;
    if (glm::length(v) < 1e-8) return res;

    std::vector<glm::dvec2> norms(m);
    for (std::size_t i = 0; i < m; ++i) {
        norms[i] = K_u.pixel_to_norm(obs_px[i]);
    }

    const double coarse_thresh = inlier_thresh_px * 2.2;
    std::vector<std::size_t> best_inliers;
    Extrinsics best_pose;
    double best_err_sum = 1e18;

    for (std::size_t k = 0; k < m; ++k) {
        const glm::dvec3 p = R_u * world_pts[k] + t0;
        const double ax = v.x + norms[k].x * v.z;
        const double bx = -(p.x + norms[k].x * p.z);
        const double ay = v.y + norms[k].y * v.z;
        const double by = -(p.y + norms[k].y * p.z);
        const double denom = ax * ax + ay * ay;
        if (denom < 1e-10) continue;
        const double s = (ax * bx + ay * by) / denom;
        if (!std::isfinite(s) || s <= 1e-4 || s > 200.0) continue;

        Extrinsics cand{R_u, t0 + s * v};
        std::vector<std::size_t> inl;
        inl.reserve(m);
        double esum = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            const double e = reprojection_error_px(cand, K_u, world_pts[i], obs_px[i]);
            if (e <= coarse_thresh) {
                inl.push_back(i);
                esum += e;
            }
        }
        if (inl.size() > best_inliers.size() ||
            (inl.size() == best_inliers.size() && !inl.empty() && esum < best_err_sum)) {
            best_inliers = std::move(inl);
            best_pose = cand;
            best_err_sum = esum;
        }
    }

    if (best_inliers.size() < 3) return res;

    for (int pass = 0; pass < 2; ++pass) {
        std::vector<glm::dvec3> in_pts;
        std::vector<glm::dvec2> in_px;
        std::vector<double> in_w;
        in_pts.reserve(best_inliers.size());
        in_px.reserve(best_inliers.size());
        in_w.reserve(best_inliers.size());
        for (std::size_t idx : best_inliers) {
            in_pts.push_back(world_pts[idx]);
            in_px.push_back(obs_px[idx]);
            in_w.push_back(idx < obs_w.size() ? obs_w[idx] : 1.0);
        }
        (void)refine_pose_lm(best_pose, K_u, in_pts, in_px, in_w, PosePriorTerm{}, 18);

        std::vector<std::size_t> refreshed;
        refreshed.reserve(m);
        double sum_e = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            const double e = reprojection_error_px(best_pose, K_u, world_pts[i], obs_px[i]);
            if (e <= inlier_thresh_px) {
                refreshed.push_back(i);
                sum_e += e;
            }
        }
        if (refreshed.size() < 3) return res;
        best_inliers = std::move(refreshed);
        res.mean_error_px = sum_e / static_cast<double>(best_inliers.size());
    }

    res.ok = true;
    res.pose = best_pose;
    res.inliers = std::move(best_inliers);
    return res;
}

// Computes the 2D UV centroid of a painted/region #InstanceId on a photo (returns nullopt if not present).
std::optional<glm::dvec2> compute_instance_uv_centroid_in_photo(const Photo& photo, std::string_view instance_id) {
    if (instance_id.empty()) return std::nullopt;

    if (!photo.bitmap_mask.empty()) {
        const auto& pal = photo.bitmap_mask.instance_palette();
        std::uint16_t target_idx = 0;
        for (std::size_t k = 1; k < pal.size(); ++k) {
            if (pal[k] == instance_id) {
                target_idx = static_cast<std::uint16_t>(k);
                break;
            }
        }
        if (target_idx != 0) {
            const int mw = photo.bitmap_mask.width();
            const int mh = photo.bitmap_mask.height();
            const auto& imap = photo.bitmap_mask.instance_map();
            const auto& ibits = photo.bitmap_mask.instance_bits();
            const std::uint64_t target_bit = (target_idx <= 64u) ? (std::uint64_t{1} << (target_idx - 1u)) : 0ULL;
            double sx = 0.0, sy = 0.0;
            std::size_t cnt = 0;
            for (int y = 0; y < mh; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * mw;
                for (int x = 0; x < mw; ++x) {
                    const std::size_t pidx = row + static_cast<std::size_t>(x);
                    const bool match = (target_bit != 0ULL && (ibits[pidx] & target_bit) != 0ULL) ||
                                       (imap[pidx] == target_idx);
                    if (match) {
                        sx += static_cast<double>(x) + 0.5;
                        sy += static_cast<double>(y) + 0.5;
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) {
                return glm::dvec2(sx / (static_cast<double>(cnt) * mw),
                                  sy / (static_cast<double>(cnt) * mh));
            }
        }
    }

    // Fallback: average centroid of matching SemanticRegion polygons
    double su = 0.0, sv = 0.0;
    std::size_t vcnt = 0;
    for (const auto& reg : photo.regions) {
        if (reg.instance_id != instance_id || reg.polygon_uv.empty()) continue;
        for (const auto& pt : reg.polygon_uv) {
            su += static_cast<double>(pt.x);
            sv += static_cast<double>(pt.y);
            ++vcnt;
        }
    }
    if (vcnt > 0) {
        return glm::dvec2(su / static_cast<double>(vcnt), sv / static_cast<double>(vcnt));
    }
    return std::nullopt;
}

// Estimates the 3D centroid of an #InstanceId inside a given SfmIsland using:
// (1) Median of triangulated 3D EnvironmentPoints carrying that instance_id, OR
// (2) Multi-view ray triangulation of 2D mask/region centroids across the island's registered cameras!
std::optional<glm::dvec3> estimate_instance_3d_centroid_in_island(const Project& project,
                                                                  const Group& group,
                                                                  const SfmIsland& island,
                                                                  std::string_view instance_id) {
    std::vector<double> xs, ys, zs;
    for (const auto& pt : group.environment.points) {
        if (pt.island_id == island.id && pt.instance_id == instance_id && is_finite_vec3(pt.position)) {
            xs.push_back(pt.position.x);
            ys.push_back(pt.position.y);
            zs.push_back(pt.position.z);
        }
    }
    if (!xs.empty()) {
        std::sort(xs.begin(), xs.end());
        std::sort(ys.begin(), ys.end());
        std::sort(zs.begin(), zs.end());
        return glm::dvec3(xs[xs.size() / 2], ys[ys.size() / 2], zs[zs.size() / 2]);
    }

    // Fallback: triangulate 2D mask/region centroid rays across registered cameras in this island
    std::vector<Extrinsics> obs_cams;
    std::vector<glm::dvec2> obs_norms;
    for (const auto& pid : island.photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (!ph || !ph->computed_pose.has_value()) continue;
        auto uv = compute_instance_uv_centroid_in_photo(*ph, instance_id);
        if (!uv) continue;
        const IntrinsicsMatrix K = resolve_photo_intrinsics(project, *ph, ph->width, ph->height);
        const glm::dvec2 px(uv->x * static_cast<double>(std::max(1, ph->width)),
                            uv->y * static_cast<double>(std::max(1, ph->height)));
        obs_cams.push_back(camera_pose_to_extrinsics(*ph->computed_pose));
        obs_norms.push_back(K.pixel_to_norm(px));
    }

    if (obs_cams.size() >= 2) {
        glm::dvec3 Xw{0.0};
        if (triangulate_point_multi_view(obs_cams, obs_norms, Xw) && is_finite_vec3(Xw)) {
            int in_front = 0;
            for (const auto& c : obs_cams) {
                if (c.world_to_cam(Xw).z < -1e-4) ++in_front;
            }
            if (in_front >= 2) {
                return Xw;
            }
        }
    }

    // Single-view fallback: project ray out to island's median depth from camera
    if (obs_cams.size() == 1) {
        const glm::dvec3 cam_c = obs_cams[0].camera_center();
        const glm::dvec3 isl_c = 0.5 * (island.bbox_min + island.bbox_max);
        const double depth = std::clamp(glm::length(isl_c - cam_c), 0.8, 10.0);
        const glm::dvec3 ray_c = glm::normalize(glm::dvec3(obs_norms[0].x, obs_norms[0].y, -1.0));
        return cam_c + (glm::transpose(obs_cams[0].R) * ray_c) * depth;
    }

    return std::nullopt;
}

} // namespace

Extrinsics camera_pose_to_extrinsics(const CameraPose& pose) noexcept {
    Extrinsics ext;
    const glm::dquat q = glm::length(pose.orientation) > 1e-8
        ? glm::normalize(pose.orientation)
        : glm::dquat(1.0, 0.0, 0.0, 0.0);
    const glm::dmat3 R_c2w = glm::mat3_cast(q);
    ext.R = glm::transpose(R_c2w);
    ext.t = -(ext.R * pose.position);
    return ext;
}

CameraPose extrinsics_to_camera_pose(const Extrinsics& ext,
                                     double reproj_error_px,
                                     Provenance prov) noexcept {
    CameraPose pose;
    pose.position = ext.camera_center();
    const glm::dmat3 R_c2w = glm::transpose(ext.R);
    glm::dquat q = glm::quat_cast(R_c2w);
    if (glm::length(q) > 1e-8) {
        q = glm::normalize(q);
    } else {
        q = glm::dquat(1.0, 0.0, 0.0, 0.0);
    }
    pose.orientation = q;
    pose.provenance = prov;
    pose.reprojection_error_px = reproj_error_px;
    pose.confidence = std::clamp(1.0 - reproj_error_px / 6.0, 0.25, 1.0);
    return pose;
}

IntrinsicsMatrix resolve_photo_intrinsics(const Project& project,
                                          const Photo& photo,
                                          int actual_width,
                                          int actual_height) noexcept {
    const int w = actual_width > 0 ? actual_width : std::max(1, photo.width);
    const int h = actual_height > 0 ? actual_height : std::max(1, photo.height);
    const double max_dim = static_cast<double>(std::max(w, h));

    double focal_px = 0.85 * max_dim;
    double cx = 0.5 * static_cast<double>(w);
    double cy = 0.5 * static_cast<double>(h);
    double k1 = 0.0;
    double k2 = 0.0;

    const CameraProfile* cp = !photo.camera_profile_id.empty()
        ? project.find_camera_profile(photo.camera_profile_id)
        : nullptr;

    if (cp && cp->intrinsics.focal_length_px > 10.0) {
        const int ref_max = std::max(cp->ref_width, cp->ref_height);
        if (ref_max > 0) {
            focal_px = cp->intrinsics.focal_length_px * (max_dim / static_cast<double>(ref_max));
        } else if (photo.width > 0 && photo.height > 0) {
            focal_px = cp->intrinsics.focal_length_px * (max_dim / static_cast<double>(std::max(photo.width, photo.height)));
        } else {
            focal_px = cp->intrinsics.focal_length_px;
        }
        k1 = std::clamp(cp->intrinsics.k1, -0.45, 0.45);
        k2 = std::clamp(cp->intrinsics.k2, -0.35, 0.35);
    } else if (photo.intrinsics.focal_length_px > 10.0) {
        if (photo.width > 0 && photo.height > 0) {
            const double ph_max = static_cast<double>(std::max(photo.width, photo.height));
            focal_px = photo.intrinsics.focal_length_px * (max_dim / ph_max);
            if (photo.intrinsics.cx > 1.0 && photo.intrinsics.cx < photo.width &&
                photo.intrinsics.cy > 1.0 && photo.intrinsics.cy < photo.height) {
                cx = photo.intrinsics.cx * (static_cast<double>(w) / static_cast<double>(photo.width));
                cy = photo.intrinsics.cy * (static_cast<double>(h) / static_cast<double>(photo.height));
            }
        } else {
            focal_px = photo.intrinsics.focal_length_px;
        }
        k1 = std::clamp(photo.intrinsics.k1, -0.45, 0.45);
        k2 = std::clamp(photo.intrinsics.k2, -0.35, 0.35);
    }

    focal_px = std::clamp(focal_px, 0.35 * max_dim, 4.0 * max_dim);
    return IntrinsicsMatrix{focal_px, focal_px, cx, cy, k1, k2};
}

SfmResult SfmEngine::reconstruct_group(const Project& project,
                                       std::string_view group_id,
                                       const std::filesystem::path& project_root,
                                       const SfmOptions& opts,
                                       const std::atomic<bool>* cancel_flag,
                                       const SfmProgressCallback& progress) {
    const auto t_start = std::chrono::steady_clock::now();
    SfmResult result;
    result.group_id = std::string(group_id);

    const Group* grp = project.find_group(group_id);
    if (!grp) {
        result.error = "Grupo no encontrado.";
        return result;
    }
    if (grp->kind != GroupKind::Atomic) {
        result.error = "Solo se puede ejecutar SfM en un grupo atomico.";
        return result;
    }

    std::vector<std::string> active_ids;
    std::vector<const Photo*> active_photos;
    std::size_t skipped_blurry = 0;
    for (const auto& pid : grp->photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (!ph) continue;
        if (ph->excluded_blurry) {
            ++skipped_blurry;
            continue;
        }
        active_ids.push_back(ph->id);
        active_photos.push_back(ph);
    }

    if (active_ids.size() < 2) {
        result.error = "Se necesitan al menos 2 fotos activas (no excluidas por borrosas) para SfM.";
        return result;
    }

    report_progress(progress, 0.02f, "Extrayendo RootSIFT",
                    "0 / " + std::to_string(active_ids.size()) + " fotos");

    FeatureExtractOptions fopts;
    fopts.max_image_dim = opts.max_image_dim;
    fopts.max_keypoints = opts.max_keypoints;

    std::vector<ImageFeatures> features(active_ids.size());
    std::atomic<std::size_t> done_cnt{0};
    std::mutex prog_mtx;

    parallel_for_index(active_ids.size(), opts.max_threads, cancel_flag, [&](std::size_t i) {
        features[i] = extract_features_from_file(project, *active_photos[i], group_id, project_root, fopts);
        const std::size_t c = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
        if (progress && (c == active_ids.size() || (c % 2 == 0))) {
            std::lock_guard<std::mutex> lk(prog_mtx);
            const float frac = 0.02f + 0.30f * (static_cast<float>(c) / static_cast<float>(active_ids.size()));
            report_progress(progress, frac, "Extrayendo RootSIFT",
                            std::to_string(c) + " / " + std::to_string(active_ids.size()) + " fotos");
        }
    });

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        result.summary = "SfM cancelado durante la extraccion de rasgos.";
        return result;
    }

    std::size_t unreadable = 0;
    for (const auto& f : features) {
        if (f.orig_width <= 0 || f.orig_height <= 0) ++unreadable;
    }

    result = reconstruct_from_features(project, group_id, active_ids, std::move(features), opts, cancel_flag, progress);
    if (skipped_blurry > 0) {
        result.logs.insert(result.logs.begin(),
                           "Omitidas " + std::to_string(skipped_blurry) + " fotos excluidas por borrosas.");
    }
    if (unreadable > 0) {
        result.logs.insert(result.logs.begin(),
                           "Aviso: " + std::to_string(unreadable) + " fotos no pudieron leerse en disco.");
    }
    result.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return result;
}

SfmResult SfmEngine::reconstruct_from_rgba(const Project& project,
                                           std::string_view group_id,
                                           const std::vector<InMemoryImageView>& images,
                                           const SfmOptions& opts,
                                           const std::atomic<bool>* cancel_flag,
                                           const SfmProgressCallback& progress) {
    const auto t_start = std::chrono::steady_clock::now();
    SfmResult result;
    result.group_id = std::string(group_id);

    std::vector<std::string> active_ids;
    std::vector<ImageFeatures> features;
    FeatureExtractOptions fopts;
    fopts.max_image_dim = opts.max_image_dim;
    fopts.max_keypoints = opts.max_keypoints;

    for (const auto& img : images) {
        const Photo* ph = project.find_photo(img.photo_id);
        if (!ph || ph->excluded_blurry || !img.rgba || img.width <= 0 || img.height <= 0) continue;
        active_ids.push_back(ph->id);
        features.push_back(extract_features_from_rgba(img.rgba, img.width, img.height, project, *ph, group_id, fopts));
    }

    if (active_ids.size() < 2) {
        result.error = "Se necesitan al menos 2 imagenes RGBA activas para SfM.";
        return result;
    }

    result = reconstruct_from_features(project, group_id, active_ids, std::move(features), opts, cancel_flag, progress);
    result.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return result;
}

SfmResult SfmEngine::reconstruct_from_features(const Project& project,
                                               std::string_view group_id,
                                               const std::vector<std::string>& active_photo_ids,
                                               std::vector<ImageFeatures> features,
                                               const SfmOptions& opts,
                                               const std::atomic<bool>* cancel_flag,
                                               const SfmProgressCallback& progress) {
    const auto t_start = std::chrono::steady_clock::now();
    SfmResult result;
    result.group_id = std::string(group_id);
    result.total_active_photos = active_photo_ids.size();

    const std::size_t N = active_photo_ids.size();
    if (N < 2 || features.size() != N) {
        result.error = "Datos insuficientes de fotos/rasgos para ejecutar SfM.";
        return result;
    }

    std::vector<const Photo*> photos(N, nullptr);
    std::vector<IntrinsicsMatrix> Ks_init(N);
    std::vector<double> init_focals(N, 1000.0);
    std::vector<std::string> calib_groups(N);
    std::size_t total_kps = 0;

    int max_orig_dim = 0;
    for (std::size_t i = 0; i < N; ++i) {
        photos[i] = project.find_photo(active_photo_ids[i]);
        if (!photos[i]) {
            result.error = "Foto no encontrada en el proyecto: " + active_photo_ids[i];
            return result;
        }
        Ks_init[i] = resolve_photo_intrinsics(project, *photos[i], features[i].orig_width, features[i].orig_height);
        init_focals[i] = Ks_init[i].fx;
        max_orig_dim = std::max(max_orig_dim, std::max(features[i].orig_width, features[i].orig_height));
        if (!photos[i]->camera_profile_id.empty()) {
            const CameraProfile* cp = project.find_camera_profile(photos[i]->camera_profile_id);
            calib_groups[i] = (cp && cp->shared_calibration) ? ("prof:" + cp->id) : ("photo:" + photos[i]->id);
        } else {
            calib_groups[i] = "res:" + std::to_string(features[i].orig_width) + "x" + std::to_string(features[i].orig_height);
        }
        total_kps += features[i].keypoints.size();
    }
    // Scale geometric pixel thresholds proportionally when original phone photos exceed working resolution (1280px)!
    const double res_scale = std::max(1.0, static_cast<double>(max_orig_dim) / static_cast<double>(std::max(128, opts.max_image_dim)));
    const double eff_reproj_thresh = opts.reproj_thresh_px * res_scale;

    result.logs.push_back("RootSIFT extraido: " + std::to_string(total_kps) + " puntos clave en " +
                          std::to_string(N) + " fotos activas (media " +
                          std::to_string(total_kps / std::max<std::size_t>(1, N)) + "/foto).");

    if (total_kps < 40) {
        result.error = "Muy pocos rasgos visuales detectados (" + std::to_string(total_kps) +
                       "). Comprueba que las imagenes existan y no esten totalmente enmascaradas.";
        return result;
    }

    // ==================== 1. Candidate Pair Selection ====================
    report_progress(progress, 0.34f, "Seleccionando pares", "Analizando secuencia, nombres, #IDs y SimHash");

    std::set<std::pair<int, int>> pair_set;
    auto add_pair = [&](int a, int b) {
        if (a == b || a < 0 || b < 0 || a >= static_cast<int>(N) || b >= static_cast<int>(N)) return;
        if (a > b) std::swap(a, b);
        pair_set.emplace(a, b);
    };

    if (N <= 28) {
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = i + 1; j < N; ++j) add_pair(static_cast<int>(i), static_cast<int>(j));
        }
    } else {
        const int win = std::max(2, opts.seq_window);
        for (std::size_t i = 0; i < N; ++i) {
            for (int d = 1; d <= win && i + static_cast<std::size_t>(d) < N; ++d) {
                add_pair(static_cast<int>(i), static_cast<int>(i) + d);
            }
        }

        std::vector<int> name_order(N);
        std::iota(name_order.begin(), name_order.end(), 0);
        std::sort(name_order.begin(), name_order.end(), [&](int a, int b) {
            const std::string& na = photos[static_cast<std::size_t>(a)]->name;
            const std::string& nb = photos[static_cast<std::size_t>(b)]->name;
            return (na.size() != nb.size()) ? (na.size() < nb.size()) : (na < nb);
        });
        for (std::size_t i = 0; i < N; ++i) {
            for (int d = 1; d <= win && i + static_cast<std::size_t>(d) < N; ++d) {
                add_pair(name_order[i], name_order[i + static_cast<std::size_t>(d)]);
            }
        }

        std::unordered_map<std::string, std::vector<int>> inst_to_photos;
        for (std::size_t i = 0; i < N; ++i) {
            for (const auto& iid : photos[i]->mask_instance_ids) {
                if (!iid.empty()) inst_to_photos[iid].push_back(static_cast<int>(i));
            }
            for (const auto& reg : photos[i]->regions) {
                if (!reg.instance_id.empty()) inst_to_photos[reg.instance_id].push_back(static_cast<int>(i));
            }
        }
        for (auto& [_, list] : inst_to_photos) {
            std::sort(list.begin(), list.end());
            list.erase(std::unique(list.begin(), list.end()), list.end());
            for (std::size_t a = 0; a < list.size(); ++a) {
                const std::size_t cap = std::min(list.size(), a + 12);
                for (std::size_t b = a + 1; b < cap; ++b) add_pair(list[a], list[b]);
            }
        }

        // Observe 1.1: Force-pair photos that share manual ControlPoints (Tie Points)
        if (!project.control_points.empty()) {
            std::unordered_map<std::string, int> pid_to_idx;
            pid_to_idx.reserve(N);
            for (std::size_t i = 0; i < N; ++i) pid_to_idx[photos[i]->id] = static_cast<int>(i);
            for (const auto& cp : project.control_points) {
                std::vector<int> obs_idxs;
                for (const auto& ob : cp.observations) {
                    if (auto it = pid_to_idx.find(ob.photo_id); it != pid_to_idx.end()) {
                        obs_idxs.push_back(it->second);
                    }
                }
                for (std::size_t a = 0; a < obs_idxs.size(); ++a) {
                    for (std::size_t b = a + 1; b < obs_idxs.size(); ++b) {
                        add_pair(obs_idxs[a], obs_idxs[b]);
                    }
                }
            }
        }

        for (std::size_t i = 0; i < N; ++i) {
            if (!photos[i]->prior_pose.has_value()) continue;
            const auto& pi = *photos[i]->prior_pose;
            if (pi.provenance != Provenance::Manual && pi.provenance != Provenance::AiVerified) continue;
            const glm::dvec3 fi = pi.forward();
            std::vector<std::pair<double, int>> cands;
            for (std::size_t j = 0; j < N; ++j) {
                if (i == j || !photos[j]->prior_pose.has_value()) continue;
                const auto& pj = *photos[j]->prior_pose;
                if (pj.provenance != Provenance::Manual && pj.provenance != Provenance::AiVerified) continue;
                if (glm::dot(fi, pj.forward()) > 0.25) {
                    cands.emplace_back(glm::length(pi.position - pj.position), static_cast<int>(j));
                }
            }
            std::sort(cands.begin(), cands.end());
            for (std::size_t k = 0; k < std::min<std::size_t>(8, cands.size()); ++k) {
                add_pair(static_cast<int>(i), cands[k].second);
            }
        }

        if (opts.max_loop_neighbors > 0) {
            const auto sigs = build_coarse_signatures(features, 384);
            std::vector<std::vector<std::pair<int, int>>> best_loops(N);
            parallel_for_index(N, opts.max_threads, cancel_flag, [&](std::size_t i) {
                if (sigs[i].size() < 12) return;
                std::vector<std::pair<int, int>> scored;
                for (std::size_t j = 0; j < N; ++j) {
                    if (i == j || sigs[j].size() < 12) continue;
                    const int hits = coarse_visual_overlap_score(sigs[i], sigs[j], 72);
                    if (hits >= 3) scored.emplace_back(hits, static_cast<int>(j));
                }
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                const std::size_t keep = std::min(scored.size(), static_cast<std::size_t>(opts.max_loop_neighbors));
                best_loops[i].assign(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep));
            });
            for (std::size_t i = 0; i < N; ++i) {
                for (const auto& [_, j] : best_loops[i]) add_pair(static_cast<int>(i), j);
            }
        }
    }

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        result.summary = "SfM cancelado.";
        return result;
    }

    std::vector<std::pair<int, int>> candidate_pairs(pair_set.begin(), pair_set.end());
    result.candidate_pairs = candidate_pairs.size();
    result.logs.push_back("Pares candidatos a verificar: " + std::to_string(candidate_pairs.size()));

    // ==================== 2. Parallel RootSIFT Matching & Essential Verification ====================
    std::vector<PairGeometry> pair_results(candidate_pairs.size());
    std::vector<bool> pair_ok(candidate_pairs.size(), false);
    std::vector<PairGeometry> soft_pair_results(candidate_pairs.size());
    std::vector<bool> soft_pair_ok(candidate_pairs.size(), false);
    std::atomic<std::size_t> matched_done{0};
    std::mutex prog_mtx;

    const int min_inliers_strict = std::max(8, opts.min_inliers);
    const int min_inliers_soft = std::max(8, std::min(10, min_inliers_strict));

    parallel_for_index(candidate_pairs.size(), opts.max_threads, cancel_flag, [&](std::size_t idx) {
        const int ia = candidate_pairs[idx].first;
        const int ib = candidate_pairs[idx].second;
        const auto& fa = features[static_cast<std::size_t>(ia)];
        const auto& fb = features[static_cast<std::size_t>(ib)];

        if (fa.keypoints.size() >= 12 && fb.keypoints.size() >= 12) {
            bool prior_consistent = true;
            if (photos[static_cast<std::size_t>(ia)]->prior_pose.has_value() &&
                photos[static_cast<std::size_t>(ib)]->prior_pose.has_value()) {
                const auto& pa = *photos[static_cast<std::size_t>(ia)]->prior_pose;
                const auto& pb = *photos[static_cast<std::size_t>(ib)]->prior_pose;
                if ((pa.provenance == Provenance::Manual || pa.provenance == Provenance::AiVerified) &&
                    (pb.provenance == Provenance::Manual || pb.provenance == Provenance::AiVerified)) {
                    prior_consistent = glm::dot(pa.forward(), pb.forward()) > -0.25;
                }
            }

            const auto matches = match_image_features(
                fa, fb, project,
                *photos[static_cast<std::size_t>(ia)],
                *photos[static_cast<std::size_t>(ib)],
                group_id, prior_consistent, 0.83, 365);

            if (static_cast<int>(matches.size()) >= min_inliers_soft) {
                std::vector<glm::dvec2> pts_a, pts_b;
                pts_a.reserve(matches.size());
                pts_b.reserve(matches.size());
                for (const auto& m : matches) {
                    pts_a.push_back(fa.keypoints[m.idx_a].px);
                    pts_b.push_back(fb.keypoints[m.idx_b].px);
                }

                const std::uint32_t seed = 2026u + static_cast<std::uint32_t>(ia * 131 + ib * 977);
                const auto eres = estimate_essential_ransac(
                    pts_a, pts_b,
                    Ks_init[static_cast<std::size_t>(ia)],
                    Ks_init[static_cast<std::size_t>(ib)],
                    eff_reproj_thresh, 850, seed, min_inliers_soft);

                if (eres.ok && static_cast<int>(eres.inliers.size()) >= min_inliers_soft) {
                    PairGeometry pg;
                    pg.i = ia;
                    pg.j = ib;
                    pg.rel_pose = eres.cam2_rel;
                    pg.median_parallax_deg = eres.median_parallax_deg;
                    pg.inliers.reserve(eres.inliers.size());
                    for (std::size_t mi : eres.inliers) pg.inliers.push_back(matches[mi]);
                    if (static_cast<int>(eres.inliers.size()) >= min_inliers_strict) {
                        pair_results[idx] = std::move(pg);
                        pair_ok[idx] = true;
                    } else {
                        soft_pair_results[idx] = std::move(pg);
                        soft_pair_ok[idx] = true;
                    }
                }
            }
        }

        const std::size_t c = matched_done.fetch_add(1, std::memory_order_relaxed) + 1;
        if (progress && (c == candidate_pairs.size() || (c % 8 == 0))) {
            std::lock_guard<std::mutex> lk(prog_mtx);
            const float frac = 0.35f + 0.30f * (static_cast<float>(c) / static_cast<float>(candidate_pairs.size()));
            report_progress(progress, frac, "Emparejando RootSIFT y geometria",
                            std::to_string(c) + " / " + std::to_string(candidate_pairs.size()) + " pares");
        }
    });

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        result.summary = "SfM cancelado durante la verificacion geometrica.";
        return result;
    }

    std::vector<PairGeometry> edges;
    for (std::size_t idx = 0; idx < candidate_pairs.size(); ++idx) {
        if (pair_ok[idx]) edges.push_back(std::move(pair_results[idx]));
    }
    if (edges.empty()) {
        for (std::size_t idx = 0; idx < candidate_pairs.size(); ++idx) {
            if (soft_pair_ok[idx]) edges.push_back(std::move(soft_pair_results[idx]));
        }
    }

    result.verified_pairs = edges.size();
    result.logs.push_back("Pares geometricamente verificados (RootSIFT + Esencial): " + std::to_string(edges.size()));

    if (edges.empty()) {
        result.error = "No se encontraron pares de fotos con suficiente solapamiento geometrico. "
                       "Asegurate de que las fotos compartan vista y tengan buen enfoque.";
        return result;
    }

    std::vector<std::vector<std::pair<std::size_t, int>>> adj(N);
    for (std::size_t e = 0; e < edges.size(); ++e) {
        adj[static_cast<std::size_t>(edges[e].i)].emplace_back(e, edges[e].j);
        adj[static_cast<std::size_t>(edges[e].j)].emplace_back(e, edges[e].i);
    }

    // ==================== 3. Connected Components (Islands) Discovery ====================
    std::vector<int> comp_id(N, -1);
    std::vector<std::vector<std::size_t>> components;
    for (std::size_t i = 0; i < N; ++i) {
        if (comp_id[i] >= 0 || adj[i].empty()) continue;
        const int cid = static_cast<int>(components.size());
        std::vector<std::size_t> members;
        members.push_back(i);
        comp_id[i] = cid;
        for (std::size_t head = 0; head < members.size(); ++head) {
            const std::size_t cur = members[head];
            for (const auto& [_, nbr] : adj[cur]) {
                const std::size_t nb = static_cast<std::size_t>(nbr);
                if (comp_id[nb] < 0) {
                    comp_id[nb] = cid;
                    members.push_back(nb);
                }
            }
        }
        components.push_back(std::move(members));
    }

    std::vector<int> comp_order(components.size());
    std::iota(comp_order.begin(), comp_order.end(), 0);
    std::sort(comp_order.begin(), comp_order.end(), [&](int a, int b) {
        return components[static_cast<std::size_t>(a)].size() > components[static_cast<std::size_t>(b)].size();
    });

    {
        std::ostringstream css;
        css << "Islas visuales detectadas (" << comp_order.size() << "): [";
        for (std::size_t k = 0; k < std::min<std::size_t>(8, comp_order.size()); ++k) {
            if (k > 0) css << ", ";
            css << components[static_cast<std::size_t>(comp_order[k])].size();
        }
        if (comp_order.size() > 8) css << ", ...";
        css << "] fotos.";
        result.logs.push_back(css.str());
    }

    // ==================== 4. Multi-Island Incremental Reconstruction ====================
    const int max_islands = opts.additive_only ? 1 : std::clamp(opts.max_islands, 1, 8);
    std::vector<bool> global_assigned(N, false);
    double next_island_x_min = 0.0;
    double global_err_sum = 0.0;
    std::size_t global_err_cnt = 0;

    struct PrimaryTrackRef {
        glm::dvec3 xyz{0.0};
        std::vector<std::array<std::uint8_t, 128>> descs;
    };
    std::vector<PrimaryTrackRef> primary_track_refs;

    for (std::size_t ord_idx = 0; ord_idx < comp_order.size() && static_cast<int>(result.islands.size()) < max_islands; ++ord_idx) {
        if (is_cancelled(cancel_flag)) {
            result.cancelled = true;
            result.summary = "SfM cancelado durante la reconstruccion multi-isla.";
            return result;
        }

        const int target_cid = comp_order[ord_idx];
        const auto& comp_members = components[static_cast<std::size_t>(target_cid)];
        std::size_t unassigned_in_comp = 0;
        for (std::size_t m : comp_members) {
            if (!global_assigned[m]) ++unassigned_in_comp;
        }
        // Skip tiny 2-photo residual fragments after the main island unless it's the very first island
        const std::size_t min_comp_size = (result.islands.empty()) ? 2 : 3;
        if (unassigned_in_comp < min_comp_size) continue;

        const std::size_t island_num = result.islands.size() + 1;
        const std::string island_id = "island-" + std::to_string(island_num);

        // Local working state for this island
        std::vector<Extrinsics> cams(N);
        std::vector<IntrinsicsMatrix> Ks = Ks_init;
        std::vector<bool> registered(N, false);
        std::vector<bool> locked_cams(N, false);
        std::vector<Track3D> tracks;
        std::vector<std::vector<int>> kp_to_track(N);
        for (std::size_t i = 0; i < N; ++i) {
            kp_to_track[i].assign(features[i].keypoints.size(), -1);
        }

        auto triangulate_matches = [&](std::size_t ia,
                                       std::size_t ib,
                                       const std::vector<FeatureMatch>& matches_in,
                                       double min_ang_deg) -> std::size_t {
            if (!registered[ia] || !registered[ib]) return 0;
            const Extrinsics& ca = cams[ia];
            const Extrinsics& cb = cams[ib];
            const glm::dvec3 center_a = ca.camera_center();
            const glm::dvec3 center_b = cb.camera_center();
            const double baseline = glm::length(center_a - center_b);
            if (baseline < 1e-5) return 0;

            std::size_t added = 0;
            for (const auto& m : matches_in) {
                const int ta = kp_to_track[ia][m.idx_a];
                const int tb = kp_to_track[ib][m.idx_b];
                if (ta >= 0 && tb >= 0) {
                    // Merge duplicate tracks representing the same physical 3D landmark (eliminates duplicate-track ratio killers!)
                    if (ta != tb) {
                        Track3D& tra = tracks[static_cast<std::size_t>(ta)];
                        Track3D& trb = tracks[static_cast<std::size_t>(tb)];
                        if (tra.valid && trb.valid) {
                            const int keep_id = (tra.obs.size() >= trb.obs.size()) ? ta : tb;
                            const int drop_id = (keep_id == ta) ? tb : ta;
                            Track3D& keep_tr = tracks[static_cast<std::size_t>(keep_id)];
                            Track3D& drop_tr = tracks[static_cast<std::size_t>(drop_id)];
                            bool can_merge = true;
                            for (const auto& [pi, kpi] : drop_tr.obs) {
                                if (keep_tr.has_photo(pi)) {
                                    can_merge = false;
                                    break;
                                }
                                const std::size_t p = static_cast<std::size_t>(pi);
                                if (registered[p] &&
                                    reprojection_error_px(cams[p], Ks[p], keep_tr.xyz, features[p].keypoints[kpi].px) > eff_reproj_thresh * 1.15) {
                                    can_merge = false;
                                    break;
                                }
                            }
                            if (can_merge) {
                                for (const auto& [pi, kpi] : drop_tr.obs) {
                                    keep_tr.obs.emplace_back(pi, kpi);
                                    kp_to_track[static_cast<std::size_t>(pi)][kpi] = keep_id;
                                }
                                drop_tr.obs.clear();
                                drop_tr.valid = false;
                            }
                        }
                    }
                    continue;
                }

                if (ta >= 0 && tb < 0) {
                    Track3D& tr = tracks[static_cast<std::size_t>(ta)];
                    if (tr.valid && !tr.has_photo(static_cast<int>(ib))) {
                        if (reprojection_error_px(cb, Ks[ib], tr.xyz, features[ib].keypoints[m.idx_b].px) <= eff_reproj_thresh) {
                            tr.obs.emplace_back(static_cast<int>(ib), m.idx_b);
                            kp_to_track[ib][m.idx_b] = ta;
                        }
                    }
                    continue;
                }
                if (tb >= 0 && ta < 0) {
                    Track3D& tr = tracks[static_cast<std::size_t>(tb)];
                    if (tr.valid && !tr.has_photo(static_cast<int>(ia))) {
                        if (reprojection_error_px(ca, Ks[ia], tr.xyz, features[ia].keypoints[m.idx_a].px) <= eff_reproj_thresh) {
                            tr.obs.emplace_back(static_cast<int>(ia), m.idx_a);
                            kp_to_track[ia][m.idx_a] = tb;
                        }
                    }
                    continue;
                }

                const glm::dvec2 px_a = features[ia].keypoints[m.idx_a].px;
                const glm::dvec2 px_b = features[ib].keypoints[m.idx_b].px;
                glm::dvec3 Xw{0.0};
                if (!triangulate_point_two_view(ca, cb, Ks[ia].pixel_to_norm(px_a), Ks[ib].pixel_to_norm(px_b), Xw)) {
                    continue;
                }
                if (!is_finite_vec3(Xw)) continue;

                const glm::dvec3 Xca = ca.world_to_cam(Xw);
                const glm::dvec3 Xcb = cb.world_to_cam(Xw);
                if (Xca.z >= -1e-4 || Xcb.z >= -1e-4) continue;
                if (-Xca.z > baseline * 150.0 || -Xcb.z > baseline * 150.0) continue;

                const double ang = triangulation_angle_deg(center_a, center_b, Xw);
                if (ang < min_ang_deg) continue;

                if (reprojection_error_px(ca, Ks[ia], Xw, px_a) > eff_reproj_thresh ||
                    reprojection_error_px(cb, Ks[ib], Xw, px_b) > eff_reproj_thresh) {
                    continue;
                }

                Track3D tr;
                tr.xyz = Xw;
                tr.valid = true;
                tr.obs.emplace_back(static_cast<int>(ia), m.idx_a);
                tr.obs.emplace_back(static_cast<int>(ib), m.idx_b);
                const int tid = static_cast<int>(tracks.size());
                tracks.push_back(std::move(tr));
                kp_to_track[ia][m.idx_a] = tid;
                kp_to_track[ib][m.idx_b] = tid;
                ++added;
            }
            return added;
        };

        auto triangulate_edge = [&](std::size_t edge_idx, double min_ang_deg) -> std::size_t {
            const auto& eg = edges[edge_idx];
            return triangulate_matches(static_cast<std::size_t>(eg.i), static_cast<std::size_t>(eg.j), eg.inliers, min_ang_deg);
        };

        int gauge_cam = -1;
        std::size_t registered_count = 0;
        bool used_additive_seed = false;

        // Additive mode (Rule R-09) only on Island 1
        if (opts.additive_only && island_num == 1) {
            std::size_t existing_cnt = 0;
            for (std::size_t i = 0; i < N; ++i) {
                if (photos[i]->computed_pose.has_value()) {
                    cams[i] = camera_pose_to_extrinsics(*photos[i]->computed_pose);
                    registered[i] = true;
                    locked_cams[i] = true;
                    if (gauge_cam < 0) gauge_cam = static_cast<int>(i);
                    ++existing_cnt;
                }
            }
            if (existing_cnt >= 2) {
                std::size_t seed_pts = 0;
                for (std::size_t e = 0; e < edges.size(); ++e) {
                    if (registered[static_cast<std::size_t>(edges[e].i)] &&
                        registered[static_cast<std::size_t>(edges[e].j)]) {
                        seed_pts += triangulate_edge(e, opts.min_triangulation_angle_deg);
                    }
                }
                if (seed_pts >= 12) {
                    used_additive_seed = true;
                    registered_count = existing_cnt;
                    result.additive_used = true;
                    result.logs.push_back("Modo Aditivo (R-09): reutilizadas " + std::to_string(existing_cnt) +
                                          " poses previas (" + std::to_string(seed_pts) + " puntos base).");
                } else {
                    std::fill(registered.begin(), registered.end(), false);
                    std::fill(locked_cams.begin(), locked_cams.end(), false);
                    tracks.clear();
                    for (auto& v : kp_to_track) std::fill(v.begin(), v.end(), -1);
                    gauge_cam = -1;
                }
            }
        }

        if (!used_additive_seed) {
            auto pick_seed_in_comp = [&](double min_parallax) -> int {
                int best = -1;
                double best_score = -1.0;
                for (std::size_t e = 0; e < edges.size(); ++e) {
                    const auto& eg = edges[e];
                    const std::size_t ei = static_cast<std::size_t>(eg.i);
                    const std::size_t ej = static_cast<std::size_t>(eg.j);
                    if (comp_id[ei] != target_cid || global_assigned[ei] || global_assigned[ej]) continue;
                    if (eg.median_parallax_deg < min_parallax) continue;
                    const double par_factor = std::clamp(eg.median_parallax_deg, 1.0, 22.0);
                    const double deg_bonus = 1.0 + 0.15 * static_cast<double>(adj[ei].size() + adj[ej].size());
                    const double score = static_cast<double>(eg.inliers.size()) * par_factor * deg_bonus;
                    if (score > best_score) {
                        best_score = score;
                        best = static_cast<int>(e);
                    }
                }
                return best;
            };

            int seed_edge = pick_seed_in_comp(4.0);
            if (seed_edge < 0) seed_edge = pick_seed_in_comp(1.5);
            if (seed_edge < 0) seed_edge = pick_seed_in_comp(0.3);
            if (seed_edge < 0) continue;

            const auto& seg = edges[static_cast<std::size_t>(seed_edge)];
            const std::size_t si = static_cast<std::size_t>(seg.i);
            const std::size_t sj = static_cast<std::size_t>(seg.j);

            cams[si] = Extrinsics{};
            cams[sj] = seg.rel_pose;
            registered[si] = true;
            registered[sj] = true;
            gauge_cam = seg.i;
            registered_count = 2;

            const std::size_t init_pts = triangulate_edge(static_cast<std::size_t>(seed_edge),
                                                          std::min(0.8, opts.min_triangulation_angle_deg));
            if (init_pts < 8) continue;

            run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                  features, registered, locked_cams, gauge_cam, true, false, false,
                                  eff_reproj_thresh, opts.min_triangulation_angle_deg * 0.5, 6,
                                  opts.max_threads, cancel_flag);
        }

        // Resolution-scaled spatial cross-scale track lookup
        const double snap_r_px = 2.5 * res_scale;
        const double snap_r2 = snap_r_px * snap_r_px;
        auto lookup_track_with_spatial_snap = [&](std::size_t cam_idx, std::uint32_t kp_idx) -> int {
            const int direct = kp_to_track[cam_idx][kp_idx];
            if (direct >= 0 && tracks[static_cast<std::size_t>(direct)].valid) return direct;
            const glm::dvec2 qpx = features[cam_idx].keypoints[kp_idx].px;
            int best_tid = -1;
            double best_d2 = snap_r2;
            const auto& kps = features[cam_idx].keypoints;
            const auto& map_v = kp_to_track[cam_idx];
            for (std::size_t k = 0; k < map_v.size(); ++k) {
                const int tid = map_v[k];
                if (tid < 0 || !tracks[static_cast<std::size_t>(tid)].valid) continue;
                const glm::dvec2 d = kps[k].px - qpx;
                const double d2 = d.x * d.x + d.y * d.y;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_tid = tid;
                }
            }
            return best_tid;
        };

        auto run_incremental_pass = [&](bool second_pass) -> std::size_t {
            std::vector<bool> failed_recently(N, false);
            std::size_t newly_registered = 0;
            std::size_t since_last_ba = 0;

            while (!is_cancelled(cancel_flag)) {
                int best_cam = -1;
                std::size_t best_obs_cnt = 0;

                for (std::size_t u = 0; u < N; ++u) {
                    if (registered[u] || global_assigned[u] || failed_recently[u]) continue;
                    std::set<int> seen_tracks;
                    for (const auto& [eidx, nbr] : adj[u]) {
                        if (!registered[static_cast<std::size_t>(nbr)]) continue;
                        const auto& eg = edges[eidx];
                        const bool u_is_i = (eg.i == static_cast<int>(u));
                        for (const auto& m : eg.inliers) {
                            const std::uint32_t kp_nbr = u_is_i ? m.idx_b : m.idx_a;
                            const int tid = lookup_track_with_spatial_snap(static_cast<std::size_t>(nbr), kp_nbr);
                            if (tid >= 0) seen_tracks.insert(tid);
                        }
                    }
                    if (seen_tracks.size() > best_obs_cnt) {
                        best_obs_cnt = seen_tracks.size();
                        best_cam = static_cast<int>(u);
                    }
                }

                if (best_cam < 0 || best_obs_cnt < 3) break;

                const std::size_t u = static_cast<std::size_t>(best_cam);
                struct Corr2D3D {
                    std::uint32_t kp_u = 0;
                    int track_id = -1;
                    double weight = 1.0;
                    int dist_sq = 0x3FFFFFFF;
                };
                std::unordered_map<std::uint32_t, Corr2D3D> by_kp;
                std::vector<std::pair<std::size_t, std::size_t>> reg_edges;
                for (const auto& [eidx, nbr] : adj[u]) {
                    if (!registered[static_cast<std::size_t>(nbr)]) continue;
                    const auto& eg = edges[eidx];
                    reg_edges.emplace_back(eg.inliers.size(), eidx);
                    const bool u_is_i = (eg.i == best_cam);
                    for (const auto& m : eg.inliers) {
                        const std::uint32_t kp_u = u_is_i ? m.idx_a : m.idx_b;
                        const std::uint32_t kp_nbr = u_is_i ? m.idx_b : m.idx_a;
                        const int tid = lookup_track_with_spatial_snap(static_cast<std::size_t>(nbr), kp_nbr);
                        if (tid < 0) continue;
                        auto it = by_kp.find(kp_u);
                        if (it == by_kp.end() || m.distance_sq < it->second.dist_sq) {
                            by_kp[kp_u] = Corr2D3D{kp_u, tid, m.semantic_weight, m.distance_sq};
                        }
                    }
                }

                std::unordered_map<int, Corr2D3D> by_track;
                for (const auto& [_, c] : by_kp) {
                    auto it = by_track.find(c.track_id);
                    if (it == by_track.end() || c.dist_sq < it->second.dist_sq) {
                        by_track[c.track_id] = c;
                    }
                }

                std::vector<Corr2D3D> corrs;
                std::vector<glm::dvec3> world_pts;
                std::vector<glm::dvec2> obs_px;
                std::vector<double> obs_w;
                corrs.reserve(by_track.size());
                world_pts.reserve(by_track.size());
                obs_px.reserve(by_track.size());
                obs_w.reserve(by_track.size());
                for (const auto& [_, c] : by_track) {
                    corrs.push_back(c);
                    world_pts.push_back(tracks[static_cast<std::size_t>(c.track_id)].xyz);
                    obs_px.push_back(features[u].keypoints[c.kp_u].px);
                    obs_w.push_back(c.weight);
                }
                if (corrs.size() < 3) {
                    failed_recently[u] = true;
                    continue;
                }

                const double pnp_thresh = eff_reproj_thresh * 1.6;
                RansacPnpResult best_reg;
                bool used_rel = false;

                std::sort(reg_edges.begin(), reg_edges.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (std::size_t k = 0; k < std::min<std::size_t>(4, reg_edges.size()); ++k) {
                    const auto& eg = edges[reg_edges[k].second];
                    const bool r_is_i = (eg.j == best_cam);
                    const std::size_t r_idx = static_cast<std::size_t>(r_is_i ? eg.i : eg.j);
                    Extrinsics rel_r_to_u;
                    if (r_is_i) {
                        rel_r_to_u = eg.rel_pose;
                    } else {
                        rel_r_to_u.R = glm::transpose(eg.rel_pose.R);
                        rel_r_to_u.t = -(rel_r_to_u.R * eg.rel_pose.t);
                    }
                    const auto cand = estimate_pose_from_relative_edge(
                        cams[r_idx], rel_r_to_u, world_pts, obs_px, obs_w, Ks[u], pnp_thresh);
                    if (cand.ok && (cand.inliers.size() > best_reg.inliers.size() ||
                                    (cand.inliers.size() == best_reg.inliers.size() && cand.mean_error_px < best_reg.mean_error_px))) {
                        best_reg = cand;
                        used_rel = true;
                    }
                }

                if (corrs.size() >= 4) {
                    const std::uint32_t seed = 1337u + static_cast<std::uint32_t>(u * 7919 + (second_pass ? 555 : 0));
                    const int pnp_min_in = std::max(5, std::min(opts.min_pnp_inliers, static_cast<int>(corrs.size() / 2)));
                    const auto pnp = estimate_pnp_ransac(world_pts, obs_px, obs_w, Ks[u], PosePriorTerm{}, pnp_thresh, 650, seed, pnp_min_in);
                    if (pnp.ok && (pnp.inliers.size() > best_reg.inliers.size() ||
                                   (pnp.inliers.size() == best_reg.inliers.size() && pnp.mean_error_px < best_reg.mean_error_px))) {
                        best_reg = pnp;
                        used_rel = false;
                    }
                }

                const std::size_t req_inliers = used_rel
                    ? std::min<std::size_t>(static_cast<std::size_t>(std::max(3, opts.min_pnp_inliers / 2)),
                                            std::max<std::size_t>(3, corrs.size() / 2))
                    : std::min<std::size_t>(static_cast<std::size_t>(std::max(5, opts.min_pnp_inliers)),
                                            std::max<std::size_t>(5, corrs.size() / 2));

                if (!best_reg.ok || best_reg.inliers.size() < req_inliers ||
                    best_reg.mean_error_px > pnp_thresh * 1.1 ||
                    !is_finite_mat3(best_reg.pose.R) || !is_finite_vec3(best_reg.pose.t)) {
                    failed_recently[u] = true;
                    continue;
                }

                cams[u] = best_reg.pose;
                registered[u] = true;
                ++registered_count;
                ++newly_registered;
                ++since_last_ba;

                for (std::size_t ci : best_reg.inliers) {
                    const auto& c = corrs[ci];
                    Track3D& tr = tracks[static_cast<std::size_t>(c.track_id)];
                    if (tr.valid && !tr.has_photo(best_cam) && kp_to_track[u][c.kp_u] < 0) {
                        tr.obs.emplace_back(best_cam, c.kp_u);
                        kp_to_track[u][c.kp_u] = c.track_id;
                    }
                }

                std::size_t new_pts = 0;
                for (const auto& [eidx, nbr] : adj[u]) {
                    if (registered[static_cast<std::size_t>(nbr)]) {
                        new_pts += triangulate_edge(eidx, opts.min_triangulation_angle_deg);
                    }
                }
                if (new_pts > 0) std::fill(failed_recently.begin(), failed_recently.end(), false);

                report_progress(progress,
                                std::min(0.88f, 0.65f + 0.22f * static_cast<float>(result.registered_photos + registered_count) / static_cast<float>(N)),
                                "Reconstruyendo Isla " + std::to_string(island_num),
                                std::to_string(registered_count) + " camaras en isla");

                if (since_last_ba >= 5 || registered_count == 4 || registered_count == 8) {
                    since_last_ba = 0;
                    run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                          features, registered, locked_cams, gauge_cam,
                                          !used_additive_seed,
                                          opts.enable_focal_refinement && registered_count >= 5,
                                          opts.enable_distortion_refinement && registered_count >= 8,
                                          eff_reproj_thresh, opts.min_triangulation_angle_deg, 5,
                                          opts.max_threads, cancel_flag);
                }
            }
            return newly_registered;
        };

        (void)run_incremental_pass(false);
        if (is_cancelled(cancel_flag)) {
            result.cancelled = true;
            result.summary = "SfM cancelado.";
            return result;
        }

        // Global BA for this island (joint focal + k1/k2 radial distortion self-calibration!)
        run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                              features, registered, locked_cams, gauge_cam,
                              !used_additive_seed,
                              opts.enable_focal_refinement,
                              opts.enable_distortion_refinement && registered_count >= 5,
                              eff_reproj_thresh, opts.min_triangulation_angle_deg,
                              island_num == 1 ? std::max(8, opts.ba_iterations) : std::max(6, opts.ba_iterations / 2),
                              opts.max_threads, cancel_flag);

        // Direct 3D-Track Guided RootSIFT PnP Rescue (can even absorb neighboring disconnected islands into Island 1!)
        if (registered_count < N) {
            std::size_t rescued_total = run_incremental_pass(true);
            const int max_rounds = (island_num == 1) ? 3 : 1;
            for (int round = 0; round < max_rounds && !is_cancelled(cancel_flag); ++round) {
                struct TrackDesc {
                    int tid = -1;
                    glm::dvec3 xyz{0.0};
                    std::vector<std::array<std::uint8_t, 128>> descs;
                };
                std::vector<TrackDesc> tdescs;
                tdescs.reserve(tracks.size());
                glm::dvec3 tbmin(1e30), tbmax(-1e30);
                for (std::size_t tid = 0; tid < tracks.size(); ++tid) {
                    const auto& tr = tracks[tid];
                    if (!tr.valid || tr.obs.size() < 2) continue;
                    TrackDesc td;
                    td.tid = static_cast<int>(tid);
                    td.xyz = tr.xyz;
                    tbmin = glm::min(tbmin, tr.xyz);
                    tbmax = glm::max(tbmax, tr.xyz);
                    const std::size_t nobs = tr.obs.size();
                    const std::size_t step = std::max<std::size_t>(1, nobs / 3);
                    for (std::size_t k = 0; k < nobs && td.descs.size() < 3; k += step) {
                        const auto [pi, kpi] = tr.obs[k];
                        td.descs.push_back(features[static_cast<std::size_t>(pi)].keypoints[kpi].sift_desc);
                    }
                    if (!td.descs.empty()) tdescs.push_back(std::move(td));
                }
                if (tdescs.size() < 20) break;
                const double t_ext = std::max(0.1, glm::length(tbmax - tbmin));
                const double dup_xyz_r2 = (t_ext * 0.012) * (t_ext * 0.012);

                std::vector<std::size_t> unreg;
                for (std::size_t u = 0; u < N; ++u) {
                    if (!registered[u] && !global_assigned[u] && features[u].keypoints.size() >= 20) {
                        unreg.push_back(u);
                    }
                }
                if (unreg.empty()) break;

                struct RescueCand {
                    std::size_t u = 0;
                    RansacPnpResult pnp;
                    std::vector<std::pair<std::uint32_t, int>> cpairs;
                };
                std::vector<RescueCand> rescues(unreg.size());
                std::vector<bool> rescue_ok(unreg.size(), false);
                constexpr int kMaxSiftSq = 365 * 365;
                constexpr double kRatioSq = 0.85 * 0.85;

                parallel_for_index(unreg.size(), opts.max_threads, cancel_flag, [&](std::size_t idx) {
                    const std::size_t u = unreg[idx];
                    const auto& kps = features[u].keypoints;
                    std::unordered_map<int, std::pair<std::uint32_t, int>> best_kp_for_track;

                    for (std::size_t ki = 0; ki < kps.size(); ++ki) {
                        const auto& d_u = kps[ki].sift_desc;
                        int d1 = 0x3FFFFFFF, d2 = 0x3FFFFFFF;
                        int best_ti = -1;
                        glm::dvec3 best_xyz(0.0);
                        for (std::size_t ti = 0; ti < tdescs.size(); ++ti) {
                            int dmin = 0x3FFFFFFF;
                            for (const auto& dt : tdescs[ti].descs) {
                                const int d = sift_l2_sq_dist(d_u, dt);
                                if (d < dmin) dmin = d;
                            }
                            if (dmin < d1) {
                                if (best_ti >= 0) {
                                    const glm::dvec3 dd = best_xyz - tdescs[ti].xyz;
                                    if (glm::dot(dd, dd) > dup_xyz_r2) {
                                        d2 = d1;
                                    }
                                }
                                d1 = dmin;
                                best_ti = static_cast<int>(ti);
                                best_xyz = tdescs[ti].xyz;
                            } else if (dmin < d2) {
                                if (best_ti >= 0) {
                                    const glm::dvec3 dd = tdescs[ti].xyz - best_xyz;
                                    if (glm::dot(dd, dd) > dup_xyz_r2) {
                                        d2 = dmin;
                                    }
                                } else {
                                    d2 = dmin;
                                }
                            }
                        }
                        if (best_ti >= 0 && d1 <= kMaxSiftSq && static_cast<double>(d1) <= kRatioSq * static_cast<double>(d2)) {
                            const int tid = tdescs[static_cast<std::size_t>(best_ti)].tid;
                            auto it = best_kp_for_track.find(tid);
                            if (it == best_kp_for_track.end() || d1 < it->second.second) {
                                best_kp_for_track[tid] = {static_cast<std::uint32_t>(ki), d1};
                            }
                        }
                    }

                    if (best_kp_for_track.size() < 7) return;

                    std::vector<glm::dvec3> wpts;
                    std::vector<glm::dvec2> pxs;
                    std::vector<double> wts;
                    std::vector<std::pair<std::uint32_t, int>> cpairs;
                    wpts.reserve(best_kp_for_track.size());
                    pxs.reserve(best_kp_for_track.size());
                    wts.reserve(best_kp_for_track.size());
                    cpairs.reserve(best_kp_for_track.size());
                    for (const auto& [tid, kp_dist] : best_kp_for_track) {
                        wpts.push_back(tracks[static_cast<std::size_t>(tid)].xyz);
                        pxs.push_back(kps[kp_dist.first].px);
                        wts.push_back(1.0);
                        cpairs.emplace_back(kp_dist.first, tid);
                    }

                    const auto pnp = estimate_pnp_ransac(
                        wpts, pxs, wts, Ks[u], PosePriorTerm{},
                        eff_reproj_thresh * 1.5, 800, 9001u + static_cast<std::uint32_t>(u * 31 + round * 997), 7);
                    if (pnp.ok && pnp.inliers.size() >= 7 &&
                        pnp.mean_error_px <= eff_reproj_thresh * 1.25 &&
                        is_finite_mat3(pnp.pose.R) && is_finite_vec3(pnp.pose.t)) {
                        rescues[idx].u = u;
                        rescues[idx].pnp = pnp;
                        rescues[idx].cpairs = std::move(cpairs);
                        rescue_ok[idx] = true;
                    }
                });

                std::size_t added_this_round = 0;
                for (std::size_t idx = 0; idx < unreg.size(); ++idx) {
                    if (!rescue_ok[idx]) continue;
                    const std::size_t u = rescues[idx].u;
                    if (registered[u] || global_assigned[u]) continue;
                    cams[u] = rescues[idx].pnp.pose;
                    registered[u] = true;
                    ++registered_count;
                    ++added_this_round;
                    ++rescued_total;

                    for (std::size_t ci : rescues[idx].pnp.inliers) {
                        const auto [kp_u, tid] = rescues[idx].cpairs[ci];
                        Track3D& tr = tracks[static_cast<std::size_t>(tid)];
                        if (tr.valid && !tr.has_photo(static_cast<int>(u)) && kp_to_track[u][kp_u] < 0) {
                            tr.obs.emplace_back(static_cast<int>(u), kp_u);
                            kp_to_track[u][kp_u] = tid;
                        }
                    }

                    for (const auto& [eidx, nbr] : adj[u]) {
                        if (registered[static_cast<std::size_t>(nbr)]) {
                            (void)triangulate_edge(eidx, opts.min_triangulation_angle_deg);
                        }
                    }
                    const glm::dvec3 cu = cams[u].camera_center();
                    const glm::dvec3 fu = glm::transpose(cams[u].R) * glm::dvec3(0.0, 0.0, -1.0);
                    std::vector<std::pair<double, std::size_t>> near_reg;
                    for (std::size_t r = 0; r < N; ++r) {
                        if (r == u || !registered[r]) continue;
                        const glm::dvec3 fr = glm::transpose(cams[r].R) * glm::dvec3(0.0, 0.0, -1.0);
                        if (glm::dot(fu, fr) > 0.25) near_reg.emplace_back(glm::length(cams[r].camera_center() - cu), r);
                    }
                    std::sort(near_reg.begin(), near_reg.end());
                    for (std::size_t k = 0; k < std::min<std::size_t>(4, near_reg.size()); ++k) {
                        const std::size_t r = near_reg[k].second;
                        const auto ms = match_image_features(
                            features[u], features[r], project, *photos[u], *photos[r], group_id, true, 0.82, 350);
                        (void)triangulate_matches(u, r, ms, opts.min_triangulation_angle_deg);
                    }
                }

                if (added_this_round == 0) break;
                rescued_total += run_incremental_pass(true);
                run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                      features, registered, locked_cams, gauge_cam,
                                      !used_additive_seed, opts.enable_focal_refinement,
                                      opts.enable_distortion_refinement && registered_count >= 5,
                                      eff_reproj_thresh, opts.min_triangulation_angle_deg, 6,
                                      opts.max_threads, cancel_flag);
            }
            if (rescued_total > 0 && !is_cancelled(cancel_flag)) {
                run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                      features, registered, locked_cams, gauge_cam,
                                      !used_additive_seed, opts.enable_focal_refinement,
                                      opts.enable_distortion_refinement && registered_count >= 5,
                                      eff_reproj_thresh * 0.85, opts.min_triangulation_angle_deg, 8,
                                      opts.max_threads, cancel_flag);
            }
        }

        prune_outliers(tracks, kp_to_track, cams, Ks, features, registered,
                       eff_reproj_thresh, opts.min_triangulation_angle_deg * 0.75);

        if (registered_count < 2) continue;

        // ==================== Observe 1.1: Manual ControlPoint Triangulation, PnP Rescue & BA Anchor ====================
        std::unordered_map<std::string, int> active_pid_to_i;
        if (!project.control_points.empty()) {
            active_pid_to_i.reserve(N);
            for (std::size_t i = 0; i < N; ++i) active_pid_to_i[photos[i]->id] = static_cast<int>(i);
        }
        auto triangulate_island_cps = [&]() -> std::map<std::string, glm::dvec3> {
            std::map<std::string, glm::dvec3> out_cps;
            for (const auto& cp : project.control_points) {
                std::vector<Extrinsics> vcams;
                std::vector<glm::dvec2> vnorms;
                std::vector<std::pair<int, glm::dvec2>> vobs;
                for (const auto& ob : cp.observations) {
                    auto it = active_pid_to_i.find(ob.photo_id);
                    if (it == active_pid_to_i.end()) continue;
                    const std::size_t pi = static_cast<std::size_t>(it->second);
                    if (!registered[pi]) continue;
                    const glm::dvec2 px(static_cast<double>(ob.uv.x) * static_cast<double>(std::max(1, features[pi].orig_width)),
                                        static_cast<double>(ob.uv.y) * static_cast<double>(std::max(1, features[pi].orig_height)));
                    vcams.push_back(cams[pi]);
                    vnorms.push_back(Ks[pi].pixel_to_norm(px));
                    vobs.emplace_back(it->second, px);
                }
                if (vcams.size() < 2) continue;
                glm::dvec3 Xw(0.0);
                if (!triangulate_point_multi_view(vcams, vnorms, Xw) || !is_finite_vec3(Xw)) continue;
                int inl = 0;
                for (const auto& [pi_i, px] : vobs) {
                    const std::size_t pi = static_cast<std::size_t>(pi_i);
                    const glm::dvec3 Xc = cams[pi].world_to_cam(Xw);
                    if (Xc.z < -1e-4 && reprojection_error_px(cams[pi], Ks[pi], Xw, px) <= eff_reproj_thresh * 4.0) {
                        ++inl;
                    }
                }
                if (inl >= 2) {
                    out_cps[cp.id] = Xw;
                }
            }
            return out_cps;
        };

        std::map<std::string, glm::dvec3> island_cps;
        if (!project.control_points.empty() && !is_cancelled(cancel_flag)) {
            std::size_t cp_rescued_cams = 0;
            for (int round = 0; round < 3; ++round) {
                island_cps = triangulate_island_cps();
                if (island_cps.size() < 4) break;
                std::size_t added_r = 0;
                for (std::size_t u = 0; u < N; ++u) {
                    if (registered[u] || global_assigned[u]) continue;
                    std::vector<glm::dvec3> wpts;
                    std::vector<glm::dvec2> opx;
                    std::vector<double> owts;
                    for (const auto& cp : project.control_points) {
                        auto cit = island_cps.find(cp.id);
                        if (cit == island_cps.end()) continue;
                        for (const auto& ob : cp.observations) {
                            if (ob.photo_id == photos[u]->id) {
                                wpts.push_back(cit->second);
                                opx.emplace_back(static_cast<double>(ob.uv.x) * static_cast<double>(std::max(1, features[u].orig_width)),
                                                 static_cast<double>(ob.uv.y) * static_cast<double>(std::max(1, features[u].orig_height)));
                                owts.push_back(std::clamp(ob.weight, 1.0, 10.0));
                                break;
                            }
                        }
                    }
                    if (wpts.size() < 4) continue;
                    PosePriorTerm pterm;
                    const RansacPnpResult pr = estimate_pnp_ransac(
                        wpts, opx, owts, Ks[u], pterm, eff_reproj_thresh * 3.0, 400,
                        static_cast<std::uint32_t>(7717u + u), 4);
                    if (pr.ok && pr.inliers.size() >= 4 && pr.mean_error_px <= eff_reproj_thresh * 3.5) {
                        cams[u] = pr.pose;
                        registered[u] = true;
                        ++registered_count;
                        ++added_r;
                        ++cp_rescued_cams;
                    }
                }
                if (added_r == 0) break;
            }
            island_cps = triangulate_island_cps();
            if (!island_cps.empty()) {
                // Inject manual Tie Points as anchor tracks for a quick final refinement pass
                std::size_t injected = 0;
                for (const auto& cp : project.control_points) {
                    auto cit = island_cps.find(cp.id);
                    if (cit == island_cps.end()) continue;
                    Track3D tr;
                    tr.xyz = cit->second;
                    tr.valid = true;
                    for (const auto& ob : cp.observations) {
                        auto it = active_pid_to_i.find(ob.photo_id);
                        if (it == active_pid_to_i.end()) continue;
                        const std::size_t pi = static_cast<std::size_t>(it->second);
                        if (!registered[pi]) continue;
                        FeatureKeypoint syn;
                        syn.px = {static_cast<double>(ob.uv.x) * static_cast<double>(std::max(1, features[pi].orig_width)),
                                  static_cast<double>(ob.uv.y) * static_cast<double>(std::max(1, features[pi].orig_height))};
                        syn.color_rgb = cp.color;
                        syn.semantic_class = SemanticClass::Static;
                        syn.response = 100.0f;
                        const std::uint32_t kpi = static_cast<std::uint32_t>(features[pi].keypoints.size());
                        features[pi].keypoints.push_back(syn);
                        kp_to_track[pi].push_back(static_cast<int>(tracks.size()));
                        tr.obs.emplace_back(static_cast<int>(pi), kpi);
                    }
                    if (tr.obs.size() >= 2) {
                        tracks.push_back(std::move(tr));
                        ++injected;
                    }
                }
                if (injected > 0 || cp_rescued_cams > 0) {
                    run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                          features, registered, locked_cams, gauge_cam,
                                          !used_additive_seed, opts.enable_focal_refinement,
                                          opts.enable_distortion_refinement && registered_count >= 5,
                                          eff_reproj_thresh * 1.15, opts.min_triangulation_angle_deg * 0.5, 8,
                                          opts.max_threads, cancel_flag);
                    island_cps = triangulate_island_cps();
                    result.logs.push_back("Tie Points manuales integrados en BA (" + std::to_string(injected) +
                                          " puntos, +" + std::to_string(cp_rescued_cams) + " foto(s) rescatada(s) por PnP).");
                }
            }
        }

        // ==================== Alignment, Auto-Merge & Side-by-Side Layout for This Island ====================
        bool merged_into_primary = false;
        if (!used_additive_seed) {
            // Observe 1.1 Priority Merge: If Island 2+ shares >= 3 triangulated manual ControlPoints with Island 1, exact Sim(3) merge!
            if (island_num > 1 && !result.triangulated_control_points.empty() && !island_cps.empty() && !result.islands.empty()) {
                std::vector<glm::dvec3> cp_b, cp_a;
                for (const auto& [cpid, pos_b] : island_cps) {
                    auto ait = result.triangulated_control_points.find(cpid);
                    if (ait != result.triangulated_control_points.end()) {
                        cp_b.push_back(pos_b);
                        cp_a.push_back(ait->second);
                    }
                }
                if (cp_b.size() >= 3) {
                    const Sim3Alignment cp_sim = estimate_sim3_umeyama(cp_b, cp_a);
                    if (cp_sim.ok && std::isfinite(cp_sim.scale) && cp_sim.scale > 1e-4 && cp_sim.scale < 1e4) {
                        apply_sim3_to_reconstruction(cams, tracks, registered, cp_sim.scale, cp_sim.R, cp_sim.t);
                        merged_into_primary = true;
                        result.logs.push_back("Isla secundaria fusionada con Isla 1 por " +
                                              std::to_string(cp_b.size()) + " Tie Points manuales (Sim(3) exacto, escala " +
                                              std::to_string(cp_sim.scale) + ").");
                    }
                }
            }

            // Try automatic 3D-to-3D multi-view RootSIFT Sim(3) RANSAC merge against Island 1 before placing side-by-side!
            if (!merged_into_primary && island_num > 1 && !primary_track_refs.empty() && !result.islands.empty()) {
                std::vector<std::pair<glm::dvec3, glm::dvec3>> corrs_b_to_a;
                std::vector<std::pair<int, std::uint32_t>> corr_obs_b;
                constexpr int kMaxD2 = 365 * 365;
                constexpr double kRat2 = 0.85 * 0.85;
                glm::dvec3 pmin(1e30), pmax(-1e30);
                for (const auto& pr : primary_track_refs) {
                    pmin = glm::min(pmin, pr.xyz);
                    pmax = glm::max(pmax, pr.xyz);
                }
                const double p_ext = std::max(0.1, glm::length(pmax - pmin));
                const double p_dup_r2 = (p_ext * 0.012) * (p_ext * 0.012);

                for (const auto& tr : tracks) {
                    if (!tr.valid || tr.obs.size() < 2 || !is_finite_vec3(tr.xyz)) continue;
                    std::vector<std::pair<int, std::uint32_t>> b_obs;
                    const std::size_t step_b = std::max<std::size_t>(1, tr.obs.size() / 2);
                    for (std::size_t k = 0; k < tr.obs.size() && b_obs.size() < 2; k += step_b) {
                        if (registered[static_cast<std::size_t>(tr.obs[k].first)]) b_obs.push_back(tr.obs[k]);
                    }
                    if (b_obs.empty()) continue;

                    int d1 = 0x3FFFFFFF, d2 = 0x3FFFFFFF;
                    int best_a = -1;
                    glm::dvec3 best_xyz(0.0);
                    for (std::size_t ai = 0; ai < primary_track_refs.size(); ++ai) {
                        int dmin = 0x3FFFFFFF;
                        for (const auto& [pi, kpi] : b_obs) {
                            const auto& db = features[static_cast<std::size_t>(pi)].keypoints[kpi].sift_desc;
                            for (const auto& da : primary_track_refs[ai].descs) {
                                const int d = sift_l2_sq_dist(db, da);
                                if (d < dmin) dmin = d;
                            }
                        }
                        if (dmin < d1) {
                            if (best_a >= 0) {
                                const glm::dvec3 dd = best_xyz - primary_track_refs[ai].xyz;
                                if (glm::dot(dd, dd) > p_dup_r2) d2 = d1;
                            }
                            d1 = dmin;
                            best_a = static_cast<int>(ai);
                            best_xyz = primary_track_refs[ai].xyz;
                        } else if (dmin < d2) {
                            if (best_a >= 0) {
                                const glm::dvec3 dd = primary_track_refs[ai].xyz - best_xyz;
                                if (glm::dot(dd, dd) > p_dup_r2) d2 = dmin;
                            } else {
                                d2 = dmin;
                            }
                        }
                    }
                    if (best_a >= 0 && d1 <= kMaxD2 && static_cast<double>(d1) <= kRat2 * static_cast<double>(d2)) {
                        corrs_b_to_a.emplace_back(tr.xyz, primary_track_refs[static_cast<std::size_t>(best_a)].xyz);
                        corr_obs_b.emplace_back(b_obs[0].first, b_obs[0].second);
                    }
                }

                if (corrs_b_to_a.size() >= 8) {
                    std::uint32_t rng = 0x9E3779B9u ^ static_cast<std::uint32_t>(island_num * 1337u);
                    auto next_idx = [&](std::size_t lim) -> std::size_t {
                        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                        return static_cast<std::size_t>(rng) % lim;
                    };
                    Sim3Alignment best_sim;
                    std::vector<std::size_t> best_inliers;
                    for (int it = 0; it < 500; ++it) {
                        const std::size_t i0 = next_idx(corrs_b_to_a.size());
                        const std::size_t i1 = next_idx(corrs_b_to_a.size());
                        const std::size_t i2 = next_idx(corrs_b_to_a.size());
                        if (i0 == i1 || i1 == i2 || i0 == i2) continue;
                        const std::vector<glm::dvec3> sb = {corrs_b_to_a[i0].first, corrs_b_to_a[i1].first, corrs_b_to_a[i2].first};
                        const std::vector<glm::dvec3> sa = {corrs_b_to_a[i0].second, corrs_b_to_a[i1].second, corrs_b_to_a[i2].second};
                        const Sim3Alignment sim = estimate_sim3_umeyama(sb, sa);
                        if (!sim.ok || !std::isfinite(sim.scale) || sim.scale < 0.05 || sim.scale > 20.0) continue;

                        const glm::dmat3 RT = glm::transpose(sim.R);
                        std::vector<std::size_t> inl;
                        for (std::size_t k = 0; k < corrs_b_to_a.size(); ++k) {
                            const auto [pi, kpi] = corr_obs_b[k];
                            const std::size_t p = static_cast<std::size_t>(pi);
                            Extrinsics cam_a;
                            cam_a.R = cams[p].R * RT;
                            const glm::dvec3 c_a = sim.scale * (sim.R * cams[p].camera_center()) + sim.t;
                            cam_a.t = -(cam_a.R * c_a);
                            const glm::dvec3 Xa = corrs_b_to_a[k].second;
                            const glm::dvec3 Xc = cam_a.world_to_cam(Xa);
                            if (Xc.z >= -1e-4) continue;
                            if (reprojection_error_px(cam_a, Ks[p], Xa, features[p].keypoints[kpi].px) <= 6.5 * res_scale) {
                                inl.push_back(k);
                            }
                        }
                        if (inl.size() > best_inliers.size()) {
                            best_inliers = std::move(inl);
                            best_sim = sim;
                        }
                    }

                    if (best_inliers.size() >= 8) {
                        std::vector<glm::dvec3> sb, sa;
                        sb.reserve(best_inliers.size());
                        sa.reserve(best_inliers.size());
                        for (std::size_t k : best_inliers) {
                            sb.push_back(corrs_b_to_a[k].first);
                            sa.push_back(corrs_b_to_a[k].second);
                        }
                        const Sim3Alignment refined = estimate_sim3_umeyama(sb, sa);
                        const Sim3Alignment& use_sim = (refined.ok && refined.scale >= 0.05 && refined.scale <= 20.0) ? refined : best_sim;
                        apply_sim3_to_reconstruction(cams, tracks, registered, use_sim.scale, use_sim.R, use_sim.t);
                        merged_into_primary = true;
                        result.logs.push_back("Isla secundaria auto-fusionada con Isla 1 por RootSIFT 3D Sim(3) (" +
                                              std::to_string(best_inliers.size()) + " inliers, escala " +
                                              std::to_string(use_sim.scale) + ").");
                    }
                }
            }

            bool aligned_to_priors = merged_into_primary;
            if (!merged_into_primary && island_num == 1) {
                std::vector<glm::dvec3> src_prior_c, dst_prior_c;
                for (std::size_t i = 0; i < N; ++i) {
                    if (!registered[i] || !photos[i]->prior_pose.has_value()) continue;
                    const auto& pr = *photos[i]->prior_pose;
                    if (pr.provenance == Provenance::Manual || pr.provenance == Provenance::AiVerified) {
                        src_prior_c.push_back(cams[i].camera_center());
                        dst_prior_c.push_back(pr.position);
                    }
                }
                if (src_prior_c.size() >= 2) {
                    const Sim3Alignment sim3 = estimate_sim3_umeyama(src_prior_c, dst_prior_c);
                    if (sim3.ok && std::isfinite(sim3.scale) && sim3.scale > 1e-4 && sim3.scale < 1e4) {
                        glm::dvec3 mean_dst{0.0};
                        for (const auto& p : dst_prior_c) mean_dst += p;
                        mean_dst /= static_cast<double>(dst_prior_c.size());
                        double spread_sq = 0.0, err_sq = 0.0;
                        for (std::size_t k = 0; k < src_prior_c.size(); ++k) {
                            const glm::dvec3 pred = sim3.scale * (sim3.R * src_prior_c[k]) + sim3.t;
                            err_sq += glm::dot(pred - dst_prior_c[k], pred - dst_prior_c[k]);
                            spread_sq += glm::dot(dst_prior_c[k] - mean_dst, dst_prior_c[k] - mean_dst);
                        }
                        const double rms = std::sqrt(err_sq / static_cast<double>(src_prior_c.size()));
                        const double spread = std::sqrt(spread_sq / static_cast<double>(src_prior_c.size()));
                        if (spread > 1e-3 && (src_prior_c.size() == 2 || rms < 0.85 * spread)) {
                            apply_sim3_to_reconstruction(cams, tracks, registered, sim3.scale, sim3.R, sim3.t);
                            aligned_to_priors = true;
                            result.used_prior_alignment = true;
                            result.logs.push_back("Isla 1 alineada por Sim(3) con " +
                                                  std::to_string(src_prior_c.size()) + " priors manuales.");
                        }
                    }
                }
            }

            if (!aligned_to_priors) {
                glm::dvec3 sum_up{0.0};
                for (std::size_t i = 0; i < N; ++i) {
                    if (!registered[i]) continue;
                    sum_up += glm::transpose(cams[i].R) * glm::dvec3(0.0, 1.0, 0.0);
                }
                const double sum_up_len = glm::length(sum_up);
                const glm::dvec3 mean_cam_up = (sum_up_len > 1e-8) ? (sum_up / sum_up_len) : glm::dvec3(0.0, 1.0, 0.0);

                // Guided Geometry (v1.0): honor 2D VerticalLine, HorizontalLine & known_length_m constraints
                std::vector<std::pair<glm::dvec3, double>> vert_planes;
                std::vector<std::pair<glm::dvec3, double>> horiz_dirs;
                std::vector<double> metric_scales;

                auto estimate_line_3d = [&](std::size_t cam_idx,
                                            const glm::dvec2& px0,
                                            const glm::dvec2& px1,
                                            glm::dvec3& out_X0,
                                            glm::dvec3& out_X1) -> bool {
                    const double seg_len = glm::length(px1 - px0);
                    if (seg_len < 8.0) return false;
                    const glm::dvec2 seg_v = px1 - px0;
                    const double seg_len2 = glm::dot(seg_v, seg_v);
                    const double r_end2 = std::pow(std::max(28.0, 0.09 * seg_len), 2.0);
                    const double r_seg2 = std::pow(std::max(32.0, 0.11 * seg_len), 2.0);

                    std::vector<double> d0s, d1s, d_segs;
                    const int img_w = std::max(1, features[cam_idx].orig_width);
                    const int img_h = std::max(1, features[cam_idx].orig_height);
                    for (const auto& tr : tracks) {
                        if (!tr.valid || !is_finite_vec3(tr.xyz)) continue;
                        const glm::dvec3 Xc = cams[cam_idx].world_to_cam(tr.xyz);
                        if (!Ks[cam_idx].is_in_fov_cam(Xc, img_w, img_h, 1.05)) continue;
                        const double depth = -Xc.z;
                        if (depth <= 1e-4) continue;
                        const glm::dvec2 p = Ks[cam_idx].project_cam(Xc);
                        const glm::dvec2 dp0 = p - px0;
                        const glm::dvec2 dp1 = p - px1;
                        if (glm::dot(dp0, dp0) <= r_end2) d0s.push_back(depth);
                        if (glm::dot(dp1, dp1) <= r_end2) d1s.push_back(depth);
                        const double t_proj = std::clamp(glm::dot(dp0, seg_v) / seg_len2, 0.0, 1.0);
                        const glm::dvec2 closest = px0 + t_proj * seg_v;
                        const glm::dvec2 ds = p - closest;
                        if (glm::dot(ds, ds) <= r_seg2) d_segs.push_back(depth);
                    }
                    auto median_val = [](std::vector<double>& v) -> double {
                        const std::size_t mid = v.size() / 2;
                        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
                        return v[mid];
                    };
                    double d0 = 0.0, d1 = 0.0;
                    if (!d0s.empty() && !d1s.empty()) {
                        d0 = median_val(d0s);
                        d1 = median_val(d1s);
                    } else if (d_segs.size() >= 2) {
                        d0 = d1 = median_val(d_segs);
                    } else {
                        return false;
                    }
                    const glm::dvec2 n0 = Ks[cam_idx].pixel_to_norm(px0);
                    const glm::dvec2 n1 = Ks[cam_idx].pixel_to_norm(px1);
                    const glm::dmat3 R_c2w = glm::transpose(cams[cam_idx].R);
                    const glm::dvec3 cam_c = cams[cam_idx].camera_center();
                    out_X0 = cam_c + d0 * (R_c2w * glm::dvec3(n0.x, n0.y, -1.0));
                    out_X1 = cam_c + d1 * (R_c2w * glm::dvec3(n1.x, n1.y, -1.0));
                    return std::isfinite(out_X0.x) && std::isfinite(out_X1.x);
                };

                for (std::size_t i = 0; i < N; ++i) {
                    if (!registered[i] || photos[i]->structural_constraints.empty()) continue;
                    const double fw = static_cast<double>(std::max(1, features[i].orig_width));
                    const double fh = static_cast<double>(std::max(1, features[i].orig_height));
                    const glm::dmat3 R_c2w = glm::transpose(cams[i].R);

                    for (const auto& sc : photos[i]->structural_constraints) {
                        if (sc.points_uv.size() < 2) continue;
                        if (sc.kind != StructuralConstraintKind::VerticalLine &&
                            sc.kind != StructuralConstraintKind::HorizontalLine) {
                            continue;
                        }
                        const glm::dvec2 px0(static_cast<double>(sc.points_uv.front().x) * fw,
                                             static_cast<double>(sc.points_uv.front().y) * fh);
                        const glm::dvec2 px1(static_cast<double>(sc.points_uv.back().x) * fw,
                                             static_cast<double>(sc.points_uv.back().y) * fh);
                        if (glm::length(px1 - px0) < 10.0) continue;
                        const double w = std::clamp(sc.confidence, 0.25, 2.0);

                        if (sc.kind == StructuralConstraintKind::VerticalLine) {
                            const glm::dvec2 n0 = Ks[i].pixel_to_norm(px0);
                            const glm::dvec2 n1 = Ks[i].pixel_to_norm(px1);
                            const glm::dvec3 rw0 = glm::normalize(R_c2w * glm::dvec3(n0.x, n0.y, -1.0));
                            const glm::dvec3 rw1 = glm::normalize(R_c2w * glm::dvec3(n1.x, n1.y, -1.0));
                            const glm::dvec3 np = glm::cross(rw0, rw1);
                            const double npl = glm::length(np);
                            if (npl > 1e-6) {
                                vert_planes.emplace_back(np / npl, w);
                            }
                        }

                        if (sc.kind == StructuralConstraintKind::HorizontalLine || sc.known_length_m > 1e-3) {
                            glm::dvec3 X0(0.0), X1(0.0);
                            if (estimate_line_3d(i, px0, px1, X0, X1)) {
                                const double seg3d = glm::length(X1 - X0);
                                if (seg3d > 1e-5) {
                                    if (sc.kind == StructuralConstraintKind::HorizontalLine) {
                                        horiz_dirs.emplace_back((X1 - X0) / seg3d, w);
                                    }
                                    if (sc.known_length_m > 1e-3) {
                                        const double s_ratio = sc.known_length_m / seg3d;
                                        if (std::isfinite(s_ratio) && s_ratio > 1e-4 && s_ratio < 1e4) {
                                            metric_scales.push_back(s_ratio);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                glm::dvec3 target_up = mean_cam_up;
                bool used_guided_up = false;
                if (!vert_planes.empty() || !horiz_dirs.empty()) {
                    // Build 3x3 normal-equation matrix M whose smallest singular vector is the true vertical axis!
                    const double prior_eps = (vert_planes.size() >= 2) ? 0.004 : 0.04;
                    double M[9] = {0.0};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            const double delta = (r == c) ? 1.0 : 0.0;
                            M[r * 3 + c] = prior_eps * (delta - mean_cam_up[r] * mean_cam_up[c]);
                        }
                    }
                    for (const auto& [np, w] : vert_planes) {
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c)
                                M[r * 3 + c] += w * np[r] * np[c];
                    }
                    for (const auto& [hd, w] : horiz_dirs) {
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c)
                                M[r * 3 + c] += (0.45 * w) * hd[r] * hd[c];
                    }
                    const SmallSvd svd = compute_small_svd(M, 3, 3);
                    if (svd.ok && svd.V.size() == 9) {
                        glm::dvec3 cand_up(svd.V[0 * 3 + 2], svd.V[1 * 3 + 2], svd.V[2 * 3 + 2]);
                        const double cl = glm::length(cand_up);
                        if (cl > 1e-6) {
                            cand_up /= cl;
                            if (glm::dot(cand_up, mean_cam_up) < 0.0) cand_up = -cand_up;
                            if (glm::dot(cand_up, mean_cam_up) > 0.35) {
                                target_up = cand_up;
                                used_guided_up = true;
                            }
                        }
                    }
                }

                const glm::dmat3 R_up = rotation_align_up_to_y(target_up);
                apply_sim3_to_reconstruction(cams, tracks, registered, 1.0, R_up, glm::dvec3(0.0));

                // Observe 1.1: Exact metric scale bars between triangulated Tie Points take priority!
                if (!project.distance_constraints.empty() && !project.control_points.empty()) {
                    const auto cur_cps = triangulate_island_cps();
                    std::vector<double> cp_scales;
                    for (const auto& dc : project.distance_constraints) {
                        if (dc.distance_m <= 1e-4) continue;
                        auto ia = cur_cps.find(dc.cp_a_id);
                        auto ib = cur_cps.find(dc.cp_b_id);
                        if (ia == cur_cps.end() || ib == cur_cps.end()) continue;
                        const double d3d = glm::length(ib->second - ia->second);
                        if (d3d > 1e-5) {
                            const double sr = dc.distance_m / d3d;
                            if (std::isfinite(sr) && sr > 1e-4 && sr < 1e4) cp_scales.push_back(sr);
                        }
                    }
                    if (!cp_scales.empty()) {
                        metric_scales = std::move(cp_scales);
                    }
                }

                std::vector<double> xs, ys, zs;
                for (const auto& tr : tracks) {
                    if (!tr.valid || !is_finite_vec3(tr.xyz)) continue;
                    xs.push_back(tr.xyz.x);
                    ys.push_back(tr.xyz.y);
                    zs.push_back(tr.xyz.z);
                }
                glm::dvec3 scene_center{0.0};
                double ground_y = 0.0;
                if (!xs.empty()) {
                    std::sort(xs.begin(), xs.end());
                    std::sort(ys.begin(), ys.end());
                    std::sort(zs.begin(), zs.end());
                    scene_center = {xs[xs.size() / 2], ys[ys.size() / 2], zs[zs.size() / 2]};
                    ground_y = ys[ys.size() / 20];
                } else {
                    for (std::size_t i = 0; i < N; ++i) {
                        if (registered[i]) scene_center += cams[i].camera_center();
                    }
                    scene_center /= static_cast<double>(std::max<std::size_t>(1, registered_count));
                    ground_y = scene_center.y - 1.0;
                }

                double scale = 1.0;
                bool used_metric_scale = false;
                if (!metric_scales.empty()) {
                    const std::size_t mid = metric_scales.size() / 2;
                    std::nth_element(metric_scales.begin(),
                                     metric_scales.begin() + static_cast<std::ptrdiff_t>(mid),
                                     metric_scales.end());
                    scale = metric_scales[mid];
                    used_metric_scale = true;
                } else {
                    std::vector<double> cam_dists;
                    for (std::size_t i = 0; i < N; ++i) {
                        if (!registered[i]) continue;
                        const double d = glm::length(cams[i].camera_center() - scene_center);
                        if (std::isfinite(d) && d > 1e-5) cam_dists.push_back(d);
                    }
                    if (!cam_dists.empty()) {
                        std::nth_element(cam_dists.begin(), cam_dists.begin() + cam_dists.size() / 2, cam_dists.end());
                        const double med_r = cam_dists[cam_dists.size() / 2];
                        if (med_r > 1e-5) scale = 3.0 / med_r;
                    }
                }

                const glm::dvec3 shift(-scene_center.x * scale, -ground_y * scale, -scene_center.z * scale);
                apply_sim3_to_reconstruction(cams, tracks, registered, scale, glm::dmat3(1.0), shift);

                if (used_guided_up || used_metric_scale) {
                    char gbuf[256];
                    std::snprintf(gbuf, sizeof(gbuf),
                                  "Geometria guiada (v1.0): gravedad=%s (%zu V / %zu H), escala metrica=%s (x%.3f).",
                                  used_guided_up ? "OK" : "camara",
                                  vert_planes.size(), horiz_dirs.size(),
                                  used_metric_scale ? "calibrada" : "auto",
                                  scale);
                    result.logs.push_back(gbuf);
                }
            }

            if (!merged_into_primary) {
                // Place Island 2, 3, ... cleanly side-by-side along +X without overlapping previous islands!
                glm::dvec3 ib_min(1e9), ib_max(-1e9);
                for (std::size_t i = 0; i < N; ++i) {
                    if (!registered[i]) continue;
                    ib_min = glm::min(ib_min, cams[i].camera_center());
                    ib_max = glm::max(ib_max, cams[i].camera_center());
                }
                for (const auto& tr : tracks) {
                    if (!tr.valid || !is_finite_vec3(tr.xyz)) continue;
                    if (glm::length(tr.xyz - 0.5 * (ib_min + ib_max)) < 15.0) {
                        ib_min = glm::min(ib_min, tr.xyz);
                        ib_max = glm::max(ib_max, tr.xyz);
                    }
                }
                if (island_num > 1 && std::isfinite(ib_min.x)) {
                    const double shift_x = next_island_x_min - ib_min.x;
                    apply_sim3_to_reconstruction(cams, tracks, registered, 1.0, glm::dmat3(1.0), glm::dvec3(shift_x, 0.0, 0.0));
                    ib_min.x += shift_x;
                    ib_max.x += shift_x;
                }
                if (std::isfinite(ib_max.x)) {
                    next_island_x_min = std::max(next_island_x_min + 2.5, ib_max.x + 2.2);
                }
            }
        }

        // ==================== Emit Island Poses, Focals & Points ====================
        double isl_err_sum = 0.0;
        std::size_t isl_err_cnt = 0;
        std::vector<double> cam_err_sum(N, 0.0);
        std::vector<std::size_t> cam_err_cnt(N, 0);
        for (const auto& tr : tracks) {
            if (!tr.valid) continue;
            for (const auto& [pi, kpi] : tr.obs) {
                const std::size_t p = static_cast<std::size_t>(pi);
                if (!registered[p]) continue;
                const double e = reprojection_error_px(cams[p], Ks[p], tr.xyz, features[p].keypoints[kpi].px);
                if (std::isfinite(e) && e < 1e4) {
                    cam_err_sum[p] += e;
                    cam_err_cnt[p] += 1;
                    isl_err_sum += e;
                    isl_err_cnt += 1;
                }
            }
        }
        global_err_sum += isl_err_sum;
        global_err_cnt += isl_err_cnt;

        const std::string emit_island_id = (merged_into_primary && !result.islands.empty()) ? result.islands[0].id : island_id;
        SfmIsland isl;
        isl.id = emit_island_id;
        isl.accent_color = kIslandPalette[(island_num - 1) % kIslandPalette.size()];
        isl.bbox_min = glm::dvec3(1e9);
        isl.bbox_max = glm::dvec3(-1e9);

        std::vector<glm::dvec3> reg_centers;
        for (std::size_t i = 0; i < N; ++i) {
            if (!registered[i]) continue;
            global_assigned[i] = true;
            const double mean_e = cam_err_cnt[i] > 0 ? (cam_err_sum[i] / static_cast<double>(cam_err_cnt[i])) : 0.0;
            const CameraPose pose = extrinsics_to_camera_pose(cams[i], mean_e, Provenance::Computed);
            result.computed_poses[photos[i]->id] = pose;
            isl.photo_ids.push_back(photos[i]->id);
            reg_centers.push_back(pose.position);
            isl.bbox_min = glm::min(isl.bbox_min, pose.position);
            isl.bbox_max = glm::max(isl.bbox_max, pose.position);

            result.refined_photo_focals_px[photos[i]->id] = Ks[i].fx;
            result.refined_photo_k1[photos[i]->id] = Ks[i].k1;
            result.refined_photo_k2[photos[i]->id] = Ks[i].k2;
            if (island_num == 1 && !photos[i]->camera_profile_id.empty()) {
                const CameraProfile* cp = project.find_camera_profile(photos[i]->camera_profile_id);
                double prof_f = Ks[i].fx;
                if (cp && std::max(cp->ref_width, cp->ref_height) > 0 &&
                    std::max(features[i].orig_width, features[i].orig_height) > 0) {
                    prof_f = Ks[i].fx * (static_cast<double>(std::max(cp->ref_width, cp->ref_height)) /
                                         static_cast<double>(std::max(features[i].orig_width, features[i].orig_height)));
                }
                result.refined_profile_focals_px[photos[i]->camera_profile_id] = prof_f;
                result.refined_profile_k1[photos[i]->camera_profile_id] = Ks[i].k1;
                result.refined_profile_k2[photos[i]->camera_profile_id] = Ks[i].k2;
            }
        }

        glm::dvec3 cam_centroid{0.0};
        for (const auto& c : reg_centers) cam_centroid += c;
        if (!reg_centers.empty()) cam_centroid /= static_cast<double>(reg_centers.size());
        double max_cam_r = 1.0;
        for (const auto& c : reg_centers) max_cam_r = std::max(max_cam_r, glm::length(c - cam_centroid));
        const double max_pt_dist = std::max(25.0, max_cam_r * 14.0);

        std::size_t isl_pts = 0;
        for (const auto& tr : tracks) {
            if (!tr.valid || tr.obs.size() < 2 || !is_finite_vec3(tr.xyz)) continue;
            if (glm::length(tr.xyz - cam_centroid) > max_pt_dist) continue;

            glm::vec3 color_sum{0.0f};
            std::array<int, static_cast<std::size_t>(SemanticClass::Count)> cls_votes{};
            std::unordered_map<std::string, int> inst_votes;
            int valid_obs = 0;

            for (const auto& [pi, kpi] : tr.obs) {
                const std::size_t p = static_cast<std::size_t>(pi);
                if (!registered[p]) continue;
                const auto& kp = features[p].keypoints[kpi];
                if (reprojection_error_px(cams[p], Ks[p], tr.xyz, kp.px) > opts.reproj_thresh_px) continue;
                ++valid_obs;
                color_sum += kp.color_rgb;
                const auto ci = static_cast<std::size_t>(kp.semantic_class);
                if (ci < cls_votes.size()) cls_votes[ci] += 1;
                if (!kp.instance_id.empty()) inst_votes[kp.instance_id] += 1;
            }
            if (valid_obs < 2) continue;

            EnvironmentPoint ep;
            ep.position = tr.xyz;
            ep.color = color_sum / static_cast<float>(valid_obs);
            ep.confidence = std::clamp(static_cast<float>(valid_obs) / 5.0f, 0.35f, 1.0f);
            ep.source_group_id = result.group_id;
            ep.island_id = emit_island_id;

            SemanticClass best_cls = SemanticClass::Static;
            int best_vote = -1;
            for (std::size_t c = 0; c < cls_votes.size(); ++c) {
                if (cls_votes[c] > best_vote) {
                    best_vote = cls_votes[c];
                    best_cls = static_cast<SemanticClass>(c);
                }
            }
            ep.semantic_class = best_cls;

            int best_iv = 0;
            for (const auto& [iid, cnt] : inst_votes) {
                if (cnt > best_iv) {
                    best_iv = cnt;
                    ep.instance_id = iid;
                }
            }
            if (!ep.instance_id.empty()) ep.semantic_class = SemanticClass::Identified;

            isl.bbox_min = glm::min(isl.bbox_min, ep.position);
            isl.bbox_max = glm::max(isl.bbox_max, ep.position);
            result.points.push_back(std::move(ep));
            ++isl_pts;
        }

        isl.point_count = isl_pts;
        isl.mean_reprojection_error_px = isl_err_cnt > 0 ? (isl_err_sum / static_cast<double>(isl_err_cnt)) : 0.0;
        if (merged_into_primary && !result.islands.empty()) {
            auto& p_isl = result.islands[0];
            p_isl.photo_ids.insert(p_isl.photo_ids.end(), isl.photo_ids.begin(), isl.photo_ids.end());
            p_isl.point_count += isl.point_count;
            p_isl.bbox_min = glm::min(p_isl.bbox_min, isl.bbox_min);
            p_isl.bbox_max = glm::max(p_isl.bbox_max, isl.bbox_max);
            p_isl.name = "Isla 1 (" + std::to_string(p_isl.photo_ids.size()) + " fotos)";
        } else {
            isl.name = "Isla " + std::to_string(island_num) + " (" + std::to_string(isl.photo_ids.size()) + " fotos)";
            result.logs.push_back(isl.name + ": " + std::to_string(isl.point_count) + " puntos 3D, error " +
                                  std::to_string(static_cast<int>(std::round(isl.mean_reprojection_error_px * 100.0)) / 100.0) + " px.");
            result.islands.push_back(std::move(isl));
        }

        // Save Island 1 multi-view track descriptors & carry calibrated (f, k1, k2) forward to subsequent islands!
        if (island_num == 1 && primary_track_refs.empty()) {
            primary_track_refs.reserve(tracks.size());
            for (const auto& tr : tracks) {
                if (!tr.valid || tr.obs.size() < 2 || !is_finite_vec3(tr.xyz)) continue;
                PrimaryTrackRef pref;
                pref.xyz = tr.xyz;
                const std::size_t step_a = std::max<std::size_t>(1, tr.obs.size() / 3);
                for (std::size_t k = 0; k < tr.obs.size() && pref.descs.size() < 3; k += step_a) {
                    const auto [pi, kpi] = tr.obs[k];
                    if (registered[static_cast<std::size_t>(pi)]) {
                        pref.descs.push_back(features[static_cast<std::size_t>(pi)].keypoints[kpi].sift_desc);
                    }
                }
                if (!pref.descs.empty()) primary_track_refs.push_back(std::move(pref));
            }
            // Carry Island 1's calibrated shared lens parameters into Ks_init for any secondary islands
            std::unordered_map<std::string, std::array<double, 3>> cal_by_grp;
            for (std::size_t i = 0; i < N; ++i) {
                if (!registered[i]) continue;
                if (cal_by_grp.find(calib_groups[i]) == cal_by_grp.end() && init_focals[i] > 1.0) {
                    cal_by_grp[calib_groups[i]] = {Ks[i].fx / init_focals[i], Ks[i].k1, Ks[i].k2};
                }
            }
            for (std::size_t i = 0; i < N; ++i) {
                if (registered[i]) continue;
                auto it = cal_by_grp.find(calib_groups[i]);
                if (it != cal_by_grp.end()) {
                    Ks_init[i].fx = init_focals[i] * it->second[0];
                    Ks_init[i].fy = init_focals[i] * it->second[0];
                    Ks_init[i].k1 = it->second[1];
                    Ks_init[i].k2 = it->second[2];
                }
            }
            for (const auto& [cpid, fpx] : result.refined_profile_focals_px) {
                const double rk1 = result.refined_profile_k1.count(cpid) ? result.refined_profile_k1[cpid] : 0.0;
                const double rk2 = result.refined_profile_k2.count(cpid) ? result.refined_profile_k2[cpid] : 0.0;
                char ibuf[192];
                std::snprintf(ibuf, sizeof(ibuf),
                              "Auto-calibracion intrinseca [%s]: f=%.1f px, k1=%.4f, k2=%.4f",
                              cpid.c_str(), fpx, rk1, rk2);
                result.logs.push_back(ibuf);
            }
        }
        // Emit final aligned 3D coordinates of triangulated ControlPoints
        if (!project.control_points.empty()) {
            const auto final_cps = triangulate_island_cps();
            for (const auto& [cpid, pos] : final_cps) {
                if (island_num == 1 || merged_into_primary || result.triangulated_control_points.find(cpid) == result.triangulated_control_points.end()) {
                    result.triangulated_control_points[cpid] = pos;
                }
            }
        }
        result.registered_photos = result.computed_poses.size();
    }

    result.registered_photos = result.computed_poses.size();
    result.triangulated_points = result.points.size();
    result.mean_reprojection_error_px = global_err_cnt > 0 ? (global_err_sum / static_cast<double>(global_err_cnt)) : 0.0;
    result.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    result.success = (result.registered_photos >= 2 && result.triangulated_points > 0);

    if (!result.success && result.error.empty()) {
        result.error = "No se pudo reconstruir ninguna isla con suficientes puntos 3D.";
    }

    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "SfM completado: %zu/%zu camaras en %zu isla(s), %zu puntos 3D, error medio %.2f px (%.1fs)",
                  result.registered_photos, result.total_active_photos, result.islands.size(),
                  result.triangulated_points, result.mean_reprojection_error_px, result.elapsed_seconds);
    result.summary = sbuf;
    result.logs.push_back(result.summary);

    report_progress(progress, 1.0f, "Completado", result.summary);
    return result;
}

void apply_sfm_result_to_project(Project& project,
                                 std::string_view group_id,
                                 const SfmResult& result,
                                 bool additive_merge_points) {
    Group* grp = project.find_group(group_id);
    if (!grp) return;

    // Clear stale computed_poses in this group when running full SfM so unregistered photos don't show outdated poses
    if (!result.additive_used) {
        for (const auto& pid : grp->photo_ids) {
            if (result.computed_poses.find(pid) == result.computed_poses.end()) {
                if (Photo* ph = project.find_photo(pid)) {
                    ph->computed_pose.reset();
                }
            }
        }
    }

    for (const auto& [pid, pose] : result.computed_poses) {
        if (Photo* ph = project.find_photo(pid)) {
            CameraPose computed = pose;
            computed.provenance = Provenance::Computed;
            ph->computed_pose = computed;
            ph->integrated_in_model = true;

            auto fit = result.refined_photo_focals_px.find(pid);
            if (fit != result.refined_photo_focals_px.end() && fit->second > 10.0) {
                ph->intrinsics.focal_length_px = fit->second;
                if (ph->height > 0) {
                    ph->intrinsics.fov_y_deg = glm::degrees(2.0 * std::atan(0.5 * static_cast<double>(ph->height) / fit->second));
                }
            }
            if (auto k1it = result.refined_photo_k1.find(pid); k1it != result.refined_photo_k1.end()) {
                ph->intrinsics.k1 = k1it->second;
            }
            if (auto k2it = result.refined_photo_k2.find(pid); k2it != result.refined_photo_k2.end()) {
                ph->intrinsics.k2 = k2it->second;
            }
            project.mark_chunks_dirty_for_photo(group_id, pid);
        }
    }

    for (const auto& [cpid, fpx] : result.refined_profile_focals_px) {
        if (CameraProfile* cp = project.find_camera_profile(cpid)) {
            if (fpx > 10.0) {
                cp->intrinsics.focal_length_px = fpx;
                const double ref_h = cp->ref_height > 0 ? static_cast<double>(cp->ref_height) : 1080.0;
                cp->intrinsics.fov_y_deg = glm::degrees(2.0 * std::atan(0.5 * ref_h / fpx));
                // Keep cp->focal_mm intact as the EXIF lookup key so future imports reuse this calibrated profile!
            }
            if (auto k1it = result.refined_profile_k1.find(cpid); k1it != result.refined_profile_k1.end()) {
                cp->intrinsics.k1 = k1it->second;
            }
            if (auto k2it = result.refined_profile_k2.find(cpid); k2it != result.refined_profile_k2.end()) {
                cp->intrinsics.k2 = k2it->second;
            }
        }
    }

    if (additive_merge_points && result.additive_used && !grp->environment.points.empty()) {
        grp->environment.points.insert(grp->environment.points.end(), result.points.begin(), result.points.end());
    } else {
        grp->environment.points = result.points;
    }
    grp->environment.islands = result.islands;
    for (const auto& [cpid, pos] : result.triangulated_control_points) {
        if (ControlPoint* cp = project.find_control_point(cpid)) {
            cp->world_position = pos;
        }
    }
    project.mark_dependents_dirty(group_id);
}

void transform_sfm_island(Project& project,
                          std::string_view group_id,
                          std::string_view island_id,
                          double scale,
                          const glm::dmat3& R,
                          const glm::dvec3& t) {
    Group* grp = project.find_group(group_id);
    if (!grp || scale <= 1e-6 || !std::isfinite(scale)) return;

    SfmIsland* isl = nullptr;
    for (auto& cand : grp->environment.islands) {
        if (cand.id == island_id) {
            isl = &cand;
            break;
        }
    }
    if (!isl) return;

    const glm::dquat q_sim = glm::normalize(glm::quat_cast(R));
    for (const auto& pid : isl->photo_ids) {
        if (Photo* ph = project.find_photo(pid)) {
            if (ph->computed_pose.has_value()) {
                ph->computed_pose->position = scale * (R * ph->computed_pose->position) + t;
                ph->computed_pose->orientation = glm::normalize(q_sim * ph->computed_pose->orientation);
            }
        }
    }

    for (auto& pt : grp->environment.points) {
        if (pt.island_id == island_id) {
            pt.position = scale * (R * pt.position) + t;
        }
    }

    recompute_island_bounds(project, group_id, island_id);
    project.mark_dependents_dirty(group_id);
}

void recompute_island_bounds(Project& project,
                             std::string_view group_id,
                             std::string_view island_id) {
    Group* grp = project.find_group(group_id);
    if (!grp) return;
    SfmIsland* isl = nullptr;
    for (auto& cand : grp->environment.islands) {
        if (cand.id == island_id) {
            isl = &cand;
            break;
        }
    }
    if (!isl) return;

    glm::dvec3 bmin(1e9), bmax(-1e9);
    bool any = false;
    for (const auto& pid : isl->photo_ids) {
        if (const Photo* ph = project.find_photo(pid)) {
            if (ph->computed_pose.has_value()) {
                bmin = glm::min(bmin, ph->computed_pose->position);
                bmax = glm::max(bmax, ph->computed_pose->position);
                any = true;
            }
        }
    }
    std::size_t pts = 0;
    for (const auto& pt : grp->environment.points) {
        if (pt.island_id == island_id) {
            bmin = glm::min(bmin, pt.position);
            bmax = glm::max(bmax, pt.position);
            ++pts;
            any = true;
        }
    }
    isl->point_count = pts;
    if (any) {
        isl->bbox_min = bmin;
        isl->bbox_max = bmax;
    } else {
        isl->bbox_min = glm::dvec3(0.0);
        isl->bbox_max = glm::dvec3(0.0);
    }
}

bool merge_sfm_islands_in_place(Project& project,
                                std::string_view group_id,
                                std::string_view island_a_id,
                                std::string_view island_b_id) {
    if (island_a_id.empty() || island_b_id.empty() || island_a_id == island_b_id) return false;
    Group* grp = project.find_group(group_id);
    if (!grp) return false;

    int idx_a = -1, idx_b = -1;
    for (std::size_t i = 0; i < grp->environment.islands.size(); ++i) {
        if (grp->environment.islands[i].id == island_a_id) idx_a = static_cast<int>(i);
        if (grp->environment.islands[i].id == island_b_id) idx_b = static_cast<int>(i);
    }
    if (idx_a < 0 || idx_b < 0) return false;

    auto& isl_a = grp->environment.islands[static_cast<std::size_t>(idx_a)];
    const auto isl_b_copy = grp->environment.islands[static_cast<std::size_t>(idx_b)];

    std::unordered_set<std::string> existing(isl_a.photo_ids.begin(), isl_a.photo_ids.end());
    for (const auto& pid : isl_b_copy.photo_ids) {
        if (existing.insert(pid).second) isl_a.photo_ids.push_back(pid);
    }
    for (auto& pt : grp->environment.points) {
        if (pt.island_id == isl_b_copy.id) pt.island_id = isl_a.id;
    }

    const std::string keep_id = isl_a.id;
    grp->environment.islands.erase(grp->environment.islands.begin() + idx_b);

    // Refresh surviving island label & bounds
    for (auto& isl : grp->environment.islands) {
        if (isl.id == keep_id) {
            isl.name = isl.id + " (" + std::to_string(isl.photo_ids.size()) + " fotos)";
            break;
        }
    }
    recompute_island_bounds(project, group_id, keep_id);
    project.mark_dependents_dirty(group_id);
    return true;
}

std::vector<std::string> collect_island_instance_ids(const Project& project,
                                                     std::string_view group_id,
                                                     std::string_view island_id) {
    std::set<std::string> ids;
    const Group* grp = project.find_group(group_id);
    if (!grp) return {};

    const SfmIsland* isl = nullptr;
    for (const auto& cand : grp->environment.islands) {
        if (cand.id == island_id) {
            isl = &cand;
            break;
        }
    }
    if (!isl) return {};

    for (const auto& pt : grp->environment.points) {
        if (pt.island_id == island_id && !pt.instance_id.empty()) {
            ids.insert(pt.instance_id);
        }
    }
    for (const auto& pid : isl->photo_ids) {
        const Photo* ph = project.find_photo(pid);
        if (!ph) continue;
        for (const auto& iid : ph->mask_instance_ids) {
            if (!iid.empty()) ids.insert(iid);
        }
        if (!ph->bitmap_mask.empty()) {
            for (const auto& iid : ph->bitmap_mask.active_instance_ids()) {
                if (!iid.empty()) ids.insert(iid);
            }
        }
        for (const auto& reg : ph->regions) {
            if (!reg.instance_id.empty()) ids.insert(reg.instance_id);
        }
    }
    return std::vector<std::string>(ids.begin(), ids.end());
}

IslandStitchResult stitch_sfm_islands_by_instance_ids(Project& project,
                                                      std::string_view group_id,
                                                      const IslandStitchOptions& opts) {
    IslandStitchResult res;
    Group* grp = project.find_group(group_id);
    if (!grp) {
        res.error = "Grupo no encontrado.";
        return res;
    }
    if (opts.island_a_id.empty() || opts.island_b_id.empty() || opts.island_a_id == opts.island_b_id) {
        res.error = "Selecciona dos islas distintas para unir.";
        return res;
    }

    const SfmIsland* isl_a = nullptr;
    const SfmIsland* isl_b = nullptr;
    for (const auto& cand : grp->environment.islands) {
        if (cand.id == opts.island_a_id) isl_a = &cand;
        if (cand.id == opts.island_b_id) isl_b = &cand;
    }
    if (!isl_a || !isl_b) {
        res.error = "Una de las islas seleccionadas no existe.";
        return res;
    }

    // Determine candidate shared #InstanceIds
    std::vector<std::string> candidate_ids = opts.shared_instance_ids;
    if (candidate_ids.empty()) {
        const auto ids_a = collect_island_instance_ids(project, group_id, opts.island_a_id);
        const auto ids_b = collect_island_instance_ids(project, group_id, opts.island_b_id);
        std::set<std::string> set_b(ids_b.begin(), ids_b.end());
        for (const auto& id : ids_a) {
            if (set_b.count(id)) candidate_ids.push_back(id);
        }
    }

    std::vector<glm::dvec3> pts_a, pts_b;
    for (const auto& iid : candidate_ids) {
        auto ca = estimate_instance_3d_centroid_in_island(project, *grp, *isl_a, iid);
        auto cb = estimate_instance_3d_centroid_in_island(project, *grp, *isl_b, iid);
        if (ca && cb) {
            pts_a.push_back(*ca);
            pts_b.push_back(*cb);
            res.used_instance_ids.push_back(iid);
        }
    }

    res.shared_id_count = pts_a.size();
    if (pts_a.empty()) {
        res.error = "No hay objetos con el mismo #InstanceId marcados en ambas islas. "
                    "Pinta al menos 1 objeto compartido (idealmente 2 o 3, ej. #mesa, #monitor) en fotos de ambas islas.";
        return res;
    }

    double scale = 1.0;
    glm::dmat3 R(1.0);
    glm::dvec3 t(0.0);
    bool do_merge = true;

    if (pts_a.size() >= 3) {
        const Sim3Alignment sim = estimate_sim3_umeyama(pts_b, pts_a);
        if (!sim.ok || sim.scale <= 1e-4 || sim.scale > 1e4) {
            res.error = "Los 3+ objetos compartidos son colineales o degenerados; marca objetos separados en el espacio.";
            return res;
        }
        scale = sim.scale;
        R = sim.R;
        t = sim.t;
        res.method = "sim3_3ids";
        res.summary = "Islas unidas por similitud exacta Sim(3) con " + std::to_string(pts_a.size()) + " #IDs compartidos.";
    } else if (pts_a.size() == 2) {
        // Exact 5-DOF Upright Similarity (+Y gravity axis preserved, locks scale + yaw + 3D position!)
        const glm::dvec3 da = pts_a[1] - pts_a[0];
        const glm::dvec3 db = pts_b[1] - pts_b[0];
        const double la = glm::length(da);
        const double lb = glm::length(db);
        if (la < 1e-4 || lb < 1e-4) {
            res.error = "Los 2 objetos compartidos estan demasiado juntos para calcular escala y giro.";
            return res;
        }
        scale = std::clamp(la / lb, 0.05, 20.0);
        const double horiz_a = std::hypot(da.x, da.z);
        const double horiz_b = std::hypot(db.x, db.z);
        double yaw = 0.0;
        if (horiz_a > 1e-4 && horiz_b > 1e-4) {
            yaw = std::atan2(da.x, da.z) - std::atan2(db.x, db.z);
        }
        R = so3_exp(glm::dvec3(0.0, yaw, 0.0));
        const glm::dvec3 mid_a = 0.5 * (pts_a[0] + pts_a[1]);
        const glm::dvec3 mid_b = 0.5 * (pts_b[0] + pts_b[1]);
        t = mid_a - scale * (R * mid_b);
        res.method = "upright_2ids";
        res.summary = "Islas unidas (posicion + giro horizontal + escala) usando 2 #IDs compartidos.";
    } else {
        // Single shared #InstanceId: snap centroids together cleanly; optionally keep separate for quick Yaw/Scale tweak!
        scale = 1.0;
        R = glm::dmat3(1.0);
        t = pts_a[0] - pts_b[0];
        res.method = "centroid_1id";
        do_merge = !opts.keep_separate_on_single_id;
        res.summary = "Isla B encajada sobre #" + res.used_instance_ids[0] +
                      (do_merge ? " y fusionada." : " (gira/escala la isla con el Gizmo o añade un 2o #ID para auto-girar).");
    }

    transform_sfm_island(project, group_id, opts.island_b_id, scale, R, t);
    if (do_merge) {
        (void)merge_sfm_islands_in_place(project, group_id, opts.island_a_id, opts.island_b_id);
        res.merged = true;
    }

    res.scale = scale;
    res.R = R;
    res.t = t;
    res.success = true;
    res.logs.push_back(res.summary);
    return res;
}

IslandStitchResult auto_stitch_sfm_islands_visual(Project& project,
                                                  std::string_view group_id,
                                                  const std::filesystem::path& project_root,
                                                  std::string_view island_a_id,
                                                  std::string_view island_b_id,
                                                  const std::atomic<bool>* cancel_flag,
                                                  const SfmProgressCallback& progress) {
    IslandStitchResult res;
    Group* grp = project.find_group(group_id);
    if (!grp) {
        res.error = "Grupo no encontrado.";
        return res;
    }
    if (island_a_id.empty() || island_b_id.empty() || island_a_id == island_b_id) {
        res.error = "Selecciona dos islas distintas para auto-unir.";
        return res;
    }

    const SfmIsland* isl_a = nullptr;
    const SfmIsland* isl_b = nullptr;
    for (const auto& cand : grp->environment.islands) {
        if (cand.id == island_a_id) isl_a = &cand;
        if (cand.id == island_b_id) isl_b = &cand;
    }
    if (!isl_a || !isl_b) {
        res.error = "Una de las islas seleccionadas no existe.";
        return res;
    }

    report_progress(progress, 0.05f, "Auto-Unir Visual", "Seleccionando fotos representativas de ambas islas...");

    std::vector<const Photo*> photos_b;
    for (const auto& pid : isl_b->photo_ids) {
        if (const Photo* ph = project.find_photo(pid)) {
            if (!ph->excluded_blurry && ph->computed_pose.has_value() && !ph->file_path.empty()) {
                photos_b.push_back(ph);
            }
        }
    }
    std::vector<const Photo*> all_photos_a;
    for (const auto& pid : isl_a->photo_ids) {
        if (const Photo* ph = project.find_photo(pid)) {
            if (!ph->excluded_blurry && ph->computed_pose.has_value() && !ph->file_path.empty()) {
                all_photos_a.push_back(ph);
            }
        }
    }
    if (photos_b.empty() || all_photos_a.empty()) {
        res.error = "Ambas islas necesitan fotos calculadas legibles para auto-unir visualmente.";
        return res;
    }

    // Evenly subsample Island A up to 24 well-spread photos to keep visual matching fast (~2s)
    std::vector<const Photo*> photos_a;
    const std::size_t max_a = 24;
    if (all_photos_a.size() <= max_a) {
        photos_a = all_photos_a;
    } else {
        const double step = static_cast<double>(all_photos_a.size()) / static_cast<double>(max_a);
        for (std::size_t i = 0; i < max_a; ++i) {
            photos_a.push_back(all_photos_a[static_cast<std::size_t>(static_cast<double>(i) * step)]);
        }
    }

    std::vector<const Photo*> to_extract;
    to_extract.reserve(photos_a.size() + photos_b.size());
    for (const Photo* p : photos_a) to_extract.push_back(p);
    for (const Photo* p : photos_b) to_extract.push_back(p);

    FeatureExtractOptions fopts;
    fopts.max_image_dim = 1024;
    fopts.max_keypoints = 1600;
    std::vector<ImageFeatures> feats(to_extract.size());
    std::atomic<std::size_t> done_cnt{0};
    std::mutex pmtx;

    parallel_for_index(to_extract.size(), 0, cancel_flag, [&](std::size_t i) {
        feats[i] = extract_features_from_file(project, *to_extract[i], group_id, project_root, fopts);
        const std::size_t c = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
        if (progress && (c == to_extract.size() || (c % 2 == 0))) {
            std::lock_guard<std::mutex> lk(pmtx);
            report_progress(progress, 0.05f + 0.45f * static_cast<float>(c) / static_cast<float>(to_extract.size()),
                            "Extrayendo RootSIFT", std::to_string(c) + " / " + std::to_string(to_extract.size()) + " fotos");
        }
    });

    if (is_cancelled(cancel_flag)) {
        res.error = "Auto-unión visual cancelada.";
        return res;
    }

    // Collect existing 3D points for Island A and Island B
    std::vector<glm::dvec3> pts_a_3d, pts_b_3d;
    for (const auto& pt : grp->environment.points) {
        if (pt.island_id == island_a_id) pts_a_3d.push_back(pt.position);
        else if (pt.island_id == island_b_id) pts_b_3d.push_back(pt.position);
    }

    auto associate_3d_descs = [&](std::size_t start_idx,
                                  std::size_t count,
                                  const std::vector<glm::dvec3>& cloud) {
        struct Pt3DDesc {
            std::size_t pt_id = 0;
            glm::dvec3 xyz{0.0};
            std::array<std::uint8_t, 128> desc{};
            std::size_t cam_local = 0;
            std::uint32_t kp_idx = 0;
        };
        std::vector<Pt3DDesc> out;
        // Subsample huge dense clouds to ~8000 points for instant projection
        std::vector<glm::dvec3> sub;
        const std::size_t stride = std::max<std::size_t>(1, cloud.size() / 8000);
        sub.reserve(std::min<std::size_t>(cloud.size(), 8500));
        for (std::size_t i = 0; i < cloud.size(); i += stride) sub.push_back(cloud[i]);

        for (std::size_t ci = 0; ci < count; ++ci) {
            const Photo* ph = to_extract[start_idx + ci];
            const ImageFeatures& ft = feats[start_idx + ci];
            if (ft.keypoints.empty() || !ph->computed_pose.has_value()) continue;
            const Extrinsics ext = camera_pose_to_extrinsics(*ph->computed_pose);
            const IntrinsicsMatrix K = resolve_photo_intrinsics(project, *ph, ft.orig_width, ft.orig_height);

            // Spatial bucket keypoints by 16px cells for fast O(1) projection lookup
            const int cell_sz = 16;
            std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> kp_grid;
            kp_grid.reserve(ft.keypoints.size());
            for (std::uint32_t k = 0; k < static_cast<std::uint32_t>(ft.keypoints.size()); ++k) {
                const int gx = static_cast<int>(ft.keypoints[k].px.x) / cell_sz;
                const int gy = static_cast<int>(ft.keypoints[k].px.y) / cell_sz;
                kp_grid[(static_cast<std::uint64_t>(gx + 4096) << 16) | static_cast<std::uint64_t>(gy + 4096)].push_back(k);
            }

            std::vector<bool> kp_used(ft.keypoints.size(), false);
            for (std::size_t sub_i = 0; sub_i < sub.size(); ++sub_i) {
                const auto& Xw = sub[sub_i];
                const glm::dvec3 Xc = ext.world_to_cam(Xw);
                if (Xc.z >= -1e-3) continue;
                const glm::dvec2 px = K.project_cam(Xc);
                if (px.x < 0.0 || px.y < 0.0 || px.x >= ft.orig_width || px.y >= ft.orig_height) continue;
                const int gx = static_cast<int>(px.x) / cell_sz;
                const int gy = static_cast<int>(px.y) / cell_sz;
                int best_k = -1;
                double best_d2 = 6.0 * 6.0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        auto it = kp_grid.find((static_cast<std::uint64_t>(gx + dx + 4096) << 16) |
                                               static_cast<std::uint64_t>(gy + dy + 4096));
                        if (it == kp_grid.end()) continue;
                        for (std::uint32_t k : it->second) {
                            if (kp_used[k]) continue;
                            const glm::dvec2 dp = ft.keypoints[k].px - px;
                            const double d2 = dp.x * dp.x + dp.y * dp.y;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_k = static_cast<int>(k);
                            }
                        }
                    }
                }
                if (best_k >= 0) {
                    kp_used[static_cast<std::size_t>(best_k)] = true;
                    out.push_back({sub_i, Xw, ft.keypoints[static_cast<std::size_t>(best_k)].sift_desc, ci, static_cast<std::uint32_t>(best_k)});
                }
            }
        }
        return out;
    };

    report_progress(progress, 0.55f, "Auto-Unir Visual", "Asociando rasgos RootSIFT con puntos 3D de Isla A...");
    const auto descs_a = associate_3d_descs(0, photos_a.size(), pts_a_3d);
    if (descs_a.size() < 20) {
        res.error = "Isla A tiene muy pocos puntos 3D proyectados para matching visual; prueba 'Alinear por Forma+Color (ICP 3D)'.";
        return res;
    }

    // Match each Island B photo against pooled Island A 3D descriptors -> PnP RANSAC in Island A's frame!
    report_progress(progress, 0.70f, "Auto-Unir Visual", "Calculando PnP cruzado de Isla B sobre Isla A...");
    struct RegCamB {
        std::size_t local_b = 0;
        Extrinsics pose_in_a;
        Extrinsics pose_in_b;
        std::size_t inliers = 0;
        double mean_inlier_depth_a = 1.0;
    };
    std::vector<RegCamB> reg_b_cams;
    constexpr int kMaxD2 = 365 * 365;
    constexpr double kRat2 = 0.85 * 0.85;

    for (std::size_t bi = 0; bi < photos_b.size(); ++bi) {
        if (is_cancelled(cancel_flag)) {
            res.error = "Auto-unión visual cancelada.";
            return res;
        }
        const Photo* pb = photos_b[bi];
        const ImageFeatures& fb = feats[photos_a.size() + bi];
        if (fb.keypoints.size() < 15) continue;

        std::vector<glm::dvec3> wpts;
        std::vector<glm::dvec2> pxs;
        std::vector<double> wts;
        for (std::size_t ki = 0; ki < fb.keypoints.size(); ++ki) {
            const auto& db = fb.keypoints[ki].sift_desc;
            int d1 = 0x3FFFFFFF, d2 = 0x3FFFFFFF;
            int best_a = -1;
            std::size_t best_pt_id = static_cast<std::size_t>(-1);
            for (std::size_t ai = 0; ai < descs_a.size(); ++ai) {
                const int d = sift_l2_sq_dist(db, descs_a[ai].desc);
                if (d < d1) {
                    if (best_a >= 0 && descs_a[ai].pt_id != best_pt_id) d2 = d1;
                    d1 = d;
                    best_a = static_cast<int>(ai);
                    best_pt_id = descs_a[ai].pt_id;
                } else if (d < d2 && descs_a[ai].pt_id != best_pt_id) {
                    d2 = d;
                }
            }
            if (best_a >= 0 && d1 <= kMaxD2 && static_cast<double>(d1) <= kRat2 * static_cast<double>(d2)) {
                wpts.push_back(descs_a[static_cast<std::size_t>(best_a)].xyz);
                pxs.push_back(fb.keypoints[ki].px);
                wts.push_back(1.0);
            }
        }
        if (wpts.size() < 7) continue;

        const IntrinsicsMatrix Kb = resolve_photo_intrinsics(project, *pb, fb.orig_width, fb.orig_height);
        const double b_res_scale = std::max(1.0, static_cast<double>(std::max(fb.orig_width, fb.orig_height)) / 1280.0);
        const auto pnp = estimate_pnp_ransac(wpts, pxs, wts, Kb, PosePriorTerm{}, 8.0 * b_res_scale, 850, 7771u + static_cast<std::uint32_t>(bi * 97), 7);
        if (pnp.ok && pnp.inliers.size() >= 7 && pnp.mean_error_px <= 7.0 * b_res_scale &&
            is_finite_mat3(pnp.pose.R) && is_finite_vec3(pnp.pose.t)) {
            double depth_sum = 0.0;
            for (std::size_t ii : pnp.inliers) {
                depth_sum += std::max(0.05, -pnp.pose.world_to_cam(wpts[ii]).z);
            }
            reg_b_cams.push_back({
                bi, pnp.pose, camera_pose_to_extrinsics(*pb->computed_pose),
                pnp.inliers.size(), depth_sum / static_cast<double>(pnp.inliers.size())
            });
        }
    }

    if (reg_b_cams.empty()) {
        res.error = "No hubo suficientes puntos RootSIFT compartidos entre Isla B e Isla A (cambio de ángulo fuerte). "
                    "Usa 'Alinear por Forma+Color (ICP 3D)' justo abajo.";
        return res;
    }

    // Estimate Sim(3) mapping Island B -> Island A from the registered cross-island camera poses!
    std::sort(reg_b_cams.begin(), reg_b_cams.end(), [](const RegCamB& x, const RegCamB& y) { return x.inliers > y.inliers; });
    const RegCamB& best = reg_b_cams[0];
    const glm::dmat3 R_rel = glm::transpose(best.pose_in_a.R) * best.pose_in_b.R;

    double scale = 1.0;
    if (reg_b_cams.size() >= 2) {
        std::vector<double> ratios;
        for (std::size_t i = 0; i < reg_b_cams.size(); ++i) {
            for (std::size_t j = i + 1; j < reg_b_cams.size(); ++j) {
                const double da = glm::length(reg_b_cams[i].pose_in_a.camera_center() - reg_b_cams[j].pose_in_a.camera_center());
                const double db = glm::length(reg_b_cams[i].pose_in_b.camera_center() - reg_b_cams[j].pose_in_b.camera_center());
                if (db > 1e-4 && da > 1e-4) ratios.push_back(da / db);
            }
        }
        if (!ratios.empty()) {
            std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
            scale = std::clamp(ratios[ratios.size() / 2], 0.1, 10.0);
        }
    } else if (!pts_b_3d.empty()) {
        std::vector<double> db_vals;
        db_vals.reserve(pts_b_3d.size());
        const glm::dvec3 cb = best.pose_in_b.camera_center();
        for (const auto& p : pts_b_3d) {
            const double d = glm::length(p - cb);
            if (d > 0.05 && d < 50.0) db_vals.push_back(d);
        }
        if (!db_vals.empty()) {
            std::nth_element(db_vals.begin(), db_vals.begin() + db_vals.size() / 2, db_vals.end());
            scale = std::clamp(best.mean_inlier_depth_a / db_vals[db_vals.size() / 2], 0.15, 6.0);
        }
    }

    glm::dvec3 t_sum(0.0);
    for (const auto& rc : reg_b_cams) {
        t_sum += rc.pose_in_a.camera_center() - scale * (R_rel * rc.pose_in_b.camera_center());
    }
    const glm::dvec3 t_rel = t_sum / static_cast<double>(reg_b_cams.size());

    transform_sfm_island(project, group_id, island_b_id, scale, R_rel, t_rel);
    (void)merge_sfm_islands_in_place(project, group_id, island_a_id, island_b_id);

    res.success = true;
    res.merged = true;
    res.method = "visual_rootsift_pnp";
    res.scale = scale;
    res.R = R_rel;
    res.t = t_rel;
    res.summary = "Auto-unión visual RootSIFT completada (" + std::to_string(reg_b_cams.size()) +
                  " cámara(s) enlazadas, " + std::to_string(best.inliers) + " inliers, escala " +
                  std::to_string(static_cast<int>(std::round(scale * 100.0)) / 100.0) + "x).";
    res.logs.push_back(res.summary);
    report_progress(progress, 1.0f, "Auto-Unir Visual completado", res.summary);
    return res;
}

IslandStitchResult align_sfm_islands_icp(Project& project,
                                         std::string_view group_id,
                                         const IslandIcpOptions& opts) {
    IslandStitchResult res;
    Group* grp = project.find_group(group_id);
    if (!grp) {
        res.error = "Grupo no encontrado.";
        return res;
    }
    if (opts.island_a_id.empty() || opts.island_b_id.empty() || opts.island_a_id == opts.island_b_id) {
        res.error = "Selecciona dos islas distintas para alinear por ICP.";
        return res;
    }

    const SfmIsland* isl_a = nullptr;
    const SfmIsland* isl_b = nullptr;
    for (const auto& cand : grp->environment.islands) {
        if (cand.id == opts.island_a_id) isl_a = &cand;
        if (cand.id == opts.island_b_id) isl_b = &cand;
    }
    if (!isl_a || !isl_b) {
        res.error = "Una de las islas seleccionadas no existe.";
        return res;
    }

    struct IcpPt {
        glm::dvec3 p{0.0};
        glm::vec3 c{0.5f};
        glm::vec3 n{0.0f, 1.0f, 0.0f};
        bool has_n = false;
    };

    std::vector<IcpPt> raw_a, raw_b;
    for (const auto& pt : grp->environment.points) {
        if (!is_finite_vec3(pt.position)) continue;
        if (pt.island_id == opts.island_a_id) {
            raw_a.push_back({pt.position, pt.color, pt.normal, pt.has_normal});
        } else if (pt.island_id == opts.island_b_id) {
            raw_b.push_back({pt.position, pt.color, pt.normal, pt.has_normal});
        }
    }
    if (raw_a.size() < 12 || raw_b.size() < 12) {
        res.error = "Ambas islas necesitan al menos 12 puntos 3D para alineación ICP.";
        return res;
    }

    auto subsample = [](const std::vector<IcpPt>& src, std::size_t max_n) {
        if (src.size() <= max_n) return src;
        std::vector<IcpPt> out;
        out.reserve(max_n);
        const double step = static_cast<double>(src.size()) / static_cast<double>(max_n);
        for (std::size_t i = 0; i < max_n; ++i) {
            out.push_back(src[static_cast<std::size_t>(static_cast<double>(i) * step)]);
        }
        return out;
    };

    const std::vector<IcpPt> pts_a = subsample(raw_a, 4200);
    const std::vector<IcpPt> pts_b = subsample(raw_b, 1600);
    const std::vector<IcpPt> pts_b_coarse = subsample(pts_b, 260);

    auto robust_stats = [](const std::vector<IcpPt>& pts, glm::dvec3& center, double& med_r) {
        std::vector<double> xs, ys, zs;
        xs.reserve(pts.size()); ys.reserve(pts.size()); zs.reserve(pts.size());
        for (const auto& q : pts) { xs.push_back(q.p.x); ys.push_back(q.p.y); zs.push_back(q.p.z); }
        const std::size_t m = pts.size() / 2;
        std::nth_element(xs.begin(), xs.begin() + static_cast<std::ptrdiff_t>(m), xs.end());
        std::nth_element(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(m), ys.end());
        std::nth_element(zs.begin(), zs.begin() + static_cast<std::ptrdiff_t>(m), zs.end());
        center = {xs[m], ys[m], zs[m]};
        std::vector<double> rs;
        rs.reserve(pts.size());
        for (const auto& q : pts) rs.push_back(glm::length(q.p - center));
        std::nth_element(rs.begin(), rs.begin() + static_cast<std::ptrdiff_t>(m), rs.end());
        med_r = std::max(0.25, rs[m]);
    };

    glm::dvec3 center_a(0.0), center_b(0.0);
    double rad_a = 1.0, rad_b = 1.0;
    robust_stats(pts_a, center_a, rad_a);
    robust_stats(pts_b, center_b, rad_b);

    // Estimate true physical scale ratio via camera-to-point median depth (works even for partial overlaps!)
    auto median_cam_depth = [&](const SfmIsland& isl, const std::vector<IcpPt>& pts) -> double {
        std::vector<glm::dvec3> cs;
        for (const auto& pid : isl.photo_ids) {
            if (const Photo* ph = project.find_photo(pid)) {
                if (ph->computed_pose.has_value()) cs.push_back(ph->computed_pose->position);
            }
        }
        if (cs.empty()) return 0.0;
        glm::dvec3 cmean(0.0);
        for (const auto& c : cs) cmean += c;
        cmean /= static_cast<double>(cs.size());
        std::vector<double> ds;
        ds.reserve(pts.size());
        for (const auto& q : pts) ds.push_back(glm::length(q.p - cmean));
        std::nth_element(ds.begin(), ds.begin() + static_cast<std::ptrdiff_t>(ds.size() / 2), ds.end());
        return ds[ds.size() / 2];
    };
    const double depth_a = median_cam_depth(*isl_a, pts_a);
    const double depth_b = median_cam_depth(*isl_b, pts_b);
    const double init_scale_ratio = (opts.allow_scale && depth_a > 0.05 && depth_b > 0.05)
        ? std::clamp(depth_a / depth_b, 0.25, 4.0)
        : (opts.allow_scale ? std::clamp(rad_a / rad_b, 0.25, 4.0) : 1.0);

    // Build spatial hash over Island A for fast nearest colored-neighbor queries
    const double cell_sz = std::max(0.05, rad_a * 0.14);
    const double inv_cell = 1.0 / cell_sz;
    auto pack_cell = [](int x, int y, int z) noexcept -> std::uint64_t {
        const std::uint64_t ux = static_cast<std::uint64_t>(x + 524288) & 0xFFFFFULL;
        const std::uint64_t uy = static_cast<std::uint64_t>(y + 524288) & 0xFFFFFULL;
        const std::uint64_t uz = static_cast<std::uint64_t>(z + 524288) & 0xFFFFFULL;
        return (ux << 40) | (uy << 20) | uz;
    };
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> hash_a;
    hash_a.reserve(pts_a.size());
    for (std::size_t i = 0; i < pts_a.size(); ++i) {
        const int gx = static_cast<int>(std::floor(pts_a[i].p.x * inv_cell));
        const int gy = static_cast<int>(std::floor(pts_a[i].p.y * inv_cell));
        const int gz = static_cast<int>(std::floor(pts_a[i].p.z * inv_cell));
        hash_a[pack_cell(gx, gy, gz)].push_back(i);
    }

    const double color_w2 = (0.32 * rad_a) * (0.32 * rad_a);

    auto find_best_match = [&](const glm::dvec3& q,
                               const glm::vec3& qc,
                               const glm::vec3& qn,
                               bool q_has_n,
                               double max_d2,
                               double& out_geom_d2,
                               double& out_score2) -> int {
        const int gx = static_cast<int>(std::floor(q.x * inv_cell));
        const int gy = static_cast<int>(std::floor(q.y * inv_cell));
        const int gz = static_cast<int>(std::floor(q.z * inv_cell));
        int best_i = -1;
        double best_sc = 1e30;
        double best_gd2 = max_d2;
        const int rad_cells = (max_d2 > cell_sz * cell_sz * 3.0) ? 2 : 1;

        for (int dz = -rad_cells; dz <= rad_cells; ++dz) {
            for (int dy = -rad_cells; dy <= rad_cells; ++dy) {
                for (int dx = -rad_cells; dx <= rad_cells; ++dx) {
                    auto it = hash_a.find(pack_cell(gx + dx, gy + dy, gz + dz));
                    if (it == hash_a.end()) continue;
                    for (std::size_t ai : it->second) {
                        const glm::dvec3 dp = pts_a[ai].p - q;
                        const double gd2 = glm::dot(dp, dp);
                        if (gd2 > max_d2) continue;
                        const glm::vec3 dc = pts_a[ai].c - qc;
                        double sc = gd2 + color_w2 * static_cast<double>(glm::dot(dc, dc));
                        if (q_has_n && pts_a[ai].has_n && glm::dot(qn, pts_a[ai].n) < 0.0f) {
                            sc += color_w2 * 0.6;
                        }
                        if (sc < best_sc) {
                            best_sc = sc;
                            best_gd2 = gd2;
                            best_i = static_cast<int>(ai);
                        }
                    }
                }
            }
        }
        out_geom_d2 = best_gd2;
        out_score2 = best_sc;
        return best_i;
    };

    struct SimState {
        double s = 1.0;
        glm::dmat3 R{1.0};
        glm::dvec3 t{0.0};
        double score = 1e30;
    };

    // Truncated robust color+geometry Chamfer score over 100% of Island B:
    // Rewards BOTH tight alignment AND maximum color-consistent overlap (prevents sliding off color seams!)
    auto eval_trimmed_score = [&](const SimState& st, const std::vector<IcpPt>& probe, double max_d) -> double {
        const double max_d2 = max_d * max_d;
        const double cap_sc = max_d2 + color_w2 * 0.5;
        const glm::mat3 Rf(st.R);
        double sum = 0.0;
        for (const auto& pb : probe) {
            const glm::dvec3 q = st.s * (st.R * pb.p) + st.t;
            const glm::vec3 qn = pb.has_n ? (Rf * pb.n) : pb.n;
            double gd2 = 0.0, sc2 = 0.0;
            if (find_best_match(q, pb.c, qn, pb.has_n, max_d2, gd2, sc2) >= 0) {
                sum += std::min(sc2, cap_sc);
            } else {
                sum += cap_sc;
            }
        }
        return probe.empty() ? 1e30 : (sum / static_cast<double>(probe.size()));
    };

    auto run_icp_refine = [&](SimState st, int iters, const std::vector<IcpPt>& cloud_b) -> SimState {
        const double start_d = std::max(0.25, rad_a * 0.65);
        const double end_d = std::max(0.08, rad_a * 0.16);
        for (int it = 0; it < iters; ++it) {
            const double alpha = (iters > 1) ? (static_cast<double>(it) / static_cast<double>(iters - 1)) : 1.0;
            const double max_d = start_d * (1.0 - alpha) + end_d * alpha;
            const double max_d2 = max_d * max_d;
            const glm::mat3 Rf(st.R);

            struct Pair { double sc2; std::size_t bi; std::size_t ai; };
            std::vector<Pair> pairs;
            pairs.reserve(cloud_b.size());
            for (std::size_t bi = 0; bi < cloud_b.size(); ++bi) {
                const auto& pb = cloud_b[bi];
                const glm::dvec3 q = st.s * (st.R * pb.p) + st.t;
                const glm::vec3 qn = pb.has_n ? (Rf * pb.n) : pb.n;
                double gd2 = 0.0, sc2 = 0.0;
                const int ai = find_best_match(q, pb.c, qn, pb.has_n, max_d2, gd2, sc2);
                if (ai >= 0) pairs.push_back({sc2, bi, static_cast<std::size_t>(ai)});
            }
            if (pairs.size() < 8) break;

            // Keep best 95% of in-range pairs so overhangs (> max_d) are ignored while color seams stay locked
            const std::size_t keep = std::max<std::size_t>(8, (pairs.size() * 95) / 100);
            if (keep < pairs.size()) {
                std::nth_element(pairs.begin(), pairs.begin() + static_cast<std::ptrdiff_t>(keep), pairs.end(),
                                 [](const Pair& x, const Pair& y) { return x.sc2 < y.sc2; });
                pairs.resize(keep);
            }

            std::vector<glm::dvec3> sb, sa;
            sb.reserve(pairs.size());
            sa.reserve(pairs.size());
            for (const auto& pr : pairs) {
                sb.push_back(cloud_b[pr.bi].p);
                sa.push_back(pts_a[pr.ai].p);
            }

            const Sim3Alignment sim = estimate_sim3_umeyama(sb, sa);
            if (!sim.ok || !std::isfinite(sim.scale)) break;
            double new_s = opts.allow_scale ? std::clamp(sim.scale, 0.25, 4.0) : 1.0;
            glm::dvec3 new_t = sim.t;
            if (!opts.allow_scale) {
                glm::dvec3 mb(0.0), ma(0.0);
                for (std::size_t k = 0; k < sb.size(); ++k) { mb += sb[k]; ma += sa[k]; }
                mb /= static_cast<double>(sb.size());
                ma /= static_cast<double>(sa.size());
                new_t = ma - sim.R * mb;
            }

            const double step_dt = glm::length(new_t - st.t) + std::abs(new_s - st.s);
            st.s = new_s;
            st.R = sim.R;
            st.t = new_t;
            if (step_dt < 1e-4 && it >= 6) break;
        }
        st.score = eval_trimmed_score(st, cloud_b, std::max(0.12, rad_a * 0.25));
        return st;
    };

    SimState best_st;
    if (opts.use_current_position) {
        best_st = run_icp_refine(SimState{1.0, glm::dmat3(1.0), glm::dvec3(0.0), 1e30},
                                 std::clamp(opts.max_iterations, 6, 50), pts_b);
    } else {
        // Global multi-yaw + 9-anchor (center + 4 cardinal + 4 diagonal) search (gravity-aligned +Y up)
        std::vector<glm::dvec3> anchors = {
            center_a,
            center_a + glm::dvec3( 0.45 * rad_a, 0.0,  0.0),
            center_a + glm::dvec3(-0.45 * rad_a, 0.0,  0.0),
            center_a + glm::dvec3( 0.0,          0.0,  0.45 * rad_a),
            center_a + glm::dvec3( 0.0,          0.0, -0.45 * rad_a),
            center_a + glm::dvec3( 0.42 * rad_a, 0.0,  0.42 * rad_a),
            center_a + glm::dvec3(-0.42 * rad_a, 0.0,  0.42 * rad_a),
            center_a + glm::dvec3( 0.42 * rad_a, 0.0, -0.42 * rad_a),
            center_a + glm::dvec3(-0.42 * rad_a, 0.0, -0.42 * rad_a)
        };
        std::vector<SimState> cands;
        cands.reserve(112);
        const double eval_d = std::max(0.25, rad_a * 0.55);

        // Candidate 0: current position as-is
        {
            SimState cur{1.0, glm::dmat3(1.0), glm::dvec3(0.0), 1e30};
            cur.score = eval_trimmed_score(cur, pts_b_coarse, eval_d);
            cands.push_back(cur);
        }
        for (const auto& anc : anchors) {
            for (int yi = 0; yi < 12; ++yi) {
                const double yaw = glm::radians(static_cast<double>(yi) * 30.0);
                const glm::dmat3 Ry = so3_exp(glm::dvec3(0.0, yaw, 0.0));
                SimState cand;
                cand.s = init_scale_ratio;
                cand.R = Ry;
                cand.t = anc - cand.s * (Ry * center_b);
                cand.score = eval_trimmed_score(cand, pts_b_coarse, eval_d);
                cands.push_back(cand);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const SimState& x, const SimState& y) { return x.score < y.score; });

        // Refine top 5 distinct candidates and pick global winner!
        best_st.score = 1e30;
        const std::size_t top_k = std::min<std::size_t>(5, cands.size());
        for (std::size_t k = 0; k < top_k; ++k) {
            SimState ref = run_icp_refine(cands[k], 12, pts_b_coarse);
            if (ref.score < best_st.score) best_st = ref;
        }
        best_st = run_icp_refine(best_st, std::clamp(opts.max_iterations, 10, 50), pts_b);
    }

    if (!std::isfinite(best_st.s) || !is_finite_mat3(best_st.R) || !is_finite_vec3(best_st.t)) {
        res.error = "No se pudo converger la alineación ICP entre las islas.";
        return res;
    }

    transform_sfm_island(project, group_id, opts.island_b_id, best_st.s, best_st.R, best_st.t);
    if (opts.merge_after) {
        (void)merge_sfm_islands_in_place(project, group_id, opts.island_a_id, opts.island_b_id);
        res.merged = true;
    }

    const double rms_est = std::sqrt(std::max(0.0, best_st.score));
    res.success = true;
    res.method = opts.use_current_position ? "colored_icp_local" : "colored_icp_global";
    res.scale = best_st.s;
    res.R = best_st.R;
    res.t = best_st.t;
    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "ICP 3D (Forma+Color) %s: escala %.2fx, ajuste %.3fm%s.",
                  opts.use_current_position ? "fino" : "global",
                  best_st.s, rms_est,
                  res.merged ? " — islas fusionadas (pulsa 'Malla 3D' para unir la superficie)" : "");
    res.summary = sbuf;
    res.logs.push_back(res.summary);
    return res;
}

namespace {

// Helper: triangulates a single ControlPoint using only photos belonging to `allowed_photos` (or all group photos if empty).
std::optional<glm::dvec3> triangulate_cp_in_photo_set(
    const Project& project,
    const ControlPoint& cp,
    const std::unordered_set<std::string>& allowed_photos,
    double max_reproj_px = 18.0) {
    std::vector<Extrinsics> vcams;
    std::vector<IntrinsicsMatrix> vKs;
    std::vector<glm::dvec2> vnorms;
    std::vector<glm::dvec2> vpxs;

    for (const auto& ob : cp.observations) {
        if (!allowed_photos.empty() && !allowed_photos.count(ob.photo_id)) continue;
        const Photo* ph = project.find_photo(ob.photo_id);
        if (!ph || !ph->computed_pose.has_value() || ph->width <= 0 || ph->height <= 0) continue;
        const Extrinsics ext = camera_pose_to_extrinsics(*ph->computed_pose);
        const IntrinsicsMatrix K = resolve_photo_intrinsics(project, *ph, ph->width, ph->height);
        const glm::dvec2 px(static_cast<double>(ob.uv.x) * static_cast<double>(ph->width),
                            static_cast<double>(ob.uv.y) * static_cast<double>(ph->height));
        vcams.push_back(ext);
        vKs.push_back(K);
        vnorms.push_back(K.pixel_to_norm(px));
        vpxs.push_back(px);
    }
    if (vcams.size() < 2) return std::nullopt;
    glm::dvec3 Xw(0.0);
    if (!triangulate_point_multi_view(vcams, vnorms, Xw) || !is_finite_vec3(Xw)) return std::nullopt;

    int good = 0;
    for (std::size_t i = 0; i < vcams.size(); ++i) {
        const glm::dvec3 Xc = vcams[i].world_to_cam(Xw);
        if (Xc.z < -1e-4 && reprojection_error_px(vcams[i], vKs[i], Xw, vpxs[i]) <= max_reproj_px) {
            ++good;
        }
    }
    if (good < 2) return std::nullopt;
    return Xw;
}

} // namespace

std::size_t triangulate_project_control_points(Project& project,
                                               std::string_view group_id,
                                               std::string_view island_id) {
    const Group* grp = project.find_group(group_id);
    if (!grp) return 0;

    std::unordered_set<std::string> allowed;
    if (!island_id.empty()) {
        for (const auto& isl : grp->environment.islands) {
            if (isl.id == island_id) {
                allowed.insert(isl.photo_ids.begin(), isl.photo_ids.end());
                break;
            }
        }
    } else {
        allowed.insert(grp->photo_ids.begin(), grp->photo_ids.end());
    }
    if (allowed.empty()) return 0;

    std::size_t count = 0;
    for (auto& cp : project.control_points) {
        if (auto pos = triangulate_cp_in_photo_set(project, cp, allowed)) {
            cp.world_position = *pos;
            ++count;
        }
    }
    return count;
}

IslandStitchResult stitch_sfm_islands_by_control_points(Project& project,
                                                        std::string_view group_id,
                                                        std::string_view island_a_id,
                                                        std::string_view island_b_id,
                                                        bool merge_after) {
    IslandStitchResult res;
    Group* grp = project.find_group(group_id);
    if (!grp || island_a_id == island_b_id) {
        res.error = "Selecciona dos islas distintas para unir por Tie Points.";
        return res;
    }

    const SfmIsland* isl_a = nullptr;
    const SfmIsland* isl_b = nullptr;
    for (const auto& isl : grp->environment.islands) {
        if (isl.id == island_a_id) isl_a = &isl;
        if (isl.id == island_b_id) isl_b = &isl;
    }
    if (!isl_a || !isl_b) {
        res.error = "No se encontraron las islas seleccionadas.";
        return res;
    }

    std::unordered_set<std::string> set_a(isl_a->photo_ids.begin(), isl_a->photo_ids.end());
    std::unordered_set<std::string> set_b(isl_b->photo_ids.begin(), isl_b->photo_ids.end());

    std::map<std::string, glm::dvec3> cps_a, cps_b;
    std::vector<glm::dvec3> pts_b, pts_a;
    for (const auto& cp : project.control_points) {
        auto pa = triangulate_cp_in_photo_set(project, cp, set_a);
        if (pa) cps_a[cp.id] = *pa;
        auto pb = triangulate_cp_in_photo_set(project, cp, set_b);
        if (pb) cps_b[cp.id] = *pb;
        if (pa && pb) {
            pts_a.push_back(*pa);
            pts_b.push_back(*pb);
            res.used_instance_ids.push_back(cp.id);
        }
    }
    res.shared_id_count = pts_a.size();

    double scale = 1.0;
    glm::dmat3 R(1.0);
    glm::dvec3 t(0.0);
    bool solved = false;

    if (pts_a.size() >= 3) {
        const Sim3Alignment sim = estimate_sim3_umeyama(pts_b, pts_a);
        if (sim.ok && std::isfinite(sim.scale) && sim.scale > 1e-4 && sim.scale < 1e4) {
            scale = sim.scale;
            R = sim.R;
            t = sim.t;
            res.method = "tie_points_sim3";
            solved = true;
        }
    } else if (pts_a.size() == 2) {
        // Upright 2-point similarity (scale + Y-axis yaw + translation)
        const glm::dvec3 da = pts_a[1] - pts_a[0];
        const glm::dvec3 db = pts_b[1] - pts_b[0];
        const double la = glm::length(da);
        const double lb = glm::length(db);
        if (la > 1e-5 && lb > 1e-5) {
            scale = la / lb;
            const double ang_a = std::atan2(da.z, da.x);
            const double ang_b = std::atan2(db.z, db.x);
            // Rotate around +Y so db aligns horizontally with da (note +Y CCW maps (x,z) -> (x cos + z sin, -x sin + z cos))
            const double yaw = -(ang_a - ang_b);
            R = so3_exp(glm::dvec3(0.0, yaw, 0.0));
            const glm::dvec3 mid_a = 0.5 * (pts_a[0] + pts_a[1]);
            const glm::dvec3 mid_b = 0.5 * (pts_b[0] + pts_b[1]);
            t = mid_a - scale * (R * mid_b);
            res.method = "tie_points_2pts";
            solved = true;
        }
    }

    // Fallback superpower: if Island B has >= 4 observations of Island-A triangulated Tie Points on a single photo,
    // solve PnP directly for that photo into Island A's frame and align Island B!
    if (!solved && cps_a.size() >= 4) {
        struct CamMatch {
            std::string photo_id;
            Extrinsics pose_in_a;
            Extrinsics pose_in_b;
            std::size_t inliers = 0;
        };
        std::vector<CamMatch> pnp_matches;
        for (const auto& pid : isl_b->photo_ids) {
            const Photo* ph = project.find_photo(pid);
            if (!ph || !ph->computed_pose.has_value() || ph->width <= 0 || ph->height <= 0) continue;
            std::vector<glm::dvec3> wpts;
            std::vector<glm::dvec2> opx;
            std::vector<double> owts;
            for (const auto& cp : project.control_points) {
                auto ait = cps_a.find(cp.id);
                if (ait == cps_a.end()) continue;
                for (const auto& ob : cp.observations) {
                    if (ob.photo_id == pid) {
                        wpts.push_back(ait->second);
                        opx.emplace_back(static_cast<double>(ob.uv.x) * static_cast<double>(ph->width),
                                         static_cast<double>(ob.uv.y) * static_cast<double>(ph->height));
                        owts.push_back(std::clamp(ob.weight, 1.0, 10.0));
                        break;
                    }
                }
            }
            if (wpts.size() < 4) continue;
            const IntrinsicsMatrix K = resolve_photo_intrinsics(project, *ph, ph->width, ph->height);
            const RansacPnpResult pr = estimate_pnp_ransac(wpts, opx, owts, K, {}, 14.0, 400, 9911u, 4);
            if (pr.ok && pr.inliers.size() >= 4) {
                pnp_matches.push_back({pid, pr.pose, camera_pose_to_extrinsics(*ph->computed_pose), pr.inliers.size()});
            }
        }
        if (pnp_matches.size() >= 2) {
            std::vector<glm::dvec3> cb, ca;
            for (const auto& m : pnp_matches) {
                cb.push_back(m.pose_in_b.camera_center());
                ca.push_back(m.pose_in_a.camera_center());
            }
            const double lb = glm::length(cb[1] - cb[0]);
            const double la = glm::length(ca[1] - ca[0]);
            if (lb > 1e-5 && la > 1e-5) {
                scale = la / lb;
                R = glm::transpose(pnp_matches[0].pose_in_a.R) * pnp_matches[0].pose_in_b.R;
                t = pnp_matches[0].pose_in_a.camera_center() - scale * (R * pnp_matches[0].pose_in_b.camera_center());
                res.method = "tie_points_pnp_multi";
                solved = true;
            }
        } else if (pnp_matches.size() == 1) {
            // Single photo in Island B has >= 4 Tie Points in Island A -> exact rotation + depth-ratio scale!
            const auto& m = pnp_matches[0];
            R = glm::transpose(m.pose_in_a.R) * m.pose_in_b.R;
            // Estimate scale ratio from camera-to-point cloud distance if available
            const double da = glm::length(cps_a.begin()->second - m.pose_in_a.camera_center());
            double db = da;
            const glm::dvec3 bc = m.pose_in_b.camera_center();
            std::vector<double> bds;
            for (const auto& pt : grp->environment.points) {
                if (pt.island_id == island_b_id) bds.push_back(glm::length(pt.position - bc));
            }
            if (!bds.empty()) {
                std::nth_element(bds.begin(), bds.begin() + static_cast<std::ptrdiff_t>(bds.size() / 2), bds.end());
                if (bds[bds.size() / 2] > 1e-4) db = bds[bds.size() / 2];
            }
            scale = std::clamp(da / std::max(1e-4, db), 0.1, 10.0);
            t = m.pose_in_a.camera_center() - scale * (R * bc);
            res.method = "tie_points_pnp_single";
            solved = true;
        }
    }

    if (!solved && pts_a.size() == 1) {
        t = pts_a[0] - pts_b[0];
        res.method = "tie_points_1pt_snap";
        solved = true;
    }

    if (!solved) {
        res.error = "Marca al menos 3 Tie Points (TP) en >=2 fotos de cada isla (o 4 TP en 2 fotos de Isla A y 1 foto de Isla B).";
        return res;
    }

    transform_sfm_island(project, group_id, island_b_id, scale, R, t);
    if (merge_after && res.method != "tie_points_1pt_snap") {
        (void)merge_sfm_islands_in_place(project, group_id, island_a_id, island_b_id);
        res.merged = true;
    }
    (void)triangulate_project_control_points(project, group_id);

    res.success = true;
    res.scale = scale;
    res.R = R;
    res.t = t;
    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "Islas alineadas por Tie Points (%s, escala %.2fx)%s.",
                  res.method.c_str(), scale,
                  res.merged ? " y fusionadas en Isla A" : " (ajusta giro con Gizmo si hace falta)");
    res.summary = sbuf;
    res.logs.push_back(res.summary);
    return res;
}

PhotoRescueResult rescue_photo_by_control_points(Project& project,
                                                 std::string_view group_id,
                                                 std::string_view photo_id) {
    PhotoRescueResult res;
    Group* grp = project.find_group(group_id);
    Photo* ph = project.find_photo(photo_id);
    if (!grp || !ph || ph->width <= 0 || ph->height <= 0) {
        res.error = "Grupo o foto no válidos para rescatar por Tie Points.";
        return res;
    }

    (void)triangulate_project_control_points(project, group_id);

    std::vector<glm::dvec3> wpts;
    std::vector<glm::dvec2> opx;
    std::vector<double> owts;
    for (const auto& cp : project.control_points) {
        if (!cp.world_position.has_value() || !is_finite_vec3(*cp.world_position)) continue;
        for (const auto& ob : cp.observations) {
            if (ob.photo_id == photo_id) {
                wpts.push_back(*cp.world_position);
                opx.emplace_back(static_cast<double>(ob.uv.x) * static_cast<double>(ph->width),
                                 static_cast<double>(ob.uv.y) * static_cast<double>(ph->height));
                owts.push_back(std::clamp(ob.weight, 1.0, 10.0));
                break;
            }
        }
    }
    if (wpts.size() < 4) {
        res.error = "Se necesitan al menos 4 Tie Points triangulados en esta foto (tienes " +
                    std::to_string(wpts.size()) + "). Márcalos en al menos 2 fotos ya colocadas y en esta foto.";
        return res;
    }

    const IntrinsicsMatrix K = resolve_photo_intrinsics(project, *ph, ph->width, ph->height);
    const RansacPnpResult pr = estimate_pnp_ransac(wpts, opx, owts, K, {}, 18.0, 500, 31415u, 4);
    if (!pr.ok || pr.inliers.size() < 4) {
        res.error = "PnP no pudo encajar la foto con los Tie Points marcados (verifica que correspondan al mismo punto exacto).";
        return res;
    }

    ph->computed_pose = extrinsics_to_camera_pose(pr.pose, pr.mean_error_px, Provenance::Computed);
    ph->integrated_in_model = true;

    // Attach rescued photo to primary island if not already listed
    if (!grp->environment.islands.empty()) {
        bool listed = false;
        for (const auto& isl : grp->environment.islands) {
            if (std::find(isl.photo_ids.begin(), isl.photo_ids.end(), std::string(photo_id)) != isl.photo_ids.end()) {
                listed = true;
                break;
            }
        }
        if (!listed) {
            grp->environment.islands[0].photo_ids.push_back(std::string(photo_id));
            recompute_island_bounds(project, group_id, grp->environment.islands[0].id);
        }
    }
    project.mark_dependents_dirty(group_id);

    res.success = true;
    res.mean_reproj_error_px = pr.mean_error_px;
    res.used_tie_points = pr.inliers.size();
    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "Foto '%s' colocada por PnP con %zu Tie Points (error %.2f px).",
                  ph->name.c_str(), res.used_tie_points, res.mean_reproj_error_px);
    res.summary = sbuf;
    return res;
}

bool apply_control_point_metric_scale(Project& project,
                                      std::string_view group_id,
                                      std::string* summary_out) {
    Group* grp = project.find_group(group_id);
    if (!grp || project.distance_constraints.empty()) {
        if (summary_out) *summary_out = "Define al menos una distancia métrica entre 2 Tie Points triangulados.";
        return false;
    }
    (void)triangulate_project_control_points(project, group_id);

    std::vector<double> ratios;
    for (const auto& dc : project.distance_constraints) {
        if (dc.distance_m <= 1e-4) continue;
        const ControlPoint* a = project.find_control_point(dc.cp_a_id);
        const ControlPoint* b = project.find_control_point(dc.cp_b_id);
        if (!a || !b || !a->world_position.has_value() || !b->world_position.has_value()) continue;
        const double d3d = glm::length(*b->world_position - *a->world_position);
        if (d3d > 1e-5) {
            const double r = dc.distance_m / d3d;
            if (std::isfinite(r) && r > 1e-4 && r < 1e4) ratios.push_back(r);
        }
    }
    if (ratios.empty()) {
        if (summary_out) *summary_out = "Ninguna barra de escala tiene ambos Tie Points triangulados en 3D.";
        return false;
    }
    const std::size_t mid = ratios.size() / 2;
    std::nth_element(ratios.begin(), ratios.begin() + static_cast<std::ptrdiff_t>(mid), ratios.end());
    const double s = ratios[mid];

    // Rescale cameras, points, meshes, and control points uniformly around origin
    for (const auto& pid : grp->photo_ids) {
        if (Photo* ph = project.find_photo(pid)) {
            if (ph->computed_pose.has_value()) ph->computed_pose->position *= s;
        }
    }
    for (auto& pt : grp->environment.points) {
        pt.position *= s;
    }
    for (auto& m : grp->models) {
        for (auto& v : m.preview.vertices) v *= static_cast<float>(s);
    }
    for (auto& isl : grp->environment.islands) {
        recompute_island_bounds(project, group_id, isl.id);
    }
    for (auto& cp : project.control_points) {
        if (cp.world_position.has_value()) *cp.world_position *= s;
    }
    project.mark_dependents_dirty(group_id);

    if (summary_out) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "Escala métrica exacta aplicada (factor %.4fx desde %zu medida(s)).",
                      s, ratios.size());
        *summary_out = buf;
    }
    return true;
}

} // namespace observe::sfm
