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
#include <utility>

namespace observe::sfm {

namespace {

using namespace observe::core;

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
    int t = requested > 0 ? requested : std::clamp(hw, 1, 8);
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
    // (photo_idx, kp_idx)
    std::vector<std::pair<int, std::uint32_t>> obs;

    bool has_photo(int photo_idx) const noexcept {
        for (const auto& [pi, _] : obs) {
            if (pi == photo_idx) return true;
        }
        return false;
    }
};

// Exact 3x3 linear solve for 3D point LM step: A * x = b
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

// Analytical 3-DOF Levenberg-Marquardt refinement of a single 3D track point with Huber robust loss.
void refine_track_point_lm(Track3D& track,
                           const std::vector<Extrinsics>& cams,
                           const std::vector<IntrinsicsMatrix>& Ks,
                           const std::vector<ImageFeatures>& features,
                           const std::vector<bool>& registered,
                           int max_iters = 6) {
    if (!track.valid || track.obs.size() < 2) return;

    constexpr double kHuberDelta = 2.0;
    auto eval_cost = [&](const glm::dvec3& X) -> double {
        double cost = 0.0;
        for (const auto& [pi, kpi] : track.obs) {
            if (!registered[static_cast<std::size_t>(pi)]) continue;
            const glm::dvec3 Xc = cams[static_cast<std::size_t>(pi)].world_to_cam(X);
            if (Xc.z >= -1e-5) return 1e18;
            const glm::dvec2 pred = Ks[static_cast<std::size_t>(pi)].project_cam(Xc);
            const glm::dvec2 r = pred - features[static_cast<std::size_t>(pi)].keypoints[kpi].px;
            const double e = glm::length(r);
            if (e <= kHuberDelta) {
                cost += 0.5 * e * e;
            } else {
                cost += kHuberDelta * (e - 0.5 * kHuberDelta);
            }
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

            const double d = -Xc.z;
            const double inv_d = 1.0 / d;
            const double inv_d2 = inv_d * inv_d;

            const glm::dvec2 pred = K.project_cam(Xc);
            const glm::dvec2 obs = features[p].keypoints[kpi].px;
            const double ru = pred.x - obs.x;
            const double rv = pred.y - obs.y;
            const double e = std::sqrt(ru * ru + rv * rv);
            const double w = (e > kHuberDelta && e > 1e-9) ? (kHuberDelta / e) : 1.0;

            // d(u,v)/dXc for Observe (-Z forward, +Y up):
            // u = cx + fx * Xc.x / (-Xc.z) -> du/dXc = [fx/d, 0, fx*Xc.x/d^2]
            // v = cy - fy * Xc.y / (-Xc.z) -> dv/dXc = [0, -fy/d, -fy*Xc.y/d^2]
            const double dux = K.fx * inv_d;
            const double duz = K.fx * Xc.x * inv_d2;
            const double dvy = -K.fy * inv_d;
            const double dvz = -K.fy * Xc.y * inv_d2;

            // Chain rule with cam.R (glm is column-major: R[col][row])
            double Ju[3], Jv[3];
            for (int c = 0; c < 3; ++c) {
                Ju[c] = dux * cam.R[c][0] + duz * cam.R[c][2];
                Jv[c] = dvy * cam.R[c][1] + dvz * cam.R[c][2];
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
            for (int b = 0; b < 3; ++b) {
                Hd[a][b] = H[a][b];
            }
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
            for (const auto& [pi, kpi] : tr.obs) {
                kp_to_track[static_cast<std::size_t>(pi)][kpi] = -1;
            }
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
            for (const auto& [pi, kpi] : tr.obs) {
                kp_to_track[static_cast<std::size_t>(pi)][kpi] = -1;
            }
            tr.obs.clear();
            tr.valid = false;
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

    // Build calibration groups for shared focal refinement
    std::map<std::string, std::vector<std::size_t>> focal_buckets;
    if (refine_focal && reg_cam_indices.size() >= 4) {
        for (std::size_t ci : reg_cam_indices) {
            focal_buckets[calib_groups[ci]].push_back(ci);
        }
    }

    for (int iter = 0; iter < iterations; ++iter) {
        if (is_cancelled(cancel_flag)) return;

        // 1. Optimize each unlocked registered camera pose in parallel
        // Build per-camera track observations once per iteration
        std::vector<std::vector<std::pair<std::size_t, std::uint32_t>>> cam_obs(N);
        for (std::size_t tid = 0; tid < tracks.size(); ++tid) {
            if (!tracks[tid].valid) continue;
            for (const auto& [pi, kpi] : tracks[tid].obs) {
                const std::size_t p = static_cast<std::size_t>(pi);
                if (registered[p]) {
                    cam_obs[p].emplace_back(tid, kpi);
                }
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

        // 2. Optimize all valid 3D track points in parallel
        parallel_for_index(tracks.size(), max_threads, cancel_flag, [&](std::size_t tid) {
            if (tracks[tid].valid) {
                refine_track_point_lm(tracks[tid], cams, Ks, features, registered, 5);
            }
        });

        // 3. Stabilize global scale gauge (keep median camera distance from gauge_cam == 1.0)
        if (normalize_scale && gauge_cam >= 0 && static_cast<std::size_t>(gauge_cam) < N && registered[static_cast<std::size_t>(gauge_cam)]) {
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
                        if (tr.valid) {
                            tr.xyz = c0 + (tr.xyz - c0) * s;
                        }
                    }
                }
            }
        }

        // 4. Shared focal length self-calibration (Rule R-10) after initial pose convergence
        if (refine_focal && iter >= 2 && (iter % 2 == 0) && reg_cam_indices.size() >= 4) {
            constexpr double kHuberDelta = 2.0;
            for (const auto& [bucket_key, cam_list] : focal_buckets) {
                (void)bucket_key;
                if (cam_list.size() < 3) continue;

                auto bucket_cost = [&](double scale_mul) -> double {
                    double cost = 0.0;
                    for (std::size_t ci : cam_list) {
                        IntrinsicsMatrix Kt = Ks[ci];
                        Kt.fx *= scale_mul;
                        Kt.fy *= scale_mul;
                        for (const auto& [tid, kpi] : cam_obs[ci]) {
                            const glm::dvec3 Xc = cams[ci].world_to_cam(tracks[tid].xyz);
                            if (Xc.z >= -1e-5) return 1e18;
                            const glm::dvec2 r = Kt.project_cam(Xc) - features[ci].keypoints[kpi].px;
                            const double e = glm::length(r);
                            cost += (e <= kHuberDelta) ? (0.5 * e * e) : (kHuberDelta * (e - 0.5 * kHuberDelta));
                        }
                    }
                    // Gentle quadratic prior toward initial focal length (prevents drift on near-planar scenes)
                    const double ratio = (Ks[cam_list[0]].fx * scale_mul) / std::max(1.0, init_focals[cam_list[0]]);
                    cost += 25.0 * (ratio - 1.0) * (ratio - 1.0);
                    return cost;
                };

                double H_a = 0.0;
                double g_a = 0.0;
                for (std::size_t ci : cam_list) {
                    const IntrinsicsMatrix& K = Ks[ci];
                    for (const auto& [tid, kpi] : cam_obs[ci]) {
                        const glm::dvec3 Xc = cams[ci].world_to_cam(tracks[tid].xyz);
                        if (Xc.z >= -1e-5) continue;
                        const double inv_d = 1.0 / (-Xc.z);
                        const double ju = K.fx * Xc.x * inv_d;
                        const double jv = -K.fy * Xc.y * inv_d;
                        const glm::dvec2 pred = K.project_cam(Xc);
                        const glm::dvec2 obs = features[ci].keypoints[kpi].px;
                        const double ru = pred.x - obs.x;
                        const double rv = pred.y - obs.y;
                        const double e = std::sqrt(ru * ru + rv * rv);
                        const double w = (e > kHuberDelta && e > 1e-9) ? (kHuberDelta / e) : 1.0;
                        H_a += w * (ju * ju + jv * jv);
                        g_a += w * (ju * ru + jv * rv);
                    }
                }
                const double ratio0 = Ks[cam_list[0]].fx / std::max(1.0, init_focals[cam_list[0]]);
                H_a += 50.0 * ratio0 * ratio0;
                g_a += 50.0 * (ratio0 - 1.0) * ratio0;

                if (H_a > 1e-6) {
                    const double step = std::clamp(-g_a / (H_a + 10.0), -0.04, 0.04);
                    const double cand_mul = 1.0 + step;
                    const double new_ratio = ratio0 * cand_mul;
                    if (new_ratio >= 0.55 && new_ratio <= 1.85) {
                        const double c0_val = bucket_cost(1.0);
                        const double c1_val = bucket_cost(cand_mul);
                        if (c1_val < c0_val) {
                            for (std::size_t ci : cam_list) {
                                Ks[ci].fx *= cand_mul;
                                Ks[ci].fy *= cand_mul;
                            }
                        }
                    }
                }
            }
        }

        // 5. Periodic outlier pruning mid-BA and at the end
        if (iter == iterations / 2 || iter == iterations - 1) {
            prune_outliers(tracks, kp_to_track, cams, Ks, features, registered,
                           reproj_thresh_px * 1.25, min_angle_deg * 0.75);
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

// Builds a clean right-handed rotation aligning unit vector `from_up` onto world +Y (0,1,0).
glm::dmat3 rotation_align_up_to_y(const glm::dvec3& from_up) {
    const double len = glm::length(from_up);
    if (len < 1e-8) return glm::dmat3(1.0);
    const glm::dvec3 u = from_up / len;
    const glm::dvec3 target(0.0, 1.0, 0.0);
    const double c = std::clamp(glm::dot(u, target), -1.0, 1.0);
    if (c > 0.999999) return glm::dmat3(1.0);
    if (c < -0.999999) {
        // 180-degree rotation around +X
        return glm::dmat3(glm::dvec3(1, 0, 0), glm::dvec3(0, -1, 0), glm::dvec3(0, 0, -1));
    }
    const glm::dvec3 axis = glm::normalize(glm::cross(u, target));
    const double angle = std::acos(c);
    return so3_exp(axis * angle);
}

// Selects evenly strided multi-scale descriptors per image for fast coarse visual loop-closure pre-filtering.
std::vector<std::vector<std::array<std::uint64_t, 4>>> build_coarse_signatures(
    const std::vector<ImageFeatures>& features,
    std::size_t max_desc = 256) {
    std::vector<std::vector<std::array<std::uint64_t, 4>>> sigs(features.size());
    for (std::size_t i = 0; i < features.size(); ++i) {
        const auto& kps = features[i].keypoints;
        if (kps.empty()) continue;
        const std::size_t take = std::min(max_desc, kps.size());
        sigs[i].reserve(take);
        // Keypoints are grouped by pyramid level; strided sampling preserves all scale octaves!
        const double step = static_cast<double>(kps.size()) / static_cast<double>(take);
        for (std::size_t k = 0; k < take; ++k) {
            const std::size_t idx = std::min(kps.size() - 1, static_cast<std::size_t>(std::floor(static_cast<double>(k) * step)));
            sigs[i].push_back(kps[idx].descriptor);
        }
    }
    return sigs;
}

int coarse_visual_overlap_score(const std::vector<std::array<std::uint64_t, 4>>& a,
                                const std::vector<std::array<std::uint64_t, 4>>& b,
                                int max_hamming = 56) noexcept {
    // Ratio-filtered coarse match count rejects repetitive-wall false positives so true bridges surface!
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
        if (d1 <= max_hamming && d1 * 100 <= d2 * 86) {
            ++hits;
        }
    }
    return hits;
}

// Planar-immune 1-Point Scale RANSAC + 6-DOF LM registration using an already-verified relative pose edge (r -> u).
// Even with 3 coplanar 3D points on a flat wall/shelf, R_u and unit direction t_ru are already known from E,
// leaving only 1 positive scalar baseline s!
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

    // Full 6-DOF Huber Levenberg-Marquardt polish (2 passes to pull in tighter inliers)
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

    double focal_px = 0.85 * max_dim; // Default smartphone (~26-28mm eq.) if EXIF stripped
    double cx = 0.5 * static_cast<double>(w);
    double cy = 0.5 * static_cast<double>(h);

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
    }

    focal_px = std::clamp(focal_px, 0.35 * max_dim, 4.0 * max_dim);
    return IntrinsicsMatrix{focal_px, focal_px, cx, cy};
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

    report_progress(progress, 0.02f, "Extrayendo rasgos",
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
            report_progress(progress, frac, "Extrayendo rasgos",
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
    std::vector<IntrinsicsMatrix> Ks(N);
    std::vector<double> init_focals(N, 1000.0);
    std::vector<std::string> calib_groups(N);
    std::size_t total_kps = 0;

    for (std::size_t i = 0; i < N; ++i) {
        photos[i] = project.find_photo(active_photo_ids[i]);
        if (!photos[i]) {
            result.error = "Foto no encontrada en el proyecto: " + active_photo_ids[i];
            return result;
        }
        Ks[i] = resolve_photo_intrinsics(project, *photos[i], features[i].orig_width, features[i].orig_height);
        init_focals[i] = Ks[i].fx;
        if (!photos[i]->camera_profile_id.empty()) {
            const CameraProfile* cp = project.find_camera_profile(photos[i]->camera_profile_id);
            if (cp && cp->shared_calibration) {
                calib_groups[i] = "prof:" + cp->id;
            } else {
                calib_groups[i] = "photo:" + photos[i]->id;
            }
        } else {
            // Group photos without explicit profile by their exact resolution so mobile batches still self-calibrate
            calib_groups[i] = "res:" + std::to_string(features[i].orig_width) + "x" + std::to_string(features[i].orig_height);
        }
        total_kps += features[i].keypoints.size();
    }

    result.logs.push_back("Rasgos extraidos: " + std::to_string(total_kps) + " puntos clave en " +
                          std::to_string(N) + " fotos activas (media " +
                          std::to_string(total_kps / std::max<std::size_t>(1, N)) + "/foto).");

    if (total_kps < 40) {
        result.error = "Muy pocos rasgos visuales detectados (" + std::to_string(total_kps) +
                       "). Comprueba que las imagenes existan y no esten totalmente enmascaradas.";
        return result;
    }

    // ==================== 1. Candidate Pair Selection ====================
    report_progress(progress, 0.34f, "Seleccionando pares", "Analizando solapamiento visual y priors");

    std::set<std::pair<int, int>> pair_set;
    auto add_pair = [&](int a, int b) {
        if (a == b || a < 0 || b < 0 || a >= static_cast<int>(N) || b >= static_cast<int>(N)) return;
        if (a > b) std::swap(a, b);
        pair_set.emplace(a, b);
    };

    if (N <= 28) {
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = i + 1; j < N; ++j) {
                add_pair(static_cast<int>(i), static_cast<int>(j));
            }
        }
    } else {
        // 1a. Sequential sliding window in group order AND natural filename order (critical for out-of-order batches!)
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
            if (na.size() != nb.size()) return na.size() < nb.size();
            return na < nb;
        });
        for (std::size_t i = 0; i < N; ++i) {
            for (int d = 1; d <= win && i + static_cast<std::size_t>(d) < N; ++d) {
                add_pair(name_order[i], name_order[i + static_cast<std::size_t>(d)]);
            }
        }

        // 1b. Shared #InstanceId pairs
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
                const std::size_t cap = std::min(list.size(), a + 10);
                for (std::size_t b = a + 1; b < cap; ++b) {
                    add_pair(list[a], list[b]);
                }
            }
        }

        // 1c. Prior-pose overlapping neighbors (Manual / AiVerified)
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

        // 1d. Fast multi-scale coarse visual loop-closure pre-filter (finds 360-deg loops & out-of-order photos)
        if (opts.max_loop_neighbors > 0) {
            const auto sigs = build_coarse_signatures(features, 256);
            std::vector<std::vector<std::pair<int, int>>> best_loops(N);
            parallel_for_index(N, opts.max_threads, cancel_flag, [&](std::size_t i) {
                if (sigs[i].size() < 12) return;
                std::vector<std::pair<int, int>> scored;
                for (std::size_t j = 0; j < N; ++j) {
                    if (i == j || sigs[j].size() < 12) continue;
                    const int hits = coarse_visual_overlap_score(sigs[i], sigs[j], 56);
                    if (hits >= 4) {
                        scored.emplace_back(hits, static_cast<int>(j));
                    }
                }
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                const std::size_t keep = std::min(scored.size(), static_cast<std::size_t>(opts.max_loop_neighbors));
                best_loops[i].assign(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(keep));
            });
            for (std::size_t i = 0; i < N; ++i) {
                for (const auto& [_, j] : best_loops[i]) {
                    add_pair(static_cast<int>(i), j);
                }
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

    // ==================== 2. Parallel Matching & Essential Matrix Verification ====================
    std::vector<PairGeometry> pair_results(candidate_pairs.size());
    std::vector<bool> pair_ok(candidate_pairs.size(), false);
    std::vector<PairGeometry> soft_pair_results(candidate_pairs.size());
    std::vector<bool> soft_pair_ok(candidate_pairs.size(), false);
    std::atomic<std::size_t> matched_done{0};
    std::mutex prog_mtx;

    const int min_inliers_strict = std::max(8, opts.min_inliers);
    const int min_inliers_soft = std::max(8, std::min(12, min_inliers_strict));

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
                group_id, prior_consistent, 0.84, 72);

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
                    Ks[static_cast<std::size_t>(ia)],
                    Ks[static_cast<std::size_t>(ib)],
                    opts.reproj_thresh_px, 650, seed);

                if (eres.ok && static_cast<int>(eres.inliers.size()) >= min_inliers_soft) {
                    PairGeometry pg;
                    pg.i = ia;
                    pg.j = ib;
                    pg.rel_pose = eres.cam2_rel;
                    pg.median_parallax_deg = eres.median_parallax_deg;
                    pg.inliers.reserve(eres.inliers.size());
                    for (std::size_t mi : eres.inliers) {
                        pg.inliers.push_back(matches[mi]);
                    }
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
            report_progress(progress, frac, "Emparejando y verificando geometria",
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
        if (!edges.empty()) {
            result.logs.push_back("Usando umbral relajado de inliers (" + std::to_string(min_inliers_soft) +
                                  ") al no encontrar pares estrictos.");
        }
    }

    result.verified_pairs = edges.size();
    result.logs.push_back("Pares geometricamente verificados (Matriz Esencial): " + std::to_string(edges.size()));

    if (edges.empty()) {
        result.error = "No se encontraron pares de fotos con suficiente solapamiento geometrico. "
                       "Asegurate de que las fotos compartan vista y tengan buen enfoque.";
        return result;
    }

    // Build adjacency list: photo_idx -> list of (edge_idx, neighbor_photo_idx)
    std::vector<std::vector<std::pair<std::size_t, int>>> adj(N);
    for (std::size_t e = 0; e < edges.size(); ++e) {
        adj[static_cast<std::size_t>(edges[e].i)].emplace_back(e, edges[e].j);
        adj[static_cast<std::size_t>(edges[e].j)].emplace_back(e, edges[e].i);
    }

    // Find connected components in the verified view graph so SfM ALWAYS seeds inside the largest island!
    std::vector<int> comp_id(N, -1);
    std::vector<std::size_t> comp_sizes;
    for (std::size_t i = 0; i < N; ++i) {
        if (comp_id[i] >= 0 || adj[i].empty()) continue;
        const int cid = static_cast<int>(comp_sizes.size());
        std::vector<int> q;
        q.push_back(static_cast<int>(i));
        comp_id[i] = cid;
        for (std::size_t head = 0; head < q.size(); ++head) {
            const int cur = q[head];
            for (const auto& [_, nbr] : adj[static_cast<std::size_t>(cur)]) {
                if (comp_id[static_cast<std::size_t>(nbr)] < 0) {
                    comp_id[static_cast<std::size_t>(nbr)] = cid;
                    q.push_back(nbr);
                }
            }
        }
        comp_sizes.push_back(q.size());
    }

    int largest_comp = -1;
    std::size_t largest_comp_size = 0;
    for (std::size_t cid = 0; cid < comp_sizes.size(); ++cid) {
        if (comp_sizes[cid] > largest_comp_size) {
            largest_comp_size = comp_sizes[cid];
            largest_comp = static_cast<int>(cid);
        }
    }
    if (!comp_sizes.empty()) {
        std::vector<std::size_t> sorted_sz = comp_sizes;
        std::sort(sorted_sz.begin(), sorted_sz.end(), std::greater<std::size_t>());
        std::ostringstream css;
        css << "Componentes conexos en grafo visual (" << sorted_sz.size() << "): [";
        for (std::size_t k = 0; k < std::min<std::size_t>(8, sorted_sz.size()); ++k) {
            if (k > 0) css << ", ";
            css << sorted_sz[k];
        }
        if (sorted_sz.size() > 8) css << ", ...";
        css << "] fotos.";
        result.logs.push_back(css.str());
    }

    // ==================== 3. Track Table & Seed Initialization ====================
    std::vector<Extrinsics> cams(N);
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

            if (ta >= 0 && tb >= 0) continue;

            if (ta >= 0 && tb < 0) {
                Track3D& tr = tracks[static_cast<std::size_t>(ta)];
                if (tr.valid && !tr.has_photo(static_cast<int>(ib))) {
                    if (reprojection_error_px(cb, Ks[ib], tr.xyz, features[ib].keypoints[m.idx_b].px) <= opts.reproj_thresh_px) {
                        tr.obs.emplace_back(static_cast<int>(ib), m.idx_b);
                        kp_to_track[ib][m.idx_b] = ta;
                    }
                }
                continue;
            }
            if (tb >= 0 && ta < 0) {
                Track3D& tr = tracks[static_cast<std::size_t>(tb)];
                if (tr.valid && !tr.has_photo(static_cast<int>(ia))) {
                    if (reprojection_error_px(ca, Ks[ia], tr.xyz, features[ia].keypoints[m.idx_a].px) <= opts.reproj_thresh_px) {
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

            const double ea = reprojection_error_px(ca, Ks[ia], Xw, px_a);
            const double eb = reprojection_error_px(cb, Ks[ib], Xw, px_b);
            if (ea > opts.reproj_thresh_px || eb > opts.reproj_thresh_px) continue;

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

    // Try Additive Mode seeding (Rule R-09) if requested
    if (opts.additive_only) {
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
                                      " poses calculadas previas (" + std::to_string(seed_pts) + " puntos base).");
            } else {
                // Existing poses didn't match visual tracks (e.g. demo/placeholder poses); cleanly reset to full SfM
                std::fill(registered.begin(), registered.end(), false);
                std::fill(locked_cams.begin(), locked_cams.end(), false);
                tracks.clear();
                for (auto& v : kp_to_track) std::fill(v.begin(), v.end(), -1);
                gauge_cam = -1;
                result.logs.push_back("Modo Aditivo: poses previas insuficientes para triangular; ejecutando SfM completo.");
            }
        }
    }

    if (!used_additive_seed) {
        // Choose optimal seed pair strictly inside the LARGEST connected component first!
        auto pick_seed = [&](double min_parallax, bool largest_only) -> int {
            int best = -1;
            double best_score = -1.0;
            for (std::size_t e = 0; e < edges.size(); ++e) {
                const auto& eg = edges[e];
                if (largest_only && largest_comp >= 0 && comp_id[static_cast<std::size_t>(eg.i)] != largest_comp) {
                    continue;
                }
                if (eg.median_parallax_deg < min_parallax) continue;
                const double par_factor = std::clamp(eg.median_parallax_deg, 1.0, 22.0);
                const double deg_bonus = 1.0 + 0.15 * static_cast<double>(
                    adj[static_cast<std::size_t>(eg.i)].size() + adj[static_cast<std::size_t>(eg.j)].size());
                const double score = static_cast<double>(eg.inliers.size()) * par_factor * deg_bonus;
                if (score > best_score) {
                    best_score = score;
                    best = static_cast<int>(e);
                }
            }
            return best;
        };

        int seed_edge = pick_seed(4.0, true);
        if (seed_edge < 0) seed_edge = pick_seed(1.5, true);
        if (seed_edge < 0) seed_edge = pick_seed(0.3, true);
        if (seed_edge < 0) seed_edge = pick_seed(1.5, false);
        if (seed_edge < 0) seed_edge = 0;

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
        result.logs.push_back("Par semilla: [" + photos[si]->name + "] <-> [" + photos[sj]->name +
                              "] (" + std::to_string(seg.inliers.size()) + " inliers, paralaje " +
                              std::to_string(static_cast<int>(std::round(seg.median_parallax_deg))) +
                              " deg, " + std::to_string(init_pts) + " puntos iniciales).");

        if (init_pts < 8) {
            result.error = "No se pudieron triangular suficientes puntos 3D en el par semilla.";
            return result;
        }

        // Initial 2-view polish BA
        run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                              features, registered, locked_cams, gauge_cam, true, false,
                              opts.reproj_thresh_px, opts.min_triangulation_angle_deg * 0.5, 6,
                              opts.max_threads, cancel_flag);
    }

    // ==================== 4. Incremental Camera Registration Loop ====================
    // Spatial 2.5px cross-scale track lookup: bridges tracks when A-B matched pyramid lvl 0 and B-C matched lvl 1!
    auto lookup_track_with_spatial_snap = [&](std::size_t cam_idx, std::uint32_t kp_idx) -> int {
        const int direct = kp_to_track[cam_idx][kp_idx];
        if (direct >= 0 && tracks[static_cast<std::size_t>(direct)].valid) return direct;
        const glm::dvec2 qpx = features[cam_idx].keypoints[kp_idx].px;
        int best_tid = -1;
        double best_d2 = 2.5 * 2.5;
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

    std::size_t reg_via_rel_scale = 0;
    std::size_t reg_via_pnp = 0;

    auto run_incremental_pass = [&](bool second_pass) -> std::size_t {
        std::vector<bool> failed_recently(N, false);
        std::size_t newly_registered = 0;
        std::size_t since_last_ba = 0;

        while (!is_cancelled(cancel_flag)) {
            int best_cam = -1;
            std::size_t best_obs_cnt = 0;

            for (std::size_t u = 0; u < N; ++u) {
                if (registered[u] || failed_recently[u]) continue;
                std::set<int> seen_tracks;
                for (const auto& [eidx, nbr] : adj[u]) {
                    if (!registered[static_cast<std::size_t>(nbr)]) continue;
                    const auto& eg = edges[eidx];
                    const bool u_is_i = (eg.i == static_cast<int>(u));
                    for (const auto& m : eg.inliers) {
                        const std::uint32_t kp_nbr = u_is_i ? m.idx_b : m.idx_a;
                        const int tid = lookup_track_with_spatial_snap(static_cast<std::size_t>(nbr), kp_nbr);
                        if (tid >= 0) {
                            seen_tracks.insert(tid);
                        }
                    }
                }
                if (seen_tracks.size() > best_obs_cnt) {
                    best_obs_cnt = seen_tracks.size();
                    best_cam = static_cast<int>(u);
                }
            }

            // Even 3 shared 3D tracks suffices when an Essential-verified relative edge gives exact R_u & direction!
            if (best_cam < 0 || best_obs_cnt < 3) break;

            const std::size_t u = static_cast<std::size_t>(best_cam);
            struct Corr2D3D {
                std::uint32_t kp_u = 0;
                int track_id = -1;
                double weight = 1.0;
                int hamming = 256;
            };
            std::unordered_map<std::uint32_t, Corr2D3D> by_kp;
            std::vector<std::pair<std::size_t, std::size_t>> reg_edges; // (inlier_count, edge_idx)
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
                    if (it == by_kp.end() || m.hamming_distance < it->second.hamming) {
                        by_kp[kp_u] = Corr2D3D{kp_u, tid, m.semantic_weight, m.hamming_distance};
                    }
                }
            }

            std::unordered_map<int, Corr2D3D> by_track;
            for (const auto& [_, c] : by_kp) {
                auto it = by_track.find(c.track_id);
                if (it == by_track.end() || c.hamming < it->second.hamming) {
                    by_track[c.track_id] = c;
                }
            }

            std::vector<Corr2D3D> corrs;
            corrs.reserve(by_track.size());
            std::vector<glm::dvec3> world_pts;
            std::vector<glm::dvec2> obs_px;
            std::vector<double> obs_w;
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

            const double pnp_thresh = opts.reproj_thresh_px * 1.6;
            RansacPnpResult best_reg;
            bool used_rel = false;

            // Candidate A: Planar-immune 1-Point Scale RANSAC + 6-DOF LM from top verified relative edges!
            std::sort(reg_edges.begin(), reg_edges.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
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

            // Candidate B: Full hybrid Planar-Homography + 6-Point DLT PnP RANSAC
            if (corrs.size() >= 4) {
                const std::uint32_t seed = 1337u + static_cast<std::uint32_t>(u * 7919 + (second_pass ? 555 : 0));
                const auto pnp = estimate_pnp_ransac(
                    world_pts, obs_px, obs_w, Ks[u], PosePriorTerm{}, pnp_thresh, 600, seed);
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

            // Accept camera u!
            cams[u] = best_reg.pose;
            registered[u] = true;
            ++registered_count;
            ++newly_registered;
            ++since_last_ba;
            if (used_rel) ++reg_via_rel_scale; else ++reg_via_pnp;

            // Attach inlier 2D-3D observations to existing tracks
            for (std::size_t ci : best_reg.inliers) {
                const auto& c = corrs[ci];
                Track3D& tr = tracks[static_cast<std::size_t>(c.track_id)];
                if (tr.valid && !tr.has_photo(best_cam) && kp_to_track[u][c.kp_u] < 0) {
                    tr.obs.emplace_back(best_cam, c.kp_u);
                    kp_to_track[u][c.kp_u] = c.track_id;
                }
            }

            // Triangulate new tracks with all registered neighbors
            std::size_t new_pts = 0;
            for (const auto& [eidx, nbr] : adj[u]) {
                if (registered[static_cast<std::size_t>(nbr)]) {
                    new_pts += triangulate_edge(eidx, opts.min_triangulation_angle_deg);
                }
            }

            if (new_pts > 0) {
                // Re-enable failed cameras since new 3D structure may now make them registrable
                std::fill(failed_recently.begin(), failed_recently.end(), false);
            }

            const float base_p = second_pass ? 0.86f : 0.65f;
            const float span_p = second_pass ? 0.04f : 0.17f;
            report_progress(progress,
                            base_p + span_p * (static_cast<float>(registered_count) / static_cast<float>(N)),
                            second_pass ? "Reintentando camaras restantes" : "Colocando camaras (PnP incremental)",
                            std::to_string(registered_count) + " / " + std::to_string(N) + " camaras");

            // Periodic intermediate BA to prevent drift on long sequences
            if (since_last_ba >= 5 || registered_count == 4 || registered_count == 8) {
                since_last_ba = 0;
                run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                      features, registered, locked_cams, gauge_cam,
                                      !used_additive_seed,
                                      opts.enable_focal_refinement && registered_count >= 5,
                                      opts.reproj_thresh_px, opts.min_triangulation_angle_deg, 5,
                                      opts.max_threads, cancel_flag);
            }
        }
        return newly_registered;
    };

    (void)run_incremental_pass(false);

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        result.summary = "SfM cancelado durante la colocacion de camaras.";
        return result;
    }

    // ==================== 5. Global Bundle Adjustment & Second-Chance Registration ====================
    report_progress(progress, 0.83f, "Optimizacion Global (Bundle Adjustment)",
                    std::to_string(registered_count) + " camaras, refinando poses y focal");

    run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                          features, registered, locked_cams, gauge_cam,
                          !used_additive_seed,
                          opts.enable_focal_refinement,
                          opts.reproj_thresh_px, opts.min_triangulation_angle_deg,
                          std::max(6, opts.ba_iterations),
                          opts.max_threads, cancel_flag);

    if (is_cancelled(cancel_flag)) {
        result.cancelled = true;
        result.summary = "SfM cancelado durante Bundle Adjustment.";
        return result;
    }

    // Second-chance pass + Direct 3D-Track Guided PnP Rescue (bridges weak graph gaps & disconnected views!)
    if (registered_count < N) {
        std::size_t total_rescued = run_incremental_pass(true);

        // Up to 3 cascading rounds of direct 2D-to-3D track descriptor matching for remaining unregistered photos
        for (int round = 0; round < 3 && registered_count < N && !is_cancelled(cancel_flag); ++round) {
            struct TrackDesc {
                int tid = -1;
                glm::dvec3 xyz{0.0};
                std::vector<std::array<std::uint64_t, 4>> descs;
            };
            std::vector<TrackDesc> tdescs;
            tdescs.reserve(tracks.size());
            for (std::size_t tid = 0; tid < tracks.size(); ++tid) {
                const auto& tr = tracks[tid];
                if (!tr.valid || tr.obs.size() < 2) continue;
                TrackDesc td;
                td.tid = static_cast<int>(tid);
                td.xyz = tr.xyz;
                // Keep up to 3 descriptors from spread-out observing views for multi-angle robustness
                const std::size_t nobs = tr.obs.size();
                const std::size_t step = std::max<std::size_t>(1, nobs / 3);
                for (std::size_t k = 0; k < nobs && td.descs.size() < 3; k += step) {
                    const auto [pi, kpi] = tr.obs[k];
                    td.descs.push_back(features[static_cast<std::size_t>(pi)].keypoints[kpi].descriptor);
                }
                if (!td.descs.empty()) tdescs.push_back(std::move(td));
            }
            if (tdescs.size() < 20) break;

            std::vector<std::size_t> unreg;
            for (std::size_t u = 0; u < N; ++u) {
                if (!registered[u] && features[u].keypoints.size() >= 20) unreg.push_back(u);
            }
            if (unreg.empty()) break;

            report_progress(progress, 0.88f + 0.015f * static_cast<float>(round),
                            "Rescate guiado 2D-3D",
                            std::to_string(registered_count) + " / " + std::to_string(N) + " camaras");

            struct RescueCandidate {
                std::size_t u = 0;
                RansacPnpResult pnp;
                std::vector<std::pair<std::uint32_t, int>> corr_pairs; // (kp_u, track_id)
            };
            std::vector<RescueCandidate> rescues(unreg.size());
            std::vector<bool> rescue_ok(unreg.size(), false);

            parallel_for_index(unreg.size(), opts.max_threads, cancel_flag, [&](std::size_t idx) {
                const std::size_t u = unreg[idx];
                const auto& kps = features[u].keypoints;
                std::unordered_map<int, std::pair<std::uint32_t, int>> best_kp_for_track; // tid -> (kp_u, dist)

                for (std::size_t ki = 0; ki < kps.size(); ++ki) {
                    const auto& d_u = kps[ki].descriptor;
                    int d1 = 257, d2 = 257;
                    int best_ti = -1;
                    for (std::size_t ti = 0; ti < tdescs.size(); ++ti) {
                        int dmin = 257;
                        for (const auto& dt : tdescs[ti].descs) {
                            const int d = hamming_distance_256(d_u, dt);
                            if (d < dmin) dmin = d;
                        }
                        if (dmin < d1) {
                            d2 = d1;
                            d1 = dmin;
                            best_ti = static_cast<int>(ti);
                        } else if (dmin < d2) {
                            d2 = dmin;
                        }
                    }
                    if (best_ti >= 0 && d1 <= 66 && static_cast<double>(d1) <= 0.82 * static_cast<double>(d2)) {
                        const int tid = tdescs[static_cast<std::size_t>(best_ti)].tid;
                        auto it = best_kp_for_track.find(tid);
                        if (it == best_kp_for_track.end() || d1 < it->second.second) {
                            best_kp_for_track[tid] = {static_cast<std::uint32_t>(ki), d1};
                        }
                    }
                }

                if (best_kp_for_track.size() < 10) return;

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
                    opts.reproj_thresh_px * 1.5, 650, 9001u + static_cast<std::uint32_t>(u * 31 + round * 997));

                if (pnp.ok && pnp.inliers.size() >= 10 &&
                    pnp.mean_error_px <= opts.reproj_thresh_px * 1.25 &&
                    is_finite_mat3(pnp.pose.R) && is_finite_vec3(pnp.pose.t)) {
                    rescues[idx].u = u;
                    rescues[idx].pnp = pnp;
                    rescues[idx].corr_pairs = std::move(cpairs);
                    rescue_ok[idx] = true;
                }
            });

            std::size_t added_this_round = 0;
            for (std::size_t idx = 0; idx < unreg.size(); ++idx) {
                if (!rescue_ok[idx]) continue;
                const std::size_t u = rescues[idx].u;
                if (registered[u]) continue;
                cams[u] = rescues[idx].pnp.pose;
                registered[u] = true;
                ++registered_count;
                ++added_this_round;
                ++total_rescued;

                for (std::size_t ci : rescues[idx].pnp.inliers) {
                    const auto [kp_u, tid] = rescues[idx].corr_pairs[ci];
                    Track3D& tr = tracks[static_cast<std::size_t>(tid)];
                    if (tr.valid && !tr.has_photo(static_cast<int>(u)) && kp_to_track[u][kp_u] < 0) {
                        tr.obs.emplace_back(static_cast<int>(u), kp_u);
                        kp_to_track[u][kp_u] = tid;
                    }
                }

                // Triangulate via existing edges AND on-the-fly with 4 nearest registered cameras!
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
                    if (glm::dot(fu, fr) > 0.25) {
                        near_reg.emplace_back(glm::length(cams[r].camera_center() - cu), r);
                    }
                }
                std::sort(near_reg.begin(), near_reg.end());
                for (std::size_t k = 0; k < std::min<std::size_t>(4, near_reg.size()); ++k) {
                    const std::size_t r = near_reg[k].second;
                    const auto ms = match_image_features(
                        features[u], features[r], project, *photos[u], *photos[r], group_id, true, 0.84, 72);
                    (void)triangulate_matches(u, r, ms, opts.min_triangulation_angle_deg);
                }
            }

            if (added_this_round == 0) break;
            // Cascade any neighbors connected to the newly rescued cameras via verified edges!
            total_rescued += run_incremental_pass(true);
            run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                  features, registered, locked_cams, gauge_cam,
                                  !used_additive_seed,
                                  opts.enable_focal_refinement,
                                  opts.reproj_thresh_px, opts.min_triangulation_angle_deg,
                                  6, opts.max_threads, cancel_flag);
        }

        if (total_rescued > 0 && !is_cancelled(cancel_flag)) {
            result.logs.push_back("Rescate tras BA / guiado 2D-3D: +" + std::to_string(total_rescued) + " camaras rescatadas.");
            run_bundle_adjustment(cams, Ks, init_focals, calib_groups, tracks, kp_to_track,
                                  features, registered, locked_cams, gauge_cam,
                                  !used_additive_seed,
                                  opts.enable_focal_refinement,
                                  opts.reproj_thresh_px, opts.min_triangulation_angle_deg,
                                  8, opts.max_threads, cancel_flag);
        }
    }

    // Final outlier cleanup
    prune_outliers(tracks, kp_to_track, cams, Ks, features, registered,
                   opts.reproj_thresh_px, opts.min_triangulation_angle_deg * 0.75);

    result.logs.push_back("Detalle registro incremental: " + std::to_string(reg_via_rel_scale) +
                          " via pose-relativa+escala1D, " + std::to_string(reg_via_pnp) + " via PnP hibrido.");

    // ==================== 6. Post-Alignment (Prior Sim(3) or Auto-Upright Scene Framing) ====================
    report_progress(progress, 0.94f, "Alineando escena 3D", "Orientando suelo y escala");

    if (!used_additive_seed) {
        std::vector<glm::dvec3> src_prior_c;
        std::vector<glm::dvec3> dst_prior_c;
        for (std::size_t i = 0; i < N; ++i) {
            if (!registered[i] || !photos[i]->prior_pose.has_value()) continue;
            const auto& pr = *photos[i]->prior_pose;
            if (pr.provenance == Provenance::Manual || pr.provenance == Provenance::AiVerified) {
                src_prior_c.push_back(cams[i].camera_center());
                dst_prior_c.push_back(pr.position);
            }
        }

        bool aligned_to_priors = false;
        if (src_prior_c.size() >= 2) {
            const Sim3Alignment sim3 = estimate_sim3_umeyama(src_prior_c, dst_prior_c);
            if (sim3.ok && std::isfinite(sim3.scale) && sim3.scale > 1e-4 && sim3.scale < 1e4) {
                // Verify consistency against destination spread so unrelated placeholder rings don't flip scene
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
                    result.logs.push_back("Escena alineada por similitud Sim(3) con " +
                                          std::to_string(src_prior_c.size()) + " priors manuales.");
                } else {
                    result.logs.push_back("Priors manuales inconsistentes con geometria visual; usando auto-encuadre vertical.");
                }
            }
        }

        if (!aligned_to_priors) {
            // Compute average camera up-vector (+Y in camera frame -> world) and align it to world +Y
            glm::dvec3 sum_up{0.0};
            for (std::size_t i = 0; i < N; ++i) {
                if (!registered[i]) continue;
                const glm::dmat3 R_c2w = glm::transpose(cams[i].R);
                sum_up += R_c2w * glm::dvec3(0.0, 1.0, 0.0);
            }
            const glm::dmat3 R_up = rotation_align_up_to_y(sum_up);
            apply_sim3_to_reconstruction(cams, tracks, registered, 1.0, R_up, glm::dvec3(0.0));

            // Compute median 3D point center (or camera centroid fallback)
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
                ground_y = ys[ys.size() / 20]; // 5th percentile Y rests neatly on y = 0 ground grid
            } else {
                for (std::size_t i = 0; i < N; ++i) {
                    if (registered[i]) scene_center += cams[i].camera_center();
                }
                scene_center /= static_cast<double>(std::max<std::size_t>(1, registered_count));
                ground_y = scene_center.y - 1.0;
            }

            std::vector<double> cam_dists;
            for (std::size_t i = 0; i < N; ++i) {
                if (!registered[i]) continue;
                const double d = glm::length(cams[i].camera_center() - scene_center);
                if (std::isfinite(d) && d > 1e-5) cam_dists.push_back(d);
            }
            double scale = 1.0;
            if (!cam_dists.empty()) {
                std::nth_element(cam_dists.begin(), cam_dists.begin() + cam_dists.size() / 2, cam_dists.end());
                const double med_r = cam_dists[cam_dists.size() / 2];
                if (med_r > 1e-5) {
                    scale = 3.5 / med_r;
                }
            }
            const glm::dvec3 shift(
                -scene_center.x * scale,
                -ground_y * scale,
                -scene_center.z * scale);
            apply_sim3_to_reconstruction(cams, tracks, registered, scale, glm::dmat3(1.0), shift);
        }
    }

    // ==================== 7. Collect Output Poses, Focals & Semantic RGB 3D Point Cloud ====================
    double total_err_sum = 0.0;
    std::size_t total_err_cnt = 0;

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
                total_err_sum += e;
                total_err_cnt += 1;
            }
        }
    }

    std::vector<glm::dvec3> reg_centers;
    for (std::size_t i = 0; i < N; ++i) {
        if (!registered[i]) continue;
        const double mean_e = cam_err_cnt[i] > 0 ? (cam_err_sum[i] / static_cast<double>(cam_err_cnt[i])) : 0.0;
        result.computed_poses[photos[i]->id] = extrinsics_to_camera_pose(cams[i], mean_e, Provenance::Computed);
        reg_centers.push_back(cams[i].camera_center());
        result.refined_photo_focals_px[photos[i]->id] = Ks[i].fx;
        if (!photos[i]->camera_profile_id.empty()) {
            // Convert focal back to profile reference scale if ref dimensions exist
            const CameraProfile* cp = project.find_camera_profile(photos[i]->camera_profile_id);
            double prof_f = Ks[i].fx;
            if (cp && std::max(cp->ref_width, cp->ref_height) > 0 &&
                std::max(features[i].orig_width, features[i].orig_height) > 0) {
                prof_f = Ks[i].fx * (static_cast<double>(std::max(cp->ref_width, cp->ref_height)) /
                                     static_cast<double>(std::max(features[i].orig_width, features[i].orig_height)));
            }
            result.refined_profile_focals_px[photos[i]->camera_profile_id] = prof_f;
        }
    }

    // Compute robust bounding radius around cameras to reject far-flung triangulation spikes
    glm::dvec3 cam_centroid{0.0};
    for (const auto& c : reg_centers) cam_centroid += c;
    if (!reg_centers.empty()) cam_centroid /= static_cast<double>(reg_centers.size());
    double max_cam_r = 1.0;
    for (const auto& c : reg_centers) {
        max_cam_r = std::max(max_cam_r, glm::length(c - cam_centroid));
    }
    const double max_pt_dist = std::max(25.0, max_cam_r * 14.0);

    result.points.reserve(tracks.size());
    for (const auto& tr : tracks) {
        if (!tr.valid || tr.obs.size() < 2 || !is_finite_vec3(tr.xyz)) continue;
        if (glm::length(tr.xyz - cam_centroid) > max_pt_dist) continue;

        glm::vec3 color_sum{0.0f};
        std::array<int, static_cast<std::size_t>(SemanticClass::Count)> cls_votes{};
        std::unordered_map<std::string, int> inst_votes;
        double err_sum = 0.0;
        int valid_obs = 0;

        for (const auto& [pi, kpi] : tr.obs) {
            const std::size_t p = static_cast<std::size_t>(pi);
            if (!registered[p]) continue;
            const auto& kp = features[p].keypoints[kpi];
            const double e = reprojection_error_px(cams[p], Ks[p], tr.xyz, kp.px);
            if (e > opts.reproj_thresh_px) continue;
            err_sum += e;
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

        // Majority semantic class
        SemanticClass best_cls = SemanticClass::Static;
        int best_vote = -1;
        for (std::size_t c = 0; c < cls_votes.size(); ++c) {
            if (cls_votes[c] > best_vote) {
                best_vote = cls_votes[c];
                best_cls = static_cast<SemanticClass>(c);
            }
        }
        ep.semantic_class = best_cls;

        // Majority non-empty instance_id
        int best_iv = 0;
        for (const auto& [iid, cnt] : inst_votes) {
            if (cnt > best_iv) {
                best_iv = cnt;
                ep.instance_id = iid;
            }
        }
        if (!ep.instance_id.empty()) {
            ep.semantic_class = SemanticClass::Identified;
        }

        result.points.push_back(std::move(ep));
    }

    result.registered_photos = result.computed_poses.size();
    result.triangulated_points = result.points.size();
    result.mean_reprojection_error_px = total_err_cnt > 0
        ? (total_err_sum / static_cast<double>(total_err_cnt))
        : 0.0;
    result.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    result.success = (result.registered_photos >= 2 && result.triangulated_points > 0);

    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "SfM completado: %zu/%zu camaras colocadas, %zu puntos 3D, error medio %.2f px (%.1fs)",
                  result.registered_photos, result.total_active_photos,
                  result.triangulated_points, result.mean_reprojection_error_px,
                  result.elapsed_seconds);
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

    // 1. Update ONLY computed_pose (Provenance::Computed) — NEVER touch manual prior_pose (Rule R-03)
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
            project.mark_chunks_dirty_for_photo(group_id, pid);
        }
    }

    // 2. Update self-calibrated CameraProfiles (Rule R-10)
    for (const auto& [cpid, fpx] : result.refined_profile_focals_px) {
        if (CameraProfile* cp = project.find_camera_profile(cpid)) {
            if (fpx > 10.0) {
                cp->intrinsics.focal_length_px = fpx;
                const double ref_h = cp->ref_height > 0 ? static_cast<double>(cp->ref_height) : 1080.0;
                const double ref_w = cp->ref_width > 0 ? static_cast<double>(cp->ref_width) : 1920.0;
                cp->intrinsics.fov_y_deg = glm::degrees(2.0 * std::atan(0.5 * ref_h / fpx));
                if (cp->sensor_width_mm > 1.0 && ref_w > 1.0) {
                    cp->focal_mm = fpx * (cp->sensor_width_mm / std::max(ref_w, ref_h));
                }
            }
        }
    }

    // 3. Store reconstructed semantic RGB 3D point cloud into the group environment
    if (additive_merge_points && result.additive_used && !grp->environment.points.empty()) {
        grp->environment.points.insert(grp->environment.points.end(), result.points.begin(), result.points.end());
    } else {
        grp->environment.points = result.points;
    }

    project.mark_dependents_dirty(group_id);
}

} // namespace observe::sfm
