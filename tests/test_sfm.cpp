#include "observe/core/exif_reader.hpp"
#include "observe/core/path_utf8.hpp"
#include "observe/core/project.hpp"
#include "observe/core/serialization.hpp"
#include "observe/sfm/feature_extractor.hpp"
#include "observe/sfm/mesh_reconstructor.hpp"
#include "observe/sfm/mvs_dense.hpp"
#include "observe/sfm/sfm_engine.hpp"
#include "observe/sfm/sfm_math.hpp"
#include "observe/sfm/texture_baker.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace observe::core;
using namespace observe::sfm;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

struct AabbBox {
    glm::dvec3 bmin;
    glm::dvec3 bmax;
    std::uint32_t seed;
    glm::vec3 tint;
};

std::uint32_t hash_u32(std::uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Non-repetitive, high-contrast procedural surface texture producing sharp multi-scale Harris corners
// with unique local appearance across every 3D point on each box face.
glm::vec3 eval_box_texture(double u, double v, int face_id, std::uint32_t seed, const glm::vec3& tint) {
    const int gx = static_cast<int>(std::floor(u * 14.0));
    const int gy = static_cast<int>(std::floor(v * 14.0));
    const double fx = u * 14.0 - static_cast<double>(gx);
    const double fy = v * 14.0 - static_cast<double>(gy);

    const std::uint32_t h0 = hash_u32(static_cast<std::uint32_t>(gx * 73856093) ^
                                      static_cast<std::uint32_t>(gy * 19349663) ^
                                      static_cast<std::uint32_t>(face_id * 83492791) ^ seed);
    const std::uint32_t h1 = hash_u32(h0 ^ 0xA5A55A5Au);

    // Base cell color
    const float r0 = 0.25f + 0.65f * static_cast<float>(h0 & 255u) / 255.0f;
    const float g0 = 0.25f + 0.65f * static_cast<float>((h0 >> 8) & 255u) / 255.0f;
    const float b0 = 0.25f + 0.65f * static_cast<float>((h0 >> 16) & 255u) / 255.0f;
    glm::vec3 col(r0, g0, b0);
    col = glm::mix(col, tint, 0.25f);

    // Sharp nested geometric L-corners / squares inside each tile so Harris detector locks subpixel-cleanly
    const double cx = 0.22 + 0.56 * static_cast<double>(h1 & 255u) / 255.0;
    const double cy = 0.22 + 0.56 * static_cast<double>((h1 >> 8) & 255u) / 255.0;
    const bool bright_mark = ((h1 >> 16) & 1u) != 0;
    const bool in_square = (std::abs(fx - cx) < 0.22 && std::abs(fy - cy) < 0.22);
    const bool in_border = (fx < 0.08 || fy < 0.08);
    if (in_square) {
        col = bright_mark ? glm::vec3(0.96f, 0.95f, 0.92f) : glm::vec3(0.06f, 0.07f, 0.09f);
    } else if (in_border && ((h0 >> 24) & 1u)) {
        col *= 0.25f;
    }

    // Secondary micro-corner for scale diversity
    const int mx = static_cast<int>(std::floor(u * 31.0));
    const int my = static_cast<int>(std::floor(v * 31.0));
    const std::uint32_t hm = hash_u32(static_cast<std::uint32_t>(mx * 2654435761u) ^
                                      static_cast<std::uint32_t>(my * 2246822519u) ^ seed);
    if ((hm & 7u) == 0u) {
        col = glm::mix(col, glm::vec3(0.98f, 0.85f, 0.22f), 0.75f);
    }

    return glm::clamp(col, glm::vec3(0.0f), glm::vec3(1.0f));
}

bool ray_intersect_aabb(const glm::dvec3& ro,
                        const glm::dvec3& rd,
                        const AabbBox& box,
                        double& t_hit,
                        int& face_id,
                        double& out_u,
                        double& out_v) {
    double tmin = 1e-4;
    double tmax = 1e9;
    int hit_axis = -1;
    int hit_sign = 0;

    for (int a = 0; a < 3; ++a) {
        const double inv_d = (std::abs(rd[a]) > 1e-12) ? (1.0 / rd[a]) : 1e12;
        double t0 = (box.bmin[a] - ro[a]) * inv_d;
        double t1 = (box.bmax[a] - ro[a]) * inv_d;
        int s = -1;
        if (t0 > t1) {
            std::swap(t0, t1);
            s = +1;
        }
        if (t0 > tmin) {
            tmin = t0;
            hit_axis = a;
            hit_sign = s;
        }
        if (t1 < tmax) tmax = t1;
        if (tmin > tmax) return false;
    }

    if (hit_axis < 0) return false;
    t_hit = tmin;
    const glm::dvec3 p = ro + rd * t_hit;
    const glm::dvec3 size = box.bmax - box.bmin;
    face_id = hit_axis * 2 + (hit_sign > 0 ? 1 : 0);
    if (hit_axis == 0) {
        out_u = (p.z - box.bmin.z) / std::max(1e-6, size.z);
        out_v = (p.y - box.bmin.y) / std::max(1e-6, size.y);
    } else if (hit_axis == 1) {
        out_u = (p.x - box.bmin.x) / std::max(1e-6, size.x);
        out_v = (p.z - box.bmin.z) / std::max(1e-6, size.z);
    } else {
        out_u = (p.x - box.bmin.x) / std::max(1e-6, size.x);
        out_v = (p.y - box.bmin.y) / std::max(1e-6, size.y);
    }
    return true;
}

std::vector<unsigned char> render_synthetic_view(const std::vector<AabbBox>& scene,
                                                 const CameraPose& pose,
                                                 const IntrinsicsMatrix& K,
                                                 int w,
                                                 int h) {
    std::vector<unsigned char> rgba(static_cast<std::size_t>(w) * h * 4, 255);
    const glm::dmat3 R_c2w = glm::mat3_cast(glm::normalize(pose.orientation));
    const glm::dvec3 ro = pose.position;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const glm::dvec2 n = K.pixel_to_norm({static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5});
            const glm::dvec3 rd = glm::normalize(R_c2w * glm::dvec3(n.x, n.y, -1.0));

            double best_t = 1e9;
            glm::vec3 color(0.14f, 0.16f, 0.20f); // clean sky/bg
            for (const auto& box : scene) {
                double th = 0.0, u = 0.0, v = 0.0;
                int fid = 0;
                if (ray_intersect_aabb(ro, rd, box, th, fid, u, v) && th < best_t) {
                    best_t = th;
                    color = eval_box_texture(u, v, fid, box.seed, box.tint);
                }
            }

            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
            rgba[idx + 0] = static_cast<unsigned char>(std::clamp(color.r * 255.0f, 0.0f, 255.0f));
            rgba[idx + 1] = static_cast<unsigned char>(std::clamp(color.g * 255.0f, 0.0f, 255.0f));
            rgba[idx + 2] = static_cast<unsigned char>(std::clamp(color.b * 255.0f, 0.0f, 255.0f));
            rgba[idx + 3] = 255;
        }
    }
    return rgba;
}

void test_math_primitives() {
    // 1. Jacobi SVD reconstruction check
    const double A[12] = {
        3.0, 2.0, 2.0,
        2.0, 3.0, -2.0,
        1.0, 0.5, 4.0,
        -1.0, 2.0, 1.0
    };
    const SmallSvd svd = compute_small_svd(A, 4, 3);
    check(svd.ok && svd.S.size() == 3, "Jacobi SVD succeeds on 4x3 matrix");
    double max_recon_err = 0.0;
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 3; ++c) {
            double val = 0.0;
            for (int k = 0; k < 3; ++k) {
                val += svd.U[r * 3 + k] * svd.S[k] * svd.V[c * 3 + k];
            }
            max_recon_err = std::max(max_recon_err, std::abs(val - A[r * 3 + c]));
        }
    }
    check(max_recon_err < 1e-8, "Jacobi SVD reconstructs U*S*V^T within 1e-8");

    // 2. Two-view Essential Matrix RANSAC + Triangulation + PnP RANSAC + Umeyama Sim(3)
    const IntrinsicsMatrix K{620.0, 620.0, 320.0, 240.0};
    const CameraPose p1 = CameraPose::look_at({-1.5, 1.0, 4.0}, {0.0, 0.4, 0.0});
    const CameraPose p2 = CameraPose::look_at({1.5, 1.2, 3.8}, {0.0, 0.4, 0.0});
    const CameraPose p3 = CameraPose::look_at({0.2, 2.0, 4.4}, {0.0, 0.4, 0.0});
    const Extrinsics e1 = camera_pose_to_extrinsics(p1);
    const Extrinsics e2 = camera_pose_to_extrinsics(p2);
    const Extrinsics e3 = camera_pose_to_extrinsics(p3);

    // Verify pose <-> extrinsics roundtrip
    const CameraPose p1_rt = extrinsics_to_camera_pose(e1, 0.25);
    check(glm::length(p1_rt.position - p1.position) < 1e-9, "CameraPose <-> Extrinsics position roundtrip exact");
    check(glm::length(p1_rt.forward() - p1.forward()) < 1e-9, "CameraPose <-> Extrinsics forward vector roundtrip exact");

    std::vector<glm::dvec3> pts3d;
    std::vector<glm::dvec2> obs1, obs2, obs3;
    std::vector<double> wts;
    std::uint32_t rng = 123456u;
    auto rand_d = [&]() -> double {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return static_cast<double>(rng) / 4294967296.0;
    };
    for (int i = 0; i < 60; ++i) {
        glm::dvec3 X((rand_d() - 0.5) * 3.0, (rand_d() - 0.5) * 2.0 + 0.4, (rand_d() - 0.5) * 2.0);
        pts3d.push_back(X);
        // Add tiny 0.2px noise
        obs1.push_back(K.project_cam(e1.world_to_cam(X)) + glm::dvec2((rand_d() - 0.5) * 0.4, (rand_d() - 0.5) * 0.4));
        obs2.push_back(K.project_cam(e2.world_to_cam(X)) + glm::dvec2((rand_d() - 0.5) * 0.4, (rand_d() - 0.5) * 0.4));
        obs3.push_back(K.project_cam(e3.world_to_cam(X)) + glm::dvec2((rand_d() - 0.5) * 0.4, (rand_d() - 0.5) * 0.4));
        wts.push_back(1.0);
    }
    // Inject 10 gross outliers to verify RANSAC robustness
    for (int i = 0; i < 10; ++i) {
        obs2[static_cast<std::size_t>(i)] = {rand_d() * 640.0, rand_d() * 480.0};
        obs3[static_cast<std::size_t>(i)] = {rand_d() * 640.0, rand_d() * 480.0};
    }

    const auto eres = estimate_essential_ransac(obs1, obs2, K, K, 3.0, 500, 42u);
    check(eres.ok && eres.inliers.size() >= 45, "Essential Matrix RANSAC recovers pose with outliers (" +
                                              std::to_string(eres.inliers.size()) + "/50 clean inliers)");

    // Check relative rotation accuracy
    const glm::dmat3 R_gt_rel = e2.R * glm::transpose(e1.R);
    const glm::dmat3 R_diff = glm::transpose(R_gt_rel) * eres.cam2_rel.R;
    const double trace_val = std::clamp((R_diff[0][0] + R_diff[1][1] + R_diff[2][2] - 1.0) * 0.5, -1.0, 1.0);
    const double rot_err_deg = glm::degrees(std::acos(trace_val));
    check(rot_err_deg < 1.5, "Essential Matrix relative rotation error < 1.5 deg (got " + std::to_string(rot_err_deg) + " deg)");

    // Test PnP RANSAC on cam3 against ground truth 3D points (with 10 outliers)
    const auto pnp = estimate_pnp_ransac(pts3d, obs3, wts, K, PosePriorTerm{}, 4.0, 500, 99u);
    check(pnp.ok && pnp.inliers.size() >= 45, "PnP RANSAC recovers camera pose under 16% outliers");
    const double pos_err = glm::length(pnp.pose.camera_center() - p3.position);
    check(pos_err < 0.05 && pnp.mean_error_px < 1.0,
          "PnP RANSAC + LM camera center accurate < 0.05m (got " + std::to_string(pos_err) + "m, " +
          std::to_string(pnp.mean_error_px) + "px)");

    // Test 100% STRICTLY COPLANAR flat-wall PnP (breaks pure 6-point DLT; solved by Planar Homography PnP!)
    std::vector<glm::dvec3> flat_pts;
    std::vector<glm::dvec2> flat_obs;
    std::vector<double> flat_w;
    for (int i = 0; i < 40; ++i) {
        glm::dvec3 X((rand_d() - 0.5) * 3.2, (rand_d() - 0.5) * 2.2 + 0.5, 0.0); // Exact z = 0 plane!
        flat_pts.push_back(X);
        flat_obs.push_back(K.project_cam(e3.world_to_cam(X)) + glm::dvec2((rand_d() - 0.5) * 0.3, (rand_d() - 0.5) * 0.3));
        flat_w.push_back(1.0);
    }
    for (int i = 0; i < 6; ++i) {
        flat_obs[static_cast<std::size_t>(i)] = {rand_d() * 640.0, rand_d() * 480.0};
    }
    const auto pnp_flat = estimate_pnp_ransac(flat_pts, flat_obs, flat_w, K, PosePriorTerm{}, 4.0, 400, 777u);
    const double flat_pos_err = pnp_flat.ok ? glm::length(pnp_flat.pose.camera_center() - p3.position) : 1e9;
    check(pnp_flat.ok && pnp_flat.inliers.size() >= 30 && flat_pos_err < 0.05,
          "Strictly coplanar flat-wall PnP recovers pose < 0.05m (inliers=" + std::to_string(pnp_flat.inliers.size()) +
          ", err=" + std::to_string(flat_pos_err) + "m)");

    // Test Umeyama Sim(3)
    const glm::dmat3 R_sim_gt = so3_exp(glm::dvec3(0.3, -0.7, 0.2));
    const double s_gt = 2.75;
    const glm::dvec3 t_gt(1.5, -0.8, 3.2);
    std::vector<glm::dvec3> src_u, dst_u;
    for (int i = 0; i < 8; ++i) {
        src_u.push_back(pts3d[static_cast<std::size_t>(i)]);
        dst_u.push_back(s_gt * (R_sim_gt * pts3d[static_cast<std::size_t>(i)]) + t_gt);
    }
    const Sim3Alignment sim = estimate_sim3_umeyama(src_u, dst_u);
    check(sim.ok && std::abs(sim.scale - s_gt) < 1e-6 && glm::length(sim.t - t_gt) < 1e-6,
          "Umeyama Sim(3) recovers exact similarity transform");
}

void test_end_to_end_multiview_sfm_and_additive() {
    // Build a rich 3D multi-box tabletop/room scene (desk + monitor + left/right blocks + back wall)
    const std::vector<AabbBox> scene = {
        {{-2.2, 0.0, -1.6}, {2.2, 0.15, 0.8}, 101u, {0.72f, 0.56f, 0.40f}},   // Tabletop
        {{-0.75, 0.15, -0.9}, {0.75, 1.15, -0.45}, 202u, {0.25f, 0.35f, 0.55f}}, // Center block/monitor
        {{-1.7, 0.15, -0.5}, {-1.05, 0.85, 0.25}, 303u, {0.78f, 0.32f, 0.28f}},  // Left box
        {{1.05, 0.15, -0.5}, {1.75, 0.92, 0.20}, 404u, {0.28f, 0.72f, 0.44f}},   // Right box
        {{-2.6, 0.0, -2.1}, {2.6, 2.2, -1.75}, 505u, {0.65f, 0.68f, 0.72f}},    // Back wall
    };

    const int W = 640;
    const int H = 480;
    const IntrinsicsMatrix K_gt{560.0, 560.0, 320.0, 240.0};

    // 7 ground-truth camera poses orbiting around the desk scene (6 initial + 1 additive)
    const std::vector<CameraPose> gt_poses = {
        CameraPose::look_at({-2.3, 1.55, 2.3}, {0.0, 0.55, -0.4}),
        CameraPose::look_at({-1.4, 1.65, 2.8}, {0.0, 0.55, -0.4}),
        CameraPose::look_at({-0.5, 1.45, 3.0}, {0.0, 0.55, -0.4}),
        CameraPose::look_at({ 0.4, 1.60, 2.95}, {0.0, 0.55, -0.4}),
        CameraPose::look_at({ 1.3, 1.70, 2.7}, {0.0, 0.55, -0.4}),
        CameraPose::look_at({ 2.2, 1.50, 2.2}, {0.0, 0.55, -0.4}),
        CameraPose::look_at({ 0.0, 2.25, 2.5}, {0.0, 0.50, -0.4}), // 7th camera for Additive R-09 test
    };

    Project proj;
    proj.id = "sfm-synth-test";
    proj.name = "Synthetic Desk SfM";
    proj.default_unassigned_class = SemanticClass::Static;

    CameraProfile cp;
    cp.id = "cam-synth";
    cp.make_model = "Synthetic 640x480";
    cp.focal_mm = 28.0;
    cp.sensor_width_mm = 36.0;
    cp.ref_width = W;
    cp.ref_height = H;
    cp.intrinsics.focal_length_px = 560.0;
    cp.intrinsics.cx = 320.0;
    cp.intrinsics.cy = 240.0;
    cp.shared_calibration = true;
    proj.camera_profiles.push_back(cp);

    Group grp;
    grp.id = "grp-desk";
    grp.name = "Desk";
    grp.kind = GroupKind::Atomic;

    std::vector<std::vector<unsigned char>> rendered_buffers;
    rendered_buffers.reserve(gt_poses.size());

    for (std::size_t i = 0; i < gt_poses.size(); ++i) {
        rendered_buffers.push_back(render_synthetic_view(scene, gt_poses[i], K_gt, W, H));
    }

    // Add first 6 photos to group (no ground-truth poses given to SfM!)
    const CameraPose manual_prior_photo0 = CameraPose::look_at({-5.0, 2.0, 5.0}, {0.0, 0.0, 0.0}, Provenance::Manual, 1.0);
    for (std::size_t i = 0; i < 6; ++i) {
        Photo ph;
        ph.id = "photo-" + std::to_string(i);
        ph.name = "DESK_00" + std::to_string(i) + ".png";
        ph.width = W;
        ph.height = H;
        ph.camera_profile_id = cp.id;
        ph.intrinsics = cp.intrinsics;

        // Place a manual prior ONLY on photo-0 to verify Rule R-03 (never overwritten by SfM)
        if (i == 0) {
            ph.prior_pose = manual_prior_photo0;
            // Paint a Dynamic semantic mask on top-left quadrant (0..180, 0..160) to verify Rule R-05 exclusion
            ph.ensure_bitmap_mask(640);
            ph.bitmap_mask.paint_rect(0, 0, 180, 160, encode_semantic_label(SemanticClass::Dynamic), 0, false);
            ph.sync_mask_summary();
        }

        grp.photo_ids.push_back(ph.id);
        proj.photos.push_back(std::move(ph));
    }
    proj.groups.push_back(std::move(grp));

    // Verify Rule R-05: ZERO keypoints extracted inside the Dynamic semantic mask on photo-0
    {
        FeatureExtractOptions fopts;
        fopts.max_image_dim = 640;
        fopts.max_keypoints = 1000;
        const ImageFeatures f0 = extract_features_from_rgba(
            rendered_buffers[0].data(), W, H, proj, *proj.find_photo("photo-0"), "grp-desk", fopts);
        std::size_t leaked = 0;
        for (const auto& kp : f0.keypoints) {
            if (kp.px.x < 178.0 && kp.px.y < 158.0) ++leaked;
        }
        check(f0.keypoints.size() >= 150 && leaked == 0,
              "Semantic R-05 gating extracts " + std::to_string(f0.keypoints.size()) +
              " keypoints with 0 leaked in Dynamic mask");
    }

    // Run FULL blind SfM on the 6 synthetic RGBA views
    std::vector<InMemoryImageView> views6;
    for (std::size_t i = 0; i < 6; ++i) {
        views6.push_back({"photo-" + std::to_string(i), rendered_buffers[i].data(), W, H});
    }

    SfmOptions opts;
    opts.max_image_dim = 640;
    opts.max_keypoints = 1100;
    opts.enable_focal_refinement = true;
    opts.ba_iterations = 14;

    const SfmResult res = SfmEngine::reconstruct_from_rgba(proj, "grp-desk", views6, opts);
    std::cout << "    [Info] " << res.summary << "\n";

    check(res.success, "Blind 6-view SfM reconstruction succeeded");
    check(res.registered_photos >= 5, "Registered >= 5/6 synthetic views (got " + std::to_string(res.registered_photos) + ")");
    check(res.triangulated_points >= 40, "Triangulated >= 40 3D points (got " + std::to_string(res.triangulated_points) + ")");
    check(res.mean_reprojection_error_px < 2.0,
          "Mean reprojection error < 2.0 px (got " + std::to_string(res.mean_reprojection_error_px) + " px)");

    // Measure accuracy of recovered camera trajectory against ground truth via Sim(3) Umeyama
    std::vector<glm::dvec3> rec_c, gt_c;
    for (std::size_t i = 0; i < 6; ++i) {
        auto it = res.computed_poses.find("photo-" + std::to_string(i));
        if (it != res.computed_poses.end()) {
            rec_c.push_back(it->second.position);
            gt_c.push_back(gt_poses[i].position);
        }
    }
    const Sim3Alignment align = estimate_sim3_umeyama(rec_c, gt_c);
    double rms_pos = 1e9;
    if (align.ok && !rec_c.empty()) {
        double sq = 0.0;
        for (std::size_t k = 0; k < rec_c.size(); ++k) {
            const glm::dvec3 p = align.scale * (align.R * rec_c[k]) + align.t;
            sq += glm::dot(p - gt_c[k], p - gt_c[k]);
        }
        rms_pos = std::sqrt(sq / static_cast<double>(rec_c.size()));
    }
    check(align.ok && rms_pos < 0.12,
          "Sim(3)-aligned camera center RMS vs ground truth < 0.12m (got " + std::to_string(rms_pos) + "m)");

    // Apply result to Project and verify Rule R-03 (manual prior_pose untouched)
    apply_sfm_result_to_project(proj, "grp-desk", res, false);
    const Photo* p0_after = proj.find_photo("photo-0");
    check(p0_after != nullptr && p0_after->prior_pose.has_value() &&
          p0_after->prior_pose->provenance == Provenance::Manual &&
          glm::length(p0_after->prior_pose->position - manual_prior_photo0.position) < 1e-9,
          "Rule R-03 preserved: apply_sfm_result_to_project never overwrote manual prior_pose");
    check(p0_after != nullptr && p0_after->computed_pose.has_value() &&
          p0_after->computed_pose->provenance == Provenance::Computed,
          "apply_sfm_result_to_project wrote Provenance::Computed pose");
    check(proj.find_group("grp-desk")->environment.points.size() == res.triangulated_points,
          "Group environment populated with reconstructed 3D point cloud");

    // Now test Additive SfM mode (Rule R-09): add 7th camera photo-6 and run additive_only = true!
    Photo ph6;
    ph6.id = "photo-6";
    ph6.name = "DESK_006.png";
    ph6.width = W;
    ph6.height = H;
    ph6.camera_profile_id = cp.id;
    ph6.intrinsics = cp.intrinsics;
    proj.photos.push_back(std::move(ph6));
    proj.find_group("grp-desk")->photo_ids.push_back("photo-6");

    std::vector<InMemoryImageView> views7 = views6;
    views7.push_back({"photo-6", rendered_buffers[6].data(), W, H});

    SfmOptions add_opts = opts;
    add_opts.additive_only = true;
    add_opts.ba_iterations = 8;

    const SfmResult res_add = SfmEngine::reconstruct_from_rgba(proj, "grp-desk", views7, add_opts);
    std::cout << "    [Info Additive] " << res_add.summary << "\n";
    check(res_add.success && res_add.additive_used, "Additive SfM (Rule R-09) reused existing computed poses");
    check(res_add.computed_poses.count("photo-6") == 1, "Additive SfM registered newly added camera photo-6");
    check(res_add.mean_reprojection_error_px < 2.2,
          "Additive SfM mean reprojection error < 2.2 px (got " + std::to_string(res_add.mean_reprojection_error_px) + " px)");

    // ---- End-to-End Semantic Dense MVS + TSDF Mesh Reconstruction + PLY/OBJ Export ----
    apply_sfm_result_to_project(proj, "grp-desk", res_add, false);
    MvsDenseOptions mvs_opts;
    mvs_opts.max_image_dim = 220;
    mvs_opts.iterations = 3;
    const MvsDenseResult mvs_res = MvsDenseEngine::reconstruct_dense_from_rgba(proj, "grp-desk", views7, mvs_opts);
    std::cout << "    [Info Dense MVS] " << mvs_res.summary << "\n";
    check(mvs_res.success && mvs_res.dense_points.size() >= 1500,
          "Semantic PatchMatch Dense MVS produces >= 1500 oriented RGB points (got " +
          std::to_string(mvs_res.dense_points.size()) + ")");

    bool mvs_normals_ok = !mvs_res.dense_points.empty();
    bool mvs_semantic_clean = true;
    for (const auto& pt : mvs_res.dense_points) {
        if (!pt.has_normal || std::abs(glm::length(pt.normal) - 1.0f) > 0.05f ||
            !std::isfinite(pt.position.x) || !std::isfinite(pt.position.y) || !std::isfinite(pt.position.z)) {
            mvs_normals_ok = false;
            break;
        }
        if (pt.semantic_class == SemanticClass::Dynamic || pt.semantic_class == SemanticClass::Sky) {
            mvs_semantic_clean = false;
        }
    }
    check(mvs_normals_ok, "All Dense MVS points have finite positions and unit outward normals");
    check(mvs_semantic_clean, "Dense MVS enforces Rule R-05 (0 points leaked from Dynamic/Sky classes)");

    apply_mvs_dense_to_project(proj, "grp-desk", mvs_res);

    MeshReconstructOptions mesh_opts;
    mesh_opts.grid_resolution = 64;
    mesh_opts.taubin_iterations = 4;
    const MeshReconstructResult mesh_res = MeshReconstructor::reconstruct_group_mesh(proj, "grp-desk", mesh_opts);
    std::cout << "    [Info TSDF Mesh] " << mesh_res.summary << "\n";
    check(mesh_res.success && mesh_res.vertex_count >= 150 && mesh_res.triangle_count >= 200,
          "TSDF Surface Nets + Taubin smoothing produces valid colored 3D mesh (verts=" +
          std::to_string(mesh_res.vertex_count) + ", tris=" + std::to_string(mesh_res.triangle_count) + ")");
    check(mesh_res.model.preview.colors.size() == mesh_res.vertex_count &&
          mesh_res.model.preview.normals.size() == mesh_res.vertex_count,
          "Reconstructed 3D mesh carries full per-vertex RGB colors & smooth normals");

    apply_mesh_result_to_project(proj, "grp-desk", mesh_res);
    {
        const std::string dense_json = serialize_project_to_json(proj);
        auto dense_reloaded = deserialize_project_from_json(dense_json);
        check(dense_reloaded.has_value() &&
              !dense_reloaded->groups[0].models.empty() &&
              dense_reloaded->groups[0].models[0].preview.colors.size() == mesh_res.vertex_count &&
              !dense_reloaded->groups[0].environment.points.empty() &&
              dense_reloaded->groups[0].environment.points[0].has_normal,
              "JSON roundtrip preserves Dense MVS normals and colored 3D mesh vertex colors");
    }

    // Export verification (.PLY point cloud, .PLY colored mesh, .OBJ colored mesh)
    {
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const auto pc_ply = tmp_dir / "observe_test_cloud.ply";
        const auto mesh_ply = tmp_dir / "observe_test_mesh.ply";
        const auto mesh_obj = tmp_dir / "observe_test_mesh.obj";
        std::string exp_err;

        const bool ok_pc = export_point_cloud_ply(mvs_res.dense_points, pc_ply, &exp_err);
        const bool ok_mply = export_mesh_ply(mesh_res.model.preview, mesh_ply, &exp_err);
        const bool ok_mobj = export_mesh_obj(mesh_res.model.preview, mesh_obj, &exp_err);

        auto read_head = [](const std::filesystem::path& p) {
            std::ifstream ifs(p);
            std::ostringstream oss;
            std::string line;
            for (int i = 0; i < 25 && std::getline(ifs, line); ++i) oss << line << "\n";
            return oss.str();
        };
        const std::string h_pc = ok_pc ? read_head(pc_ply) : "";
        const std::string h_mply = ok_mply ? read_head(mesh_ply) : "";
        const std::string h_mobj = ok_mobj ? read_head(mesh_obj) : "";

        check(ok_pc && h_pc.find("ply\n") == 0 && h_pc.find("element vertex ") != std::string::npos,
              "Point cloud .PLY export produces valid PLY header & data");
        check(ok_mply && h_mply.find("ply\n") == 0 && h_mply.find("element face ") != std::string::npos,
              "Colored 3D mesh .PLY export produces valid vertices + faces");
        check(ok_mobj && h_mobj.find("v ") != std::string::npos,
              "Colored 3D mesh .OBJ export produces valid Wavefront OBJ");

        std::error_code ec;
        std::filesystem::remove(pc_ply, ec);
        std::filesystem::remove(mesh_ply, ec);
        std::filesystem::remove(mesh_obj, ec);
    }

    // Stress test: scrambled order + camera roll/scale changes (simulates handheld phone photos)
    std::vector<CameraPose> rolled_poses;
    for (int i = 0; i < 6; ++i) {
        const double ang = -0.65 + 0.26 * static_cast<double>(i);
        const double dist = (i % 2 == 0) ? 2.6 : 3.4; // Alternating zoom/distance (1.3x scale change!)
        CameraPose p = CameraPose::look_at({std::sin(ang) * dist, 1.45 + 0.12 * i, std::cos(ang) * dist},
                                           {0.0, 0.55, -0.4});
        // Add camera roll (-18 deg .. +18 deg) like handheld phone tilts
        const double roll_rad = glm::radians(-18.0 + 7.0 * static_cast<double>(i));
        const glm::dquat q_roll = glm::angleAxis(roll_rad, p.forward());
        p.orientation = glm::normalize(q_roll * p.orientation);
        rolled_poses.push_back(p);
    }

    Project proj_scr;
    proj_scr.id = "sfm-scrambled";
    proj_scr.camera_profiles.push_back(cp);
    Group g_scr;
    g_scr.id = "grp-scr";
    g_scr.name = "Scrambled";
    g_scr.kind = GroupKind::Atomic;
    std::vector<std::vector<unsigned char>> scr_bufs;
    std::vector<InMemoryImageView> scr_views;
    // Deliberately scramble photo insertion order: 4, 1, 5, 0, 3, 2
    const int perm[6] = {4, 1, 5, 0, 3, 2};
    for (int k = 0; k < 6; ++k) {
        const int idx = perm[k];
        scr_bufs.push_back(render_synthetic_view(scene, rolled_poses[static_cast<std::size_t>(idx)], K_gt, W, H));
        Photo ph;
        ph.id = "scr-" + std::to_string(idx);
        ph.name = "585741079741432320" + std::to_string(idx) + ".jpg";
        ph.width = W;
        ph.height = H;
        ph.camera_profile_id = cp.id;
        ph.intrinsics = cp.intrinsics;
        g_scr.photo_ids.push_back(ph.id);
        proj_scr.photos.push_back(std::move(ph));
    }
    proj_scr.groups.push_back(std::move(g_scr));
    for (int k = 0; k < 6; ++k) {
        scr_views.push_back({"scr-" + std::to_string(perm[k]), scr_bufs[static_cast<std::size_t>(k)].data(), W, H});
    }
    const SfmResult res_scr = SfmEngine::reconstruct_from_rgba(proj_scr, "grp-scr", scr_views, opts);
    std::cout << "    [Info Scrambled/Rolled] " << res_scr.summary << "\n";
    check(res_scr.success && res_scr.registered_photos >= 5,
          "Scrambled + rolled + scale-varying handheld sequence registers >= 5/6 (got " +
          std::to_string(res_scr.registered_photos) + ")");

    // Near-planar flat shelf/wall test (simulates indoor wall + plushie shelf geometry)
    const std::vector<AabbBox> wall_scene = {
        {{-2.8, -0.4, -0.05}, {2.8, 2.4, 0.05}, 808u, {0.72f, 0.68f, 0.62f}},   // Flat wall
        {{-1.1, 0.3, 0.05},   {1.1, 1.35, 0.22}, 909u, {0.42f, 0.56f, 0.78f}},  // Shallow 17cm shelf
    };
    Project proj_wall;
    proj_wall.id = "sfm-wall";
    proj_wall.camera_profiles.push_back(cp);
    Group g_wall;
    g_wall.id = "grp-wall";
    g_wall.name = "Wall";
    g_wall.kind = GroupKind::Atomic;
    std::vector<std::vector<unsigned char>> wall_bufs;
    std::vector<InMemoryImageView> wall_views;
    for (int i = 0; i < 6; ++i) {
        const double x = -1.7 + 0.68 * static_cast<double>(i);
        const CameraPose wp = CameraPose::look_at({x, 0.95 + 0.08 * (i % 2), 2.75}, {x * 0.35, 0.9, 0.05});
        wall_bufs.push_back(render_synthetic_view(wall_scene, wp, K_gt, W, H));
        Photo ph;
        ph.id = "wall-" + std::to_string(i);
        ph.name = "WALL_00" + std::to_string(i) + ".jpg";
        ph.width = W;
        ph.height = H;
        ph.camera_profile_id = cp.id;
        ph.intrinsics = cp.intrinsics;
        g_wall.photo_ids.push_back(ph.id);
        proj_wall.photos.push_back(std::move(ph));
    }
    proj_wall.groups.push_back(std::move(g_wall));
    for (int i = 0; i < 6; ++i) {
        wall_views.push_back({"wall-" + std::to_string(i), wall_bufs[static_cast<std::size_t>(i)].data(), W, H});
    }
    const SfmResult res_wall = SfmEngine::reconstruct_from_rgba(proj_wall, "grp-wall", wall_views, opts);
    std::cout << "    [Info Flat Wall/Shelf] " << res_wall.summary << "\n";
    check(res_wall.success && res_wall.registered_photos >= 5 && res_wall.mean_reprojection_error_px < 1.8,
          "Near-planar flat wall/shelf 6-view SfM registers >= 5/6 (got " +
          std::to_string(res_wall.registered_photos) + ", err=" + std::to_string(res_wall.mean_reprojection_error_px) + "px)");

    // Multi-island SfM test: 2 completely separate scenes (4 views each = 8 views) -> must reconstruct BOTH islands side-by-side!
    const std::vector<AabbBox> scene_b = {
        {{-2.0, 0.0, -1.5}, {2.0, 0.2, 0.9}, 7701u, {0.32f, 0.72f, 0.68f}},
        {{-0.9, 0.2, -0.8}, {0.8, 1.3, -0.3}, 8802u, {0.86f, 0.42f, 0.58f}},
        {{0.95, 0.2, -0.4}, {1.65, 1.0, 0.3}, 9903u, {0.92f, 0.78f, 0.25f}},
    };
    Project proj_mi;
    proj_mi.id = "sfm-multi-island";
    proj_mi.camera_profiles.push_back(cp);
    Group g_mi;
    g_mi.id = "grp-mi";
    g_mi.name = "MultiIsland";
    g_mi.kind = GroupKind::Atomic;
    std::vector<std::vector<unsigned char>> mi_bufs;
    std::vector<InMemoryImageView> mi_views;
    for (int i = 0; i < 4; ++i) {
        mi_bufs.push_back(rendered_buffers[static_cast<std::size_t>(i)]);
        Photo ph;
        ph.id = "islA-" + std::to_string(i);
        ph.name = "ISLA_" + std::to_string(i) + ".png";
        ph.width = W; ph.height = H;
        ph.camera_profile_id = cp.id;
        ph.intrinsics = cp.intrinsics;
        g_mi.photo_ids.push_back(ph.id);
        proj_mi.photos.push_back(std::move(ph));
    }
    for (int i = 0; i < 4; ++i) {
        mi_bufs.push_back(render_synthetic_view(scene_b, gt_poses[static_cast<std::size_t>(i)], K_gt, W, H));
        Photo ph;
        ph.id = "islB-" + std::to_string(i);
        ph.name = "ISLB_" + std::to_string(i) + ".png";
        ph.width = W; ph.height = H;
        ph.camera_profile_id = cp.id;
        ph.intrinsics = cp.intrinsics;
        g_mi.photo_ids.push_back(ph.id);
        proj_mi.photos.push_back(std::move(ph));
    }
    proj_mi.groups.push_back(std::move(g_mi));
    for (int i = 0; i < 4; ++i) mi_views.push_back({"islA-" + std::to_string(i), mi_bufs[static_cast<std::size_t>(i)].data(), W, H});
    for (int i = 0; i < 4; ++i) mi_views.push_back({"islB-" + std::to_string(i), mi_bufs[static_cast<std::size_t>(4 + i)].data(), W, H});

    const SfmResult res_mi = SfmEngine::reconstruct_from_rgba(proj_mi, "grp-mi", mi_views, opts);
    std::cout << "    [Info Multi-Island] " << res_mi.summary << "\n";
    check(res_mi.success && res_mi.islands.size() == 2 && res_mi.registered_photos >= 7,
          "Multi-island SfM reconstructs BOTH disconnected islands side-by-side (islands=" +
          std::to_string(res_mi.islands.size()) + ", cams=" + std::to_string(res_mi.registered_photos) + "/8)");

    apply_sfm_result_to_project(proj_mi, "grp-mi", res_mi, false);
    // Verify JSON roundtrip preserves SfmIsland metadata & EnvironmentPoint::island_id
    const std::string mi_json = serialize_project_to_json(proj_mi);
    auto mi_reloaded = deserialize_project_from_json(mi_json);
    check(mi_reloaded.has_value() && mi_reloaded->groups[0].environment.islands.size() == 2,
          "JSON roundtrip preserves SfmIsland metadata & island_id");

    // Test #InstanceId Island Stitching (3-ID exact Sim(3), 2-ID upright similarity, and 1-ID centroid snap)
    {
        Project ps;
        ps.id = "stitch-test";
        Group gs;
        gs.id = "g1";
        gs.kind = GroupKind::Atomic;

        SfmIsland ia; ia.id = "island-1"; ia.name = "Isla 1"; ia.photo_ids = {"p1"};
        SfmIsland ib; ib.id = "island-2"; ib.name = "Isla 2"; ib.photo_ids = {"p2"};
        Photo p1; p1.id = "p1"; p1.computed_pose = CameraPose::look_at({0, 1, 3}, {0, 0, 0}, Provenance::Computed);
        Photo p2; p2.id = "p2"; p2.computed_pose = CameraPose::look_at({10, 2, 5}, {10, 0, 0}, Provenance::Computed);
        ps.photos = {p1, p2};
        gs.photo_ids = {"p1", "p2"};

        // True shared landmarks in Island 1
        const glm::dvec3 a0(0.0, 0.5, 0.0), a1(2.0, 0.5, 0.0), a2(0.5, 1.5, -1.5);
        // Island 2 has scale 0.5x, rotated 90 deg around Y, shifted by (+8, +1, -3)
        const double s_inv = 0.5;
        const glm::dmat3 R_inv = so3_exp(glm::dvec3(0.0, glm::radians(-90.0), 0.0));
        const glm::dvec3 t_inv(8.0, 1.0, -3.0);
        const glm::dvec3 b0 = s_inv * (R_inv * a0) + t_inv;
        const glm::dvec3 b1 = s_inv * (R_inv * a1) + t_inv;
        const glm::dvec3 b2 = s_inv * (R_inv * a2) + t_inv;

        auto add_pt = [&](const glm::dvec3& pos, const std::string& isl, const std::string& iid) {
            EnvironmentPoint ep;
            ep.position = pos;
            ep.semantic_class = SemanticClass::Identified;
            ep.island_id = isl;
            ep.instance_id = iid;
            gs.environment.points.push_back(ep);
        };
        add_pt(a0, "island-1", "mesa"); add_pt(a1, "island-1", "monitor"); add_pt(a2, "island-1", "panda");
        add_pt(b0, "island-2", "mesa"); add_pt(b1, "island-2", "monitor"); add_pt(b2, "island-2", "panda");
        gs.environment.islands = {ia, ib};
        ps.groups.push_back(gs);

        // 3-ID Sim(3) stitch
        Project ps3 = ps;
        IslandStitchOptions so3; so3.island_a_id = "island-1"; so3.island_b_id = "island-2";
        const auto sr3 = stitch_sfm_islands_by_instance_ids(ps3, "g1", so3);
        double max_stitch_err = 0.0;
        for (const auto& pt : ps3.groups[0].environment.points) {
            if (pt.instance_id == "mesa") max_stitch_err = std::max(max_stitch_err, glm::length(pt.position - a0));
            if (pt.instance_id == "monitor") max_stitch_err = std::max(max_stitch_err, glm::length(pt.position - a1));
            if (pt.instance_id == "panda") max_stitch_err = std::max(max_stitch_err, glm::length(pt.position - a2));
        }
        check(sr3.success && sr3.merged && sr3.method == "sim3_3ids" &&
              ps3.groups[0].environment.islands.size() == 1 && max_stitch_err < 1e-4,
              "3-#InstanceId Sim(3) island stitch recovers exact alignment (err=" + std::to_string(max_stitch_err) + "m)");

        // 2-ID Upright Similarity stitch
        Project ps2 = ps;
        IslandStitchOptions so2; so2.island_a_id = "island-1"; so2.island_b_id = "island-2";
        so2.shared_instance_ids = {"mesa", "monitor"};
        const auto sr2 = stitch_sfm_islands_by_instance_ids(ps2, "g1", so2);
        double err2 = 0.0;
        for (const auto& pt : ps2.groups[0].environment.points) {
            if (pt.instance_id == "mesa") err2 = std::max(err2, glm::length(pt.position - a0));
            if (pt.instance_id == "monitor") err2 = std::max(err2, glm::length(pt.position - a1));
        }
        check(sr2.success && sr2.merged && sr2.method == "upright_2ids" &&
              std::abs(sr2.scale - 2.0) < 1e-4 && err2 < 1e-4,
              "2-#InstanceId Upright island stitch recovers exact scale, yaw & position");

        // 1-ID Centroid snap (keeps Island B separate for quick Gizmo rotation/scale)
        Project ps1 = ps;
        IslandStitchOptions so1; so1.island_a_id = "island-1"; so1.island_b_id = "island-2";
        so1.shared_instance_ids = {"mesa"};
        so1.keep_separate_on_single_id = true;
        const auto sr1 = stitch_sfm_islands_by_instance_ids(ps1, "g1", so1);
        check(sr1.success && !sr1.merged && sr1.method == "centroid_1id" &&
              ps1.groups[0].environment.islands.size() == 2,
              "1-#InstanceId centroid snap aligns object and keeps island ready for Gizmo spin");
    }

    // Test 1: Empirical-spacing SOR preserves >= 90% of valid coarse-spaced surface points (regression check for swiss-cheese holes!)
    {
        std::vector<EnvironmentPoint> coarse_wall;
        // 30x20 grid spaced at 0.05m (600 clean points) + 8 floating outliers far away
        for (int iy = 0; iy < 20; ++iy) {
            for (int ix = 0; ix < 30; ++ix) {
                EnvironmentPoint ep;
                ep.position = {ix * 0.05, iy * 0.05, 0.0};
                ep.color = {0.2f + 0.02f * ix, 0.6f, 0.8f};
                ep.normal = {0.0f, 0.0f, 1.0f};
                ep.has_normal = true;
                coarse_wall.push_back(ep);
            }
        }
        for (int k = 0; k < 8; ++k) {
            EnvironmentPoint out_pt;
            out_pt.position = {0.2 * k, 0.2 * k, 0.9 + 0.1 * k};
            out_pt.color = {1.0f, 0.0f, 0.0f};
            out_pt.normal = {0.0f, 0.0f, 1.0f};
            out_pt.has_normal = true;
            coarse_wall.push_back(out_pt);
        }
        MeshReconstructOptions mopts;
        mopts.grid_resolution = 160; // Finer voxel_size (0.009m) than 0.05m point spacing!
        mopts.filter_outliers = true;
        const MeshReconstructResult mres = MeshReconstructor::reconstruct_from_points(
            coarse_wall, {{0.75, 0.5, 2.0}}, mopts);
        check(mres.success && mres.input_points_used >= 560 && mres.triangle_count >= 500,
              "Empirical-spacing SOR preserves valid coarse surfaces at high TSDF resolution (kept=" +
              std::to_string(mres.input_points_used) + "/600, -noise=" + std::to_string(mres.outliers_removed) +
              ", tris=" + std::to_string(mres.triangle_count) + ")");
    }

    // Test 2: Colored Trimmed Sim(3) ICP island alignment (partial overlap + scale + yaw + translation!)
    {
        Project picp;
        picp.id = "icp-test";
        Group gicp;
        gicp.id = "g1";
        gicp.kind = GroupKind::Atomic;

        SfmIsland ia; ia.id = "island-1"; ia.name = "Isla 1"; ia.photo_ids = {"pa"};
        SfmIsland ib; ib.id = "island-2"; ib.name = "Isla 2"; ib.photo_ids = {"pb"};
        Photo pa; pa.id = "pa"; pa.computed_pose = CameraPose::look_at({0.0, 1.0, 2.5}, {0.0, 0.5, 0.0}, Provenance::Computed);

        // True transform from Island B -> Island A: scale=1.25, yaw=+60deg, shift=(-4.5, -0.2, +0.4)
        const double s_b_to_a = 1.25;
        const glm::dmat3 R_b_to_a = so3_exp(glm::dvec3(0.0, glm::radians(60.0), 0.0));
        const glm::dvec3 t_b_to_a(-4.5, -0.2, 0.4);
        const glm::dmat3 R_a_to_b = glm::transpose(R_b_to_a);
        const double s_a_to_b = 1.0 / s_b_to_a;

        Photo pb; pb.id = "pb";
        pb.computed_pose = CameraPose::look_at(
            s_a_to_b * (R_a_to_b * (glm::dvec3(0.4, 1.0, 2.5) - t_b_to_a)),
            s_a_to_b * (R_a_to_b * (glm::dvec3(0.4, 0.5, 0.0) - t_b_to_a)),
            Provenance::Computed);
        picp.photos = {pa, pb};
        gicp.photo_ids = {"pa", "pb"};

        // Build colored L-shaped desk + wall in Island A (200 pts), and overlapping sub-region (120 pts) transformed into Island B!
        for (int ix = -10; ix <= 10; ++ix) {
            for (int iz = -6; iz <= 6; ++iz) {
                EnvironmentPoint p;
                const bool wall = (iz <= -4);
                p.position = wall ? glm::dvec3(ix * 0.12, (iz + 6) * 0.15 + 0.1, -0.6)
                                  : glm::dvec3(ix * 0.12, 0.1, iz * 0.12);
                p.color = wall ? glm::vec3(0.85f, 0.84f, 0.80f)
                               : (ix < 0 ? glm::vec3(0.20f, 0.78f, 0.35f) : glm::vec3(0.18f, 0.55f, 0.90f));
                p.normal = wall ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
                p.has_normal = true;
                p.island_id = "island-1";
                gicp.environment.points.push_back(p);

                // Island B covers the right/back overlap region (ix >= -2)
                if (ix >= -2) {
                    EnvironmentPoint qb = p;
                    qb.position = s_a_to_b * (R_a_to_b * (p.position - t_b_to_a));
                    qb.normal = glm::vec3(R_a_to_b * glm::dvec3(p.normal));
                    qb.island_id = "island-2";
                    gicp.environment.points.push_back(qb);
                }
            }
        }
        gicp.environment.islands = {ia, ib};
        picp.groups.push_back(gicp);

        IslandIcpOptions iopts;
        iopts.island_a_id = "island-1";
        iopts.island_b_id = "island-2";
        iopts.use_current_position = false;
        iopts.allow_scale = true;
        iopts.merge_after = true;

        const IslandStitchResult ires = align_sfm_islands_icp(picp, "g1", iopts);
        const double scale_err = std::abs(ires.scale - s_b_to_a);
        const double cam_err = glm::length(picp.find_photo("pb")->computed_pose->position - glm::dvec3(0.4, 1.0, 2.5));
        std::cout << "    [Info Colored ICP] " << ires.summary << " (cam_err=" << cam_err << "m)\n";
        check(ires.success && ires.merged && picp.groups[0].environment.islands.size() == 1 &&
              scale_err < 0.08 && cam_err < 0.12,
              "Global Multi-Yaw Colored Trimmed Sim(3) ICP aligns partial-overlap island (cam_err=" +
              std::to_string(cam_err) + "m, scale=" + std::to_string(ires.scale) + ")");
    }

    // Test 3: Radial distortion roundtrip + analytical Jacobian + Blind Self-Calibration (wrong EXIF focal + phone barrel k1=-0.18) + Undistorted Dense MVS!
    {
        const IntrinsicsMatrix K_d{500.0, 500.0, 250.0, 200.0, -0.22, 0.06};
        const glm::dvec3 Xc(0.45, -0.32, -1.25);
        const glm::dvec2 px = K_d.project_cam(Xc);
        const glm::dvec2 un = K_d.pixel_to_norm(px);
        const glm::dvec2 true_n(Xc.x / (-Xc.z), Xc.y / (-Xc.z));
        check(glm::length(un - true_n) < 1e-8,
              "IntrinsicsMatrix radial distortion project_cam <-> pixel_to_norm exact roundtrip");

        double Jp[2][3];
        K_d.project_jacobian_cam(Xc, Jp);
        double max_j_err = 0.0;
        const double eps = 1e-6;
        for (int a = 0; a < 3; ++a) {
            glm::dvec3 xp = Xc, xm = Xc;
            xp[a] += eps; xm[a] -= eps;
            const glm::dvec2 fd = (K_d.project_cam(xp) - K_d.project_cam(xm)) / (2.0 * eps);
            max_j_err = std::max(max_j_err, std::abs(Jp[0][a] - fd.x));
            max_j_err = std::max(max_j_err, std::abs(Jp[1][a] - fd.y));
        }
        check(max_j_err < 1e-4, "IntrinsicsMatrix analytical distorted Jacobian matches finite differences");

        // Render 6 views with true phone barrel lens distortion k1=-0.18, k2=0.04 and focal=560px (on 640x480),
        // but initialize SfM with WRONG focal=470px (-16%) and k1=0, k2=0 (simulates EXIF-stripped Telegram photos!)
        const IntrinsicsMatrix K_true{560.0, 560.0, 0.5 * W, 0.5 * H, -0.18, 0.04};
        Project p_dist;
        p_dist.id = "dist-calib";
        CameraProfile cp_wrong;
        cp_wrong.id = "cam-phone-wrong";
        cp_wrong.make_model = "Phone NoEXIF";
        cp_wrong.ref_width = W;
        cp_wrong.ref_height = H;
        cp_wrong.shared_calibration = true;
        cp_wrong.intrinsics.focal_length_px = 470.0; // Intentionally wrong (-16%)!
        cp_wrong.intrinsics.cx = 0.5 * W;
        cp_wrong.intrinsics.cy = 0.5 * H;
        cp_wrong.intrinsics.k1 = 0.0;
        cp_wrong.intrinsics.k2 = 0.0;
        p_dist.camera_profiles.push_back(cp_wrong);

        Group g_dist;
        g_dist.id = "grp-dist";
        g_dist.name = "Distorted";
        g_dist.kind = GroupKind::Atomic;
        std::vector<std::vector<unsigned char>> dbufs;
        std::vector<InMemoryImageView> dviews;
        for (int i = 0; i < 6; ++i) {
            dbufs.push_back(render_synthetic_view(scene, rolled_poses[static_cast<std::size_t>(i)], K_true, W, H));
            Photo ph;
            ph.id = "dist-" + std::to_string(i);
            ph.name = "DIST_" + std::to_string(i) + ".jpg";
            ph.width = W; ph.height = H;
            ph.camera_profile_id = cp_wrong.id;
            ph.intrinsics = cp_wrong.intrinsics;
            g_dist.photo_ids.push_back(ph.id);
            p_dist.photos.push_back(std::move(ph));
        }
        p_dist.groups.push_back(std::move(g_dist));
        for (int i = 0; i < 6; ++i) {
            dviews.push_back({"dist-" + std::to_string(i), dbufs[static_cast<std::size_t>(i)].data(), W, H});
        }

        SfmOptions dopts = opts;
        dopts.enable_focal_refinement = true;
        dopts.enable_distortion_refinement = true;
        dopts.ba_iterations = 24;
        const SfmResult dres = SfmEngine::reconstruct_from_rgba(p_dist, "grp-dist", dviews, dopts);
        const double rec_f = dres.refined_profile_focals_px.count(cp_wrong.id) ? dres.refined_profile_focals_px.at(cp_wrong.id) : 0.0;
        const double rec_k1 = dres.refined_profile_k1.count(cp_wrong.id) ? dres.refined_profile_k1.at(cp_wrong.id) : 0.0;
        const double rec_k2 = dres.refined_profile_k2.count(cp_wrong.id) ? dres.refined_profile_k2.at(cp_wrong.id) : 0.0;
        std::cout << "    [Info Self-Calib] " << dres.summary
                  << " | f=" << rec_f << " (gt 560), k1=" << rec_k1 << " (gt -0.18), k2=" << rec_k2 << "\n";
        check(dres.success && dres.registered_photos == 6 && dres.mean_reprojection_error_px < 0.70,
              "Distorted 6-view SfM registers 6/6 with sub-pixel error (err=" +
              std::to_string(dres.mean_reprojection_error_px) + " px)");
        check(std::abs(rec_f - 560.0) / 560.0 < 0.06 && rec_k1 < -0.11 && std::abs(rec_k1 - (-0.18)) < 0.07,
              "Joint BA self-calibrates BOTH wrong focal & barrel distortion k1 (f=" +
              std::to_string(rec_f) + ", k1=" + std::to_string(rec_k1) + ")");

        // Apply calibrated intrinsics (f, k1, k2) and run undistorted Dense MVS on the barrel-distorted images!
        const double orig_focal_mm = p_dist.camera_profiles[0].focal_mm;
        apply_sfm_result_to_project(p_dist, "grp-dist", dres, false);
        check(std::abs(p_dist.camera_profiles[0].focal_mm - orig_focal_mm) < 1e-9,
              "apply_sfm_result_to_project preserves EXIF focal_mm key while updating calibrated focal_length_px");

        MvsDenseOptions dmvs_opts;
        dmvs_opts.max_image_dim = 220;
        dmvs_opts.iterations = 3;
        const MvsDenseResult dmvs = MvsDenseEngine::reconstruct_dense_from_rgba(p_dist, "grp-dist", dviews, dmvs_opts);
        std::cout << "    [Info Undistorted MVS] " << dmvs.summary << "\n";
        check(dmvs.success && dmvs.dense_points.size() >= 2000,
              "Undistorted Dense MVS reconstructs clean cloud from barrel-distorted views (pts=" +
              std::to_string(dmvs.dense_points.size()) + ")");

        // Test 4: Spatial Uniform Voxel Coarsening cap regression (must preserve outer scene coverage under tight cap!)
        auto x_span_of = [](const std::vector<EnvironmentPoint>& pts) {
            if (pts.empty()) return 0.0;
            double lo = 1e30, hi = -1e30;
            for (const auto& p : pts) {
                lo = std::min(lo, p.position.x);
                hi = std::max(hi, p.position.x);
            }
            return hi - lo;
        };
        const double uncapped_x_span = x_span_of(dmvs.dense_points);
        MvsDenseOptions cap_opts = dmvs_opts;
        cap_opts.max_output_points = 900;
        const MvsDenseResult dmvs_cap = MvsDenseEngine::reconstruct_dense_from_rgba(p_dist, "grp-dist", dviews, cap_opts);
        const double capped_x_span = x_span_of(dmvs_cap.dense_points);
        check(dmvs_cap.success && dmvs_cap.dense_points.size() <= 900 && dmvs_cap.dense_points.size() >= 450 &&
              capped_x_span >= uncapped_x_span * 0.85,
              "Spatial MVS voxel coarsening preserves >= 85% outer spatial span under tight cap (pts=" +
              std::to_string(dmvs_cap.dense_points.size()) + ", span=" + std::to_string(capped_x_span) +
              "/" + std::to_string(uncapped_x_span) + ")");
    }

    // Test 5: Thin double-sided wall & boundary-pinned Taubin smoothing regression (no opposing-normal collapse, no rim shrinkage!)
    {
        std::vector<EnvironmentPoint> thin_pts;
        // Thin 4cm vertical slab (1.2m x 0.8m) with front (+Z, red) and back (-Z, blue) faces
        for (int iy = 0; iy <= 24; ++iy) {
            for (int ix = 0; ix <= 36; ++ix) {
                const double x = -0.6 + ix * (1.2 / 36.0);
                const double y = 0.0 + iy * (0.8 / 24.0);
                EnvironmentPoint pf;
                pf.position = {x, y, +0.02};
                pf.normal = {0.0f, 0.0f, 1.0f};
                pf.has_normal = true;
                pf.color = {0.90f, 0.15f, 0.15f};
                thin_pts.push_back(pf);

                EnvironmentPoint pb;
                pb.position = {x, y, -0.02};
                pb.normal = {0.0f, 0.0f, -1.0f};
                pb.has_normal = true;
                pb.color = {0.15f, 0.25f, 0.90f};
                thin_pts.push_back(pb);
            }
        }
        MeshReconstructOptions mopts;
        mopts.grid_resolution = 80;
        mopts.taubin_iterations = 10;
        mopts.filter_outliers = true;
        mopts.reestimate_coherent_normals = true;
        const MeshReconstructResult mres = MeshReconstructor::reconstruct_from_points(
            thin_pts, {{0.0, 0.4, 2.0}, {0.0, 0.4, -2.0}}, mopts);
        float min_x = 1e30f, max_x = -1e30f;
        for (const auto& v : mres.model.preview.vertices) {
            min_x = std::min(min_x, v.x);
            max_x = std::max(max_x, v.x);
        }
        const float span_x = max_x - min_x;
        check(mres.success && mres.triangle_count >= 400 && span_x >= 1.10f,
              "Thin double-sided wall survives PCA/TSDF without normal cancellation or Taubin rim shrinkage (tris=" +
              std::to_string(mres.triangle_count) + ", span_x=" + std::to_string(span_x) + "/1.20m)");
    }

    // Test 6: Sparse 8x8x8 Voxel-Brick TSDF outdoor-span tightening (wide 16m AABB must keep fine hero resolution!)
    {
        std::vector<EnvironmentPoint> outdoor_pts;
        // Dense hero monument (1.2m x 1.2m curved wall, 1.5cm spacing = ~6400 pts) + sparse park perimeter at +-8m (400 pts)
        // Replicate enough points (>= 26k total) so the automatic outdoor-span voxel tightening kicks in!
        for (int iy = 0; iy < 160; ++iy) {
            for (int ix = 0; ix < 160; ++ix) {
                const double u = static_cast<double>(ix) / 159.0;
                const double v = static_cast<double>(iy) / 159.0;
                const double x = -0.6 + 1.2 * u;
                const double y = 0.0 + 1.2 * v;
                const double z = 0.08 * std::sin(u * 3.1415926535) * std::sin(v * 3.1415926535);
                EnvironmentPoint ep;
                ep.position = {x, y, z};
                ep.normal = {0.0f, 0.0f, 1.0f};
                ep.has_normal = true;
                ep.color = {0.55f + 0.2f * static_cast<float>(u), 0.48f, 0.36f};
                outdoor_pts.push_back(ep);
            }
        }
        // Distant park ground strip spanning X in [-8m, +8m] (16m total span!)
        for (int ix = -40; ix <= 40; ++ix) {
            for (int iz = 0; iz < 6; ++iz) {
                EnvironmentPoint g;
                g.position = {ix * 0.2, 0.0, 0.5 + iz * 0.2};
                g.normal = {0.0f, 1.0f, 0.0f};
                g.has_normal = true;
                g.color = {0.42f, 0.50f, 0.34f};
                g.semantic_class = SemanticClass::Ground;
                outdoor_pts.push_back(g);
            }
        }
        MeshReconstructOptions sopts;
        sopts.grid_resolution = 160;
        sopts.taubin_iterations = 4;
        sopts.filter_outliers = true;
        sopts.reestimate_coherent_normals = false;
        const MeshReconstructResult sres = MeshReconstructor::reconstruct_from_points(
            outdoor_pts, {{0.0, 0.8, 3.0}, {-4.0, 1.2, 3.0}, {4.0, 1.2, 3.0}}, sopts);
        check(sres.success && sres.voxel_size < 0.045f && sres.triangle_count >= 5000,
              "Sparse 8x8x8 TSDF tightens outdoor voxel size on 16m span (voxel=" +
              std::to_string(sres.voxel_size) + "m, tris=" + std::to_string(sres.triangle_count) + ")");
    }

    // Test 7: UV Photographic Texture Atlas Baker + Rule R-05 + JSON roundtrip + OBJ/MTL/PNG export
    {
        // Build a simple calibrated 2-camera scene viewing a textured quad mesh in front of the cameras
        Project pt;
        pt.id = "tex-test";
        pt.name = "Texture Test";
        Group gt;
        gt.id = "grp-tex";
        gt.name = "Grupo Tex";
        gt.kind = GroupKind::Atomic;

        const int tw = 320, th = 240;
        const IntrinsicsMatrix Kt{300.0, 300.0, 160.0, 120.0};
        CameraPose c0 = CameraPose::look_at({-0.5, 0.5, 2.2}, {0.0, 0.5, 0.0}, Provenance::Computed);
        CameraPose c1 = CameraPose::look_at({+0.5, 0.5, 2.2}, {0.0, 0.5, 0.0}, Provenance::Computed);

        auto make_photo = [&](const std::string& pid, const CameraPose& cp) {
            Photo ph;
            ph.id = pid;
            ph.name = pid + ".jpg";
            ph.width = tw;
            ph.height = th;
            ph.intrinsics.focal_length_px = Kt.fx;
            ph.intrinsics.cx = Kt.cx;
            ph.intrinsics.cy = Kt.cy;
            ph.computed_pose = cp;
            return ph;
        };
        pt.photos.push_back(make_photo("tp0", c0));
        pt.photos.push_back(make_photo("tp1", c1));
        gt.photo_ids = {"tp0", "tp1"};

        // Subdivided 10x10 front-facing mesh in [-0.6, +0.6] x [0, 1.0] at z=0
        MeshPreview qmesh;
        const int gn = 10;
        for (int iy = 0; iy <= gn; ++iy) {
            for (int ix = 0; ix <= gn; ++ix) {
                const float u = static_cast<float>(ix) / static_cast<float>(gn);
                const float v = static_cast<float>(iy) / static_cast<float>(gn);
                qmesh.vertices.emplace_back(-0.6f + 1.2f * u, 1.0f * v, 0.0f);
                qmesh.normals.emplace_back(0.0f, 0.0f, 1.0f);
                qmesh.colors.emplace_back(0.5f, 0.5f, 0.5f);
            }
        }
        for (int iy = 0; iy < gn; ++iy) {
            for (int ix = 0; ix < gn; ++ix) {
                const std::uint32_t a = static_cast<std::uint32_t>(iy * (gn + 1) + ix);
                const std::uint32_t b = a + 1;
                const std::uint32_t c = a + static_cast<std::uint32_t>(gn + 1);
                const std::uint32_t d = c + 1;
                qmesh.indices.push_back(a); qmesh.indices.push_back(b); qmesh.indices.push_back(d);
                qmesh.indices.push_back(a); qmesh.indices.push_back(d); qmesh.indices.push_back(c);
            }
        }
        ModelAsset ma;
        ma.id = "mesh-reconstructed";
        ma.name = "Malla Base";
        ma.preview = qmesh;
        gt.models.push_back(ma);
        pt.groups.push_back(gt);

        // Two colorful synthetic checkerboard photos
        std::vector<unsigned char> img0(static_cast<std::size_t>(tw) * th * 4, 255);
        std::vector<unsigned char> img1(static_cast<std::size_t>(tw) * th * 4, 255);
        for (int y = 0; y < th; ++y) {
            for (int x = 0; x < tw; ++x) {
                const std::size_t o = (static_cast<std::size_t>(y) * tw + x) * 4;
                const bool chk = (((x / 16) + (y / 16)) & 1) != 0;
                img0[o + 0] = chk ? 220 : 40;
                img0[o + 1] = chk ? 80  : 190;
                img0[o + 2] = 60;
                img1[o + 0] = chk ? 210 : 50;
                img1[o + 1] = chk ? 90  : 185;
                img1[o + 2] = 75;
            }
        }
        std::vector<InMemoryImageView> tviews = {
            {"tp0", img0.data(), tw, th},
            {"tp1", img1.data(), tw, th}
        };

        std::error_code tec;
        const auto tmp_dir = std::filesystem::temp_directory_path(tec) / "observe_tex_unit_test";
        std::filesystem::create_directories(tmp_dir, tec);
        const auto out_png = tmp_dir / "unit_albedo.png";
        const auto out_obj = tmp_dir / "unit_mesh.obj";
        const auto out_mtl = tmp_dir / "unit_mesh.mtl";

        TextureBakeOptions topts;
        topts.atlas_size = 512;
        topts.max_photo_dim = 320;
        const TextureBakeResult tres = MeshTextureBaker::bake_mesh_texture_from_rgba(
            pt, "grp-tex", qmesh, tviews, out_png, topts);
        check(tres.success && tres.textured_triangles == qmesh.indices.size() / 3 &&
              tres.textured_mesh.uvs.size() == tres.textured_mesh.vertices.size() &&
              std::filesystem::exists(out_png, tec),
              "MeshTextureBaker projects all triangles into PNG UV atlas (" + tres.summary + ")");

        apply_texture_bake_to_project(pt, "grp-tex", tres);
        const std::string jstr = serialize_project_to_json(pt);
        const auto pt_rt = deserialize_project_from_json(jstr);
        check(pt_rt.has_value() && !pt_rt->groups.empty() && !pt_rt->groups[0].models.empty() &&
              pt_rt->groups[0].models[0].preview.uvs.size() == tres.textured_mesh.uvs.size() &&
              !pt_rt->groups[0].models[0].preview.texture_path.empty(),
              "JSON serialization roundtrip preserves preview_uvs and preview_texture_path");

        std::string oerr;
        const bool obj_ok = export_mesh_obj(pt.groups[0].models[0].preview, out_obj, &oerr, tmp_dir);
        std::string obj_head, mtl_text;
        if (std::ifstream ifs(out_obj); ifs.is_open()) {
            std::ostringstream ss; ss << ifs.rdbuf(); obj_head = ss.str();
        }
        if (std::ifstream ifs(out_mtl); ifs.is_open()) {
            std::ostringstream ss; ss << ifs.rdbuf(); mtl_text = ss.str();
        }
        check(obj_ok && obj_head.find("mtllib unit_mesh.mtl") != std::string::npos &&
              obj_head.find("\nvt ") != std::string::npos &&
              mtl_text.find("map_Kd unit_albedo.png") != std::string::npos,
              "export_mesh_obj emits textured .OBJ + .MTL + map_Kd .PNG cleanly");

        std::filesystem::remove_all(tmp_dir, tec);
    }

    // Test 8: Negative-k2 radial distortion fold-back guard (prevents 60-80 deg off-axis rays folding back into image center!)
    {
        const IntrinsicsMatrix K_neg_k2{2172.0, 2172.0, 960.0, 1280.0, 0.1387, -0.1842};
        // Valid in-FOV point near corner (r^2 ~ 0.32) must remain inside FOV and match exact polynomial
        const glm::dvec3 X_in(0.35, 0.42, -1.0);
        const glm::dvec2 p_in = K_neg_k2.project_cam(X_in);
        check(K_neg_k2.is_in_fov_cam(X_in, 1920, 2560) &&
              p_in.x > 0.0 && p_in.x < 1920.0 && p_in.y > 0.0 && p_in.y < 2560.0,
              "Valid in-FOV point passes monotonicity-guarded projection cleanly");

        // Extreme off-axis point at r^2 = 2.74 (where raw 1 + k1*r^2 + k2*r^4 < 0!) MUST be rejected and project outside image!
        const glm::dvec3 X_fold(1.50, 0.70, -1.0);
        const glm::dvec2 p_fold = K_neg_k2.project_cam(X_fold);
        check(!K_neg_k2.is_in_fov_cam(X_fold, 1920, 2560) &&
              (p_fold.x < 0.0 || p_fold.x >= 1920.0 || p_fold.y < 0.0 || p_fold.y >= 2560.0),
              "Off-axis negative-k2 ray never folds back inside image (u=" + std::to_string(p_fold.x) +
              ", v=" + std::to_string(p_fold.y) + ")");
    }
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc >= 3 && std::string(argv[1]) == "--bench-folder") {
        const auto folder = observe::core::path_from_utf8(argv[2]);
        const auto out_json = (argc >= 4)
            ? observe::core::path_from_utf8(argv[3])
            : (folder.parent_path() / "reconstructed.observe.json");
        const std::string quality = (argc >= 5) ? std::string(argv[4]) : "high";

        auto probe_jpeg_dims = [](const std::filesystem::path& p, int& w, int& h) -> bool {
            std::ifstream ifs(p, std::ios::binary);
            if (!ifs.is_open()) return false;
            std::uint8_t sig[2]{};
            if (!ifs.read(reinterpret_cast<char*>(sig), 2) || sig[0] != 0xFF || sig[1] != 0xD8) return false;
            while (ifs.good()) {
                int c = ifs.get();
                if (c == EOF) break;
                if (c != 0xFF) continue;
                while ((c = ifs.get()) == 0xFF) {}
                if (c == EOF || c == 0xD9 || c == 0xDA) break;
                if (c == 0x01 || (c >= 0xD0 && c <= 0xD8)) continue;
                const int b0 = ifs.get(), b1 = ifs.get();
                if (b0 == EOF || b1 == EOF) break;
                const std::uint16_t len = static_cast<std::uint16_t>((b0 << 8) | b1);
                if (len < 2) break;
                if ((c >= 0xC0 && c <= 0xC3) || (c >= 0xC5 && c <= 0xC7) ||
                    (c >= 0xC9 && c <= 0xCB) || (c >= 0xCD && c <= 0xCF)) {
                    std::uint8_t sof[5]{};
                    if (ifs.read(reinterpret_cast<char*>(sof), 5)) {
                        h = (sof[1] << 8) | sof[2];
                        w = (sof[3] << 8) | sof[4];
                        return (w > 0 && h > 0);
                    }
                    break;
                }
                ifs.seekg(static_cast<std::streamoff>(len - 2), std::ios::cur);
            }
            return false;
        };

        std::vector<std::filesystem::path> files;
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator(folder, ec)) {
            if (ec || !e.is_regular_file()) continue;
            std::string ext = e.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        if (files.size() < 2) {
            std::cerr << "[BENCH-FOLDER ERROR] Need >= 2 images in " << observe::core::path_to_utf8(folder) << "\n";
            return 1;
        }

        const std::filesystem::path abs_out_dir = std::filesystem::weakly_canonical(out_json.parent_path(), ec);
        const std::filesystem::path abs_folder = std::filesystem::weakly_canonical(folder, ec);
        const std::string ds_name = observe::core::path_to_utf8(abs_folder.parent_path().filename());

        Project proj;
        proj.id = "proj-" + (ds_name.empty() ? std::string("bench") : ds_name);
        proj.name = ds_name.empty() ? std::string("Benchmark") : ds_name;
        proj.root_directory = observe::core::path_to_utf8(abs_out_dir);
        Group grp;
        grp.id = "grp-01";
        grp.name = "Grupo 1";
        grp.kind = GroupKind::Atomic;
        {
            std::error_code rec;
            const auto rel_f = std::filesystem::relative(abs_folder, abs_out_dir, rec);
            grp.folder_path = (!rec && !rel_f.empty() && rel_f.native()[0] != '.')
                ? observe::core::path_to_utf8(rel_f)
                : observe::core::path_to_utf8(abs_folder);
        }

        for (const auto& fp : files) {
            Photo ph;
            ph.id = "photo-" + std::to_string(proj.photos.size() + 1);
            ph.name = observe::core::path_to_utf8(fp.filename());
            {
                std::error_code rec;
                const auto abs_fp = std::filesystem::weakly_canonical(fp, rec);
                const auto rel_fp = std::filesystem::relative(abs_fp, abs_out_dir, rec);
                ph.file_path = (!rec && !rel_fp.empty() && rel_fp.native()[0] != '.')
                    ? observe::core::path_to_utf8(rel_fp)
                    : observe::core::path_to_utf8(abs_fp);
            }
            ph.capture_session_id = "session-grp-01";
            int w = 1920, h = 1080;
            const bool probed = probe_jpeg_dims(fp, w, h);
            ph.width = w;
            ph.height = h;
            const ExifMetadata exif = read_jpeg_exif_file(fp);
            if (probed && (exif.orientation == 6 || exif.orientation == 8)) std::swap(ph.width, ph.height);
            CameraProfile& cp = proj.find_or_create_camera_profile_from_exif(exif, ph.width, ph.height);
            ph.camera_profile_id = cp.id;
            ph.intrinsics = cp.intrinsics;
            grp.photo_ids.push_back(ph.id);
            proj.photos.push_back(std::move(ph));
        }
        proj.groups.push_back(std::move(grp));

        std::cout << "[BENCH] Loaded " << proj.photos.size() << " photos ("
                  << proj.camera_profiles.size() << " EXIF camera profile(s)):\n";
        for (const auto& cp : proj.camera_profiles) {
            std::cout << "  Profile [" << cp.id << "]: " << cp.make_model << " "
                      << cp.ref_width << "x" << cp.ref_height << " focal_mm=" << cp.focal_mm
                      << " f_px=" << cp.intrinsics.focal_length_px << "\n";
        }

        SfmOptions sfm_opts;
        const SfmResult sfm_res = SfmEngine::reconstruct_group(proj, "grp-01", out_json.parent_path(), sfm_opts);
        for (const auto& l : sfm_res.logs) std::cout << "[SfM] " << l << "\n";
        if (!sfm_res.success) {
            std::cerr << "[SfM ERROR] " << sfm_res.error << "\n";
            return 1;
        }
        apply_sfm_result_to_project(proj, "grp-01", sfm_res, false);

        MvsDenseOptions mvs_opts;
        if (quality == "fast") {
            mvs_opts.max_image_dim = 400; mvs_opts.max_output_points = 140000; mvs_opts.iterations = 3;
        } else if (quality == "ultra") {
            mvs_opts.max_image_dim = 720; mvs_opts.max_output_points = 350000; mvs_opts.iterations = 4;
        } else {
            mvs_opts.max_image_dim = 540; mvs_opts.max_output_points = 240000; mvs_opts.iterations = 3;
        }
        const MvsDenseResult mvs_res = MvsDenseEngine::reconstruct_dense_group(proj, "grp-01", out_json.parent_path(), mvs_opts);
        for (const auto& l : mvs_res.logs) std::cout << "[MVS] " << l << "\n";
        if (mvs_res.success) {
            apply_mvs_dense_to_project(proj, "grp-01", mvs_res);
        }

        MeshReconstructOptions mesh_opts;
        mesh_opts.grid_resolution = 176;
        mesh_opts.taubin_iterations = 8;
        const MeshReconstructResult mesh_res = MeshReconstructor::reconstruct_group_mesh(proj, "grp-01", mesh_opts);
        for (const auto& l : mesh_res.logs) std::cout << "[Mesh] " << l << "\n";
        if (mesh_res.success) {
            apply_mesh_result_to_project(proj, "grp-01", mesh_res);
        }

        bool tex_ok = false;
        if (mesh_res.success) {
            TextureBakeOptions tex_opts;
            tex_opts.atlas_size = 2048;
            tex_opts.max_photo_dim = 1600;
            const std::filesystem::path out_png = out_json.parent_path() /
                (observe::core::path_to_utf8(out_json.stem()) + "_albedo.png");
            const TextureBakeResult tex_res = MeshTextureBaker::bake_group_mesh_texture(
                proj, "grp-01", out_json.parent_path(), out_png, tex_opts);
            for (const auto& l : tex_res.logs) std::cout << "[Texture] " << l << "\n";
            if (!tex_res.success) {
                std::cerr << "[Texture ERROR] " << tex_res.error << "\n";
            } else {
                apply_texture_bake_to_project(proj, "grp-01", tex_res);
                tex_ok = true;
            }
        }

        std::string err;
        if (save_project_file(proj, out_json, &err)) {
            std::cout << "[BENCH] Saved Observe project: " << observe::core::path_to_utf8(out_json) << "\n";
        } else {
            std::cerr << "[BENCH ERROR] Save failed: " << err << "\n";
        }
        if (mesh_res.success && !proj.groups.empty() && !proj.groups[0].models.empty()) {
            const auto& final_preview = proj.groups[0].models.back().preview;
            auto out_obj = out_json;
            out_obj.replace_extension(".obj");
            std::string perr;
            if (export_mesh_obj(final_preview, out_obj, &perr, out_json.parent_path())) {
                std::cout << "[BENCH] Exported OBJ" << (tex_ok ? " (+MTL+PNG)" : "")
                          << ": " << observe::core::path_to_utf8(out_obj) << "\n";
            }
            auto out_ply = out_json;
            out_ply.replace_extension(".ply");
            if (export_mesh_ply(final_preview, out_ply, &perr)) {
                std::cout << "[BENCH] Exported PLY mesh: " << observe::core::path_to_utf8(out_ply) << "\n";
            }
        }
        return 0;
    }

    if (argc >= 3 && std::string(argv[1]) == "--bench-project") {
        const auto ppath = observe::core::path_from_utf8(argv[2]);
        std::string err;
        auto loaded = observe::core::load_project_file(ppath, &err);
        if (!loaded) {
            std::cerr << "[BENCH ERROR] Failed to load project: " << err << "\n";
            return 1;
        }
        if (loaded->groups.empty()) {
            std::cerr << "[BENCH ERROR] Project has no groups.\n";
            return 1;
        }
        const std::string gid = loaded->groups[0].id;
        observe::sfm::SfmOptions opts;
        const auto res = observe::sfm::SfmEngine::reconstruct_group(*loaded, gid, ppath.parent_path(), opts);
        for (const auto& l : res.logs) {
            std::cout << "[SfM] " << l << "\n";
        }
        if (!res.success) {
            std::cerr << "[SfM ERROR] " << res.error << "\n";
        }
        return res.success ? 0 : 1;
    }

    if (argc >= 3 && std::string(argv[1]) == "--retexture-project") {
        const auto ppath = observe::core::path_from_utf8(argv[2]);
        const int atlas_sz = (argc >= 4) ? std::clamp(std::atoi(argv[3]), 512, 4096) : 2048;
        std::string err;
        auto loaded = observe::core::load_project_file(ppath, &err);
        if (!loaded || loaded->groups.empty()) {
            std::cerr << "[RETEX ERROR] Failed to load project: " << err << "\n";
            return 1;
        }
        const std::string gid = loaded->groups[0].id;
        TextureBakeOptions topts;
        topts.atlas_size = atlas_sz;
        topts.max_photo_dim = (atlas_sz >= 4096) ? 2048 : 1600;
        const auto out_png = ppath.parent_path() / (observe::core::path_to_utf8(ppath.stem()) + "_albedo.png");
        const auto tres = MeshTextureBaker::bake_group_mesh_texture(*loaded, gid, ppath.parent_path(), out_png, topts);
        for (const auto& l : tres.logs) std::cout << "[Texture] " << l << "\n";
        if (!tres.success) {
            std::cerr << "[Texture ERROR] " << tres.error << "\n";
            return 1;
        }
        apply_texture_bake_to_project(*loaded, gid, tres);
        if (!save_project_file(*loaded, ppath, &err)) {
            std::cerr << "[RETEX ERROR] Save failed: " << err << "\n";
            return 1;
        }
        auto out_obj = ppath;
        out_obj.replace_extension(".obj");
        (void)export_mesh_obj(loaded->groups[0].models.back().preview, out_obj, &err, ppath.parent_path());
        std::cout << "[RETEX] Updated project + OBJ (+MTL+PNG): " << observe::core::path_to_utf8(out_obj) << "\n";
        return 0;
    }

    std::cout << "=== Observe SfM Test Suite ===\n";
    test_math_primitives();
    test_end_to_end_multiview_sfm_and_additive();
    std::cout << "=== Finished with " << g_failures << " failure(s) ===\n";
    return g_failures == 0 ? 0 : 1;
}
