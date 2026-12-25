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

    // ---- Observe 1.3: Metric-Calibrated Monocular AI Depth Hole-Filling & Rejection Gate ----
    {
        // 1. Valid affine inverse-depth oracle (unknown scale 4.2 + offset 1.7) fills smooth/background gaps
        MvsDenseOptions ai_opts = mvs_opts;
        ai_opts.enable_ai_depth_fill = true;
        ai_opts.mono_depth_cb = [&](const std::string& pid, const glm::vec3* /*rgb01*/, int w, int h, std::vector<float>& out) -> bool {
            std::size_t idx_pose = 0;
            if (pid.rfind("photo-", 0) != 0) return false;
            idx_pose = static_cast<std::size_t>(std::atoi(pid.c_str() + 6));
            if (idx_pose >= gt_poses.size()) return false;
            const CameraPose& pose = gt_poses[idx_pose];
            const glm::dmat3 R_c2w = glm::mat3_cast(glm::normalize(pose.orientation));
            const glm::dvec3 ro = pose.position;
            IntrinsicsMatrix K_w = K_gt;
            const double sx = static_cast<double>(w) / static_cast<double>(W);
            const double sy = static_cast<double>(h) / static_cast<double>(H);
            K_w.fx *= sx; K_w.fy *= sy; K_w.cx *= sx; K_w.cy *= sy;
            out.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.1f);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const glm::dvec2 n = K_w.pixel_to_norm({static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5});
                    const glm::dvec3 dir_cam = glm::normalize(glm::dvec3(n.x, n.y, -1.0));
                    const glm::dvec3 rd = R_c2w * dir_cam;
                    double best_t = 1e9;
                    for (const auto& box : scene) {
                        double th = 0.0, bu = 0.0, bv = 0.0;
                        int fid = 0;
                        if (ray_intersect_aabb(ro, rd, box, th, fid, bu, bv) && th < best_t) best_t = th;
                    }
                    const double z_cam = (best_t < 1e8) ? (best_t * (-dir_cam.z)) : 8.0;
                    out[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)] =
                        static_cast<float>(4.2 / std::max(0.1, z_cam) + 1.7);
                }
            }
            return true;
        };
        const MvsDenseResult ai_mvs = MvsDenseEngine::reconstruct_dense_from_rgba(proj, "grp-desk", views7, ai_opts);
        std::cout << "    [Info Dense MVS + AI Depth] " << ai_mvs.summary << "\n";
        check(ai_mvs.success && ai_mvs.ai_depth_views_calibrated >= 4 && ai_mvs.ai_filled_points > 0,
              "Observe 1.3 calibrated AI depth filled holes across >= 4 views (cal=" +
              std::to_string(ai_mvs.ai_depth_views_calibrated) + ", ai_pts=" +
              std::to_string(ai_mvs.ai_filled_points) + ")");
        check(ai_mvs.dense_points.size() >= mvs_res.dense_points.size(),
              "Observe 1.3 AI hole-fill preserves/increases total dense coverage (" +
              std::to_string(ai_mvs.dense_points.size()) + " >= " + std::to_string(mvs_res.dense_points.size()) + ")");

        // 2. Garbage uncorrelated noise callback MUST be rejected by strict RANSAC + Huber IRLS gate
        MvsDenseOptions bad_opts = mvs_opts;
        bad_opts.enable_ai_depth_fill = true;
        bad_opts.mono_depth_cb = [](const std::string& pid, const glm::vec3* /*rgb01*/, int w, int h, std::vector<float>& out) -> bool {
            const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
            out.resize(n);
            std::uint32_t seed = static_cast<std::uint32_t>(std::hash<std::string>{}(pid));
            for (std::size_t i = 0; i < n; ++i) {
                seed = hash_u32(seed ^ static_cast<std::uint32_t>(i));
                out[i] = static_cast<float>(seed & 0xFFFFu) / 65535.0f;
            }
            return true;
        };
        const MvsDenseResult bad_mvs = MvsDenseEngine::reconstruct_dense_from_rgba(proj, "grp-desk", views7, bad_opts);
        check(bad_mvs.success && bad_mvs.ai_depth_views_calibrated == 0 && bad_mvs.ai_filled_points == 0,
              "Observe 1.3 calibration gate rejects noisy/uncalibrated monocular depth (cal=" +
              std::to_string(bad_mvs.ai_depth_views_calibrated) + ", ai_pts=" +
              std::to_string(bad_mvs.ai_filled_points) + ")");

        // 3. Observe 1.4 3D Reconstruction Region (Focus Box ROI Optical Virtual Crop)
        // Compute tight ROI box around central 40% of SfM sparse cloud in reconstructed frame
        glm::dvec3 smin(1e30), smax(-1e30);
        for (const auto& pt : proj.find_group("grp-desk")->environment.points) {
            smin = glm::min(smin, pt.position);
            smax = glm::max(smax, pt.position);
        }
        const glm::dvec3 scenter = 0.5 * (smin + smax);
        const glm::dvec3 shalf = glm::max((smax - smin) * 0.28, glm::dvec3(0.25));
        MvsDenseOptions roi_opts;
        roi_opts.max_image_dim = 640; // Full native resolution inside optical virtual crop!
        roi_opts.iterations = 3;
        roi_opts.use_roi_box = true;
        roi_opts.roi_min = scenter - shalf;
        roi_opts.roi_max = scenter + shalf;
        const MvsDenseResult roi_mvs = MvsDenseEngine::reconstruct_dense_from_rgba(proj, "grp-desk", views7, roi_opts);
        bool roi_all_inside = !roi_mvs.dense_points.empty();
        for (const auto& pt : roi_mvs.dense_points) {
            if (pt.position.x < roi_opts.roi_min.x - 1e-4 || pt.position.x > roi_opts.roi_max.x + 1e-4 ||
                pt.position.y < roi_opts.roi_min.y - 1e-4 || pt.position.y > roi_opts.roi_max.y + 1e-4 ||
                pt.position.z < roi_opts.roi_min.z - 1e-4 || pt.position.z > roi_opts.roi_max.z + 1e-4) {
                roi_all_inside = false;
                break;
            }
        }
        check(roi_mvs.success && roi_mvs.dense_points.size() >= 400 && roi_all_inside,
              "Observe 1.4 ROI Optical Virtual Crop reconstructs strictly inside 3D box at native res (pts=" +
              std::to_string(roi_mvs.dense_points.size()) + ")");

        // Out-of-frustum ROI box skips all 7 cameras cleanly
        MvsDenseOptions off_roi = roi_opts;
        off_roi.roi_min = {500.0, 500.0, 500.0};
        off_roi.roi_max = {502.0, 502.0, 502.0};
        const MvsDenseResult off_res = MvsDenseEngine::reconstruct_dense_from_rgba(proj, "grp-desk", views7, off_roi);
        check(!off_res.success && off_res.views_skipped_outside_roi == 7,
              "Observe 1.4 ROI frustum filter cleanly skips all out-of-view cameras (skipped=" +
              std::to_string(off_res.views_skipped_outside_roi) + "/7)");
    }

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

    // Test 9 & 10: Seamless Exposure Equalization + Native Binary .GLB (glTF 2.0) Exporter (Observe v1.0)
    {
        Project pg;
        pg.id = "glb-test";
        pg.name = "GLB & Exposure Test";
        Group gg;
        gg.id = "grp-glb";
        gg.name = "Grupo GLB";
        gg.kind = GroupKind::Atomic;

        const int tw = 320, th = 240;
        const IntrinsicsMatrix Kt{300.0, 300.0, 160.0, 120.0};
        CameraPose c0 = CameraPose::look_at({-0.65, 0.5, 2.0}, {-0.2, 0.5, 0.0}, Provenance::Computed);
        CameraPose c1 = CameraPose::look_at({+0.65, 0.5, 2.0}, {+0.2, 0.5, 0.0}, Provenance::Computed);

        auto mk_ph = [&](const std::string& pid, const CameraPose& cp) {
            Photo ph;
            ph.id = pid; ph.name = pid + ".jpg";
            ph.width = tw; ph.height = th;
            ph.intrinsics.focal_length_px = Kt.fx;
            ph.intrinsics.cx = Kt.cx; ph.intrinsics.cy = Kt.cy;
            ph.computed_pose = cp;
            return ph;
        };
        pg.photos.push_back(mk_ph("gp0", c0));
        pg.photos.push_back(mk_ph("gp1", c1));
        gg.photo_ids = {"gp0", "gp1"};

        // Subdivided quad spanning x in [-0.8, +0.8], y in [0, 1.0]
        MeshPreview qm;
        const int gn = 12;
        for (int iy = 0; iy <= gn; ++iy) {
            for (int ix = 0; ix <= gn; ++ix) {
                const float u = static_cast<float>(ix) / static_cast<float>(gn);
                const float v = static_cast<float>(iy) / static_cast<float>(gn);
                qm.vertices.emplace_back(-0.8f + 1.6f * u, 1.0f * v, 0.0f);
                qm.normals.emplace_back(0.0f, 0.0f, 1.0f);
                qm.colors.emplace_back(0.6f, 0.6f, 0.6f);
            }
        }
        for (int iy = 0; iy < gn; ++iy) {
            for (int ix = 0; ix < gn; ++ix) {
                const std::uint32_t a = static_cast<std::uint32_t>(iy * (gn + 1) + ix);
                const std::uint32_t b = a + 1;
                const std::uint32_t c = a + static_cast<std::uint32_t>(gn + 1);
                const std::uint32_t d = c + 1;
                qm.indices.push_back(a); qm.indices.push_back(b); qm.indices.push_back(d);
                qm.indices.push_back(a); qm.indices.push_back(d); qm.indices.push_back(c);
            }
        }
        ModelAsset ma; ma.id = "mesh-reconstructed"; ma.name = "Quad"; ma.preview = qm;
        gg.models.push_back(ma);
        pg.groups.push_back(gg);

        // Two views with intentional 20% exposure difference (Cam 0 brighter, Cam 1 darker)
        std::vector<unsigned char> im0(static_cast<std::size_t>(tw) * th * 4, 255);
        std::vector<unsigned char> im1(static_cast<std::size_t>(tw) * th * 4, 255);
        for (int i = 0; i < tw * th; ++i) {
            im0[static_cast<std::size_t>(i) * 4 + 0] = 190;
            im0[static_cast<std::size_t>(i) * 4 + 1] = 180;
            im0[static_cast<std::size_t>(i) * 4 + 2] = 170;
            im1[static_cast<std::size_t>(i) * 4 + 0] = 152;
            im1[static_cast<std::size_t>(i) * 4 + 1] = 150;
            im1[static_cast<std::size_t>(i) * 4 + 2] = 148;
        }
        std::vector<InMemoryImageView> gviews = {
            {"gp0", im0.data(), tw, th},
            {"gp1", im1.data(), tw, th}
        };

        std::error_code gec;
        const auto tmp_dir = std::filesystem::temp_directory_path(gec) / "observe_v10_unit_test";
        std::filesystem::create_directories(tmp_dir, gec);
        const auto out_png = tmp_dir / "v10_albedo.png";
        const auto out_glb = tmp_dir / "v10_mesh.glb";
        const auto out_glb_vc = tmp_dir / "v10_mesh_vc.glb";

        TextureBakeOptions topts;
        topts.atlas_size = 512;
        topts.max_photo_dim = 320;
        topts.equalize_exposure = true;
        const TextureBakeResult tres = MeshTextureBaker::bake_mesh_texture_from_rgba(
            pg, "grp-glb", qm, gviews, out_png, topts);
        check(tres.success && tres.textured_triangles == qm.indices.size() / 3,
              "Exposure-equalized TextureBaker succeeds cleanly (" + tres.summary + ")");

        // Export textured binary .GLB and validate binary glTF 2.0 header, chunks & embedded PNG
        std::string gerr;
        const bool glb_ok = export_mesh_glb(tres.textured_mesh, out_glb, &gerr, tmp_dir);
        std::vector<std::uint8_t> glb_bytes;
        if (std::ifstream ifs(out_glb, std::ios::binary | std::ios::ate); ifs.is_open()) {
            const auto sz = ifs.tellg();
            if (sz > 28) {
                glb_bytes.resize(static_cast<std::size_t>(sz));
                ifs.seekg(0);
                ifs.read(reinterpret_cast<char*>(glb_bytes.data()), sz);
            }
        }
        bool glb_valid = false;
        if (glb_ok && glb_bytes.size() >= 28) {
            auto rd32 = [&](std::size_t off) -> std::uint32_t {
                std::uint32_t v = 0;
                std::memcpy(&v, glb_bytes.data() + off, 4);
                return v;
            };
            const std::uint32_t magic = rd32(0);
            const std::uint32_t ver = rd32(4);
            const std::uint32_t total_len = rd32(8);
            const std::uint32_t jlen = rd32(12);
            const std::uint32_t jtype = rd32(16);
            if (magic == 0x46546C67u && ver == 2u && total_len == glb_bytes.size() &&
                jtype == 0x4E4F534Au && 20u + jlen + 8u <= glb_bytes.size()) {
                const std::string jstr(reinterpret_cast<const char*>(glb_bytes.data() + 20), jlen);
                const std::uint32_t blen = rd32(20u + jlen);
                const std::uint32_t btype = rd32(24u + jlen);
                glb_valid = (btype == 0x004E4942u) && (28u + jlen + blen == total_len) &&
                            jstr.find("\"TEXCOORD_0\"") != std::string::npos &&
                            jstr.find("\"image/png\"") != std::string::npos &&
                            jstr.find("\"baseColorTexture\"") != std::string::npos &&
                            jstr.find("\"COLOR_0\"") == std::string::npos;
            }
        }
        check(glb_valid, "export_mesh_glb writes valid glTF 2.0 binary with embedded PNG & zero COLOR_0 darkening");

        // Also test untextured vertex-color GLB export (must include COLOR_0 and omit baseColorTexture)
        const bool glb_vc_ok = export_mesh_glb(qm, out_glb_vc, &gerr);
        bool glb_vc_valid = false;
        if (glb_vc_ok) {
            std::ifstream ifs(out_glb_vc, std::ios::binary | std::ios::ate);
            const auto sz = ifs.tellg();
            if (sz > 28) {
                std::vector<std::uint8_t> vb(static_cast<std::size_t>(sz));
                ifs.seekg(0);
                ifs.read(reinterpret_cast<char*>(vb.data()), sz);
                std::uint32_t jlen = 0;
                std::memcpy(&jlen, vb.data() + 12, 4);
                if (20u + jlen <= vb.size()) {
                    const std::string jstr(reinterpret_cast<const char*>(vb.data() + 20), jlen);
                    glb_vc_valid = jstr.find("\"COLOR_0\"") != std::string::npos &&
                                   jstr.find("\"baseColorTexture\"") == std::string::npos;
                }
            }
        }
        check(glb_vc_valid, "export_mesh_glb emits COLOR_0 cleanly for untextured meshes");

        // Test 11C: 3D Crop Box clipping preserves UVs & texture_path while cropping triangles & points
        MeshPreview cropped_m = tres.textured_mesh;
        std::vector<EnvironmentPoint> crop_pts;
        for (int k = -10; k <= 10; ++k) {
            EnvironmentPoint ep;
            ep.position = {static_cast<double>(k) * 0.1, 0.5, 0.0};
            crop_pts.push_back(ep);
        }
        const CropBoxResult cbr = crop_mesh_and_points_to_aabb(
            &cropped_m, &crop_pts, {-0.1f, -0.5f, -0.5f}, {0.85f, 1.5f, 0.5f});
        check(cbr.kept_triangles > 0 && cbr.kept_triangles < tres.textured_mesh.indices.size() / 3 &&
              cbr.kept_points == 10 && cropped_m.uvs.size() == cropped_m.vertices.size() &&
              !cropped_m.texture_path.empty(),
              "crop_mesh_and_points_to_aabb clips geometry & points while preserving UV atlas (tris=" +
              std::to_string(cbr.kept_triangles) + ", pts=" + std::to_string(cbr.kept_points) + ")");

        std::filesystem::remove_all(tmp_dir, gec);
    }

    // Test 11A, 11B, 11D, 11E: Guided Geometry (SfM Vertical+Scale + TSDF Flat Plane), #ID Sub-Mesh & Rule R-03 Auto-Mask
    {
        // 11A: TSDF FlatHorizontalPlane removes tabletop height roughness!
        Project pflat;
        pflat.id = "flat-test";
        Group gflat; gflat.id = "g1"; gflat.name = "Mesa"; gflat.kind = GroupKind::Atomic;
        Photo ph;
        ph.id = "pf0"; ph.name = "pf0.jpg"; ph.width = 640; ph.height = 480;
        ph.intrinsics.focal_length_px = 500.0; ph.intrinsics.cx = 320.0; ph.intrinsics.cy = 240.0;
        ph.computed_pose = CameraPose::look_at({0.0, 2.2, 1.8}, {0.0, 0.75, 0.0}, Provenance::Computed);

        StructuralConstraint flat_sc;
        flat_sc.id = "sc-table";
        flat_sc.kind = StructuralConstraintKind::FlatHorizontalPlane;
        flat_sc.label = "Mesa plana";
        flat_sc.points_uv = {{0.05f, 0.05f}, {0.95f, 0.05f}, {0.95f, 0.95f}, {0.05f, 0.95f}};
        flat_sc.enforce_zero_roughness = true;
        flat_sc.smoothness_strength = 1.0f;
        ph.structural_constraints.push_back(flat_sc);

        pflat.photos.push_back(ph);
        gflat.photo_ids = {"pf0"};

        // Noisy horizontal tabletop at y = 0.75 +- 0.032m
        for (int iz = -14; iz <= 14; ++iz) {
            for (int ix = -14; ix <= 14; ++ix) {
                const double noise = 0.032 * std::sin(ix * 1.7 + iz * 2.3) * std::cos(iz * 1.3);
                EnvironmentPoint ep;
                ep.position = {ix * 0.04, 0.75 + noise, iz * 0.04};
                ep.normal = {0.0f, 1.0f, 0.0f};
                ep.has_normal = true;
                ep.color = {0.72f, 0.56f, 0.38f};
                gflat.environment.points.push_back(ep);
            }
        }
        pflat.groups.push_back(gflat);

        MeshReconstructOptions m_flat;
        m_flat.grid_resolution = 72;
        m_flat.taubin_iterations = 4;
        m_flat.apply_structural_flat_planes = true;
        const MeshReconstructResult r_flat = MeshReconstructor::reconstruct_group_mesh(pflat, "g1", m_flat);
        double y_mean = 0.0;
        for (const auto& v : r_flat.model.preview.vertices) y_mean += v.y;
        if (!r_flat.model.preview.vertices.empty()) y_mean /= static_cast<double>(r_flat.model.preview.vertices.size());
        double y_var = 0.0;
        for (const auto& v : r_flat.model.preview.vertices) {
            const double dy = v.y - y_mean;
            y_var += dy * dy;
        }
        const double y_std = !r_flat.model.preview.vertices.empty()
            ? std::sqrt(y_var / static_cast<double>(r_flat.model.preview.vertices.size())) : 1.0;
        check(r_flat.success && r_flat.triangle_count >= 100 && y_std < 0.006,
              "Guided FlatHorizontalPlane removes surface roughness cleanly (y_std=" + std::to_string(y_std) + "m)");

        // 11B: Guided SfM VerticalLine gravity alignment + known_length_m metric calibration
        Project pg_sfm;
        pg_sfm.id = "guided-sfm";
        Group gg_sfm; gg_sfm.id = "grp-g"; gg_sfm.name = "Guided"; gg_sfm.kind = GroupKind::Atomic;
        const IntrinsicsMatrix K_g{static_cast<double>(W) * 0.9, static_cast<double>(W) * 0.9, 0.5 * W, 0.5 * H};
        std::vector<std::vector<unsigned char>> gbufs;
        std::vector<InMemoryImageView> gviews_sfm;

        // Add two real-world vertical pillars on the synthetic scene whose endpoints project into views 0 & 1
        // True segment height: 1.00 meter (from y=0.2 to y=1.2 at x=0.0, z=0.0 and x=-0.6, z=-0.2)
        const glm::dvec3 segA0(0.0, 0.2, 0.0), segA1(0.0, 1.2, 0.0);
        const glm::dvec3 segB0(-0.6, 0.2, -0.2), segB1(-0.6, 1.2, -0.2);

        for (int i = 0; i < 6; ++i) {
            gbufs.push_back(render_synthetic_view(scene, rolled_poses[static_cast<std::size_t>(i)], K_g, W, H));
            Photo p;
            p.id = "gs-" + std::to_string(i);
            p.name = "GS_" + std::to_string(i) + ".jpg";
            p.width = W; p.height = H;
            p.intrinsics.focal_length_px = K_g.fx;
            p.intrinsics.cx = K_g.cx; p.intrinsics.cy = K_g.cy;

            if (i < 3) {
                const glm::dmat3 R_c2w = glm::mat3_cast(glm::normalize(rolled_poses[static_cast<std::size_t>(i)].orientation));
                Extrinsics ext;
                ext.R = glm::transpose(R_c2w);
                ext.t = -(ext.R * rolled_poses[static_cast<std::size_t>(i)].position);
                auto add_v = [&](const std::string& id, const glm::dvec3& P0, const glm::dvec3& P1) {
                    const glm::dvec2 px0 = K_g.project_cam(ext.world_to_cam(P0));
                    const glm::dvec2 px1 = K_g.project_cam(ext.world_to_cam(P1));
                    StructuralConstraint sc;
                    sc.id = id;
                    sc.kind = StructuralConstraintKind::VerticalLine;
                    sc.points_uv = {
                        {static_cast<float>(px0.x / W), static_cast<float>(px0.y / H)},
                        {static_cast<float>(px1.x / W), static_cast<float>(px1.y / H)}
                    };
                    sc.known_length_m = glm::length(P1 - P0); // Exact 1.00 m
                    p.structural_constraints.push_back(std::move(sc));
                };
                add_v("vA-" + std::to_string(i), segA0, segA1);
                add_v("vB-" + std::to_string(i), segB0, segB1);
            }
            gg_sfm.photo_ids.push_back(p.id);
            pg_sfm.photos.push_back(std::move(p));
        }
        pg_sfm.groups.push_back(std::move(gg_sfm));
        for (int i = 0; i < 6; ++i) {
            gviews_sfm.push_back({"gs-" + std::to_string(i), gbufs[static_cast<std::size_t>(i)].data(), W, H});
        }
        SfmOptions gopts = opts;
        gopts.enable_focal_refinement = false;
        const SfmResult gres = SfmEngine::reconstruct_from_rgba(pg_sfm, "grp-g", gviews_sfm, gopts);
        bool saw_guided_log = false;
        for (const auto& l : gres.logs) {
            if (l.find("Geometria guiada (v1.0): gravedad=OK") != std::string::npos) saw_guided_log = true;
        }
        double metric_rel_err = 1.0;
        if (gres.computed_poses.count("gs-0") && gres.computed_poses.count("gs-5")) {
            const double gt_d = glm::length(rolled_poses[5].position - rolled_poses[0].position);
            const double est_d = glm::length(gres.computed_poses.at("gs-5").position - gres.computed_poses.at("gs-0").position);
            metric_rel_err = std::abs(est_d - gt_d) / std::max(1e-6, gt_d);
        }
        check(gres.success && saw_guided_log && metric_rel_err < 0.12,
              "Guided SfM VerticalLine + known_length_m calibrates gravity & true meters (rel_scale_err=" +
              std::to_string(metric_rel_err * 100.0) + "%)");

        // 11D: Standalone #InstanceId Sub-Mesh Extraction
        Project pinst;
        pinst.id = "inst-submesh-test";
        pinst.instances.push_back({"mesa-pc", "Mesa PC", SemanticClass::Identified, {1.0f, 0.8f, 0.2f}, ""});
        Group ginst; ginst.id = "g1"; ginst.name = "Hab"; ginst.kind = GroupKind::Atomic;
        for (int iy = 0; iy < 12; ++iy) {
            for (int ix = 0; ix < 12; ++ix) {
                EnvironmentPoint bg;
                bg.position = {-2.0 + ix * 0.1, iy * 0.1, -1.5};
                bg.normal = {0.0f, 0.0f, 1.0f}; bg.has_normal = true;
                ginst.environment.points.push_back(bg);

                EnvironmentPoint obj;
                obj.position = {ix * 0.05, 0.75, iy * 0.05};
                obj.normal = {0.0f, 1.0f, 0.0f}; obj.has_normal = true;
                obj.instance_id = "mesa-pc";
                obj.semantic_class = SemanticClass::Identified;
                ginst.environment.points.push_back(obj);
            }
        }
        pinst.groups.push_back(std::move(ginst));
        const MeshReconstructResult sub_res = MeshReconstructor::extract_instance_submesh(pinst, "g1", "mesa-pc");
        check(sub_res.success && sub_res.model.layer == ModelLayer::InstanceSubmesh &&
              sub_res.model.instance_id == "mesa-pc" && sub_res.triangle_count >= 20,
              "extract_instance_submesh builds standalone ModelLayer::InstanceSubmesh (tris=" +
              std::to_string(sub_res.triangle_count) + ")");

        // 11E: Rule R-03 Safe SemanticBitmapMask::apply_ai_class_suggestions
        SemanticBitmapMask bm(16, 16);
        const std::uint8_t lbl_static = encode_semantic_label(SemanticClass::Static);
        const std::uint8_t lbl_sky = encode_semantic_label(SemanticClass::Sky);
        bm.paint_rect(0, 8, 15, 15, lbl_static, 0, false); // Manual Static on bottom half (128 px)
        std::vector<std::uint8_t> ai_all_sky(256, lbl_sky);
        const std::size_t painted = bm.apply_ai_class_suggestions(ai_all_sky.data(), ai_all_sky.size());
        const bool r03_kept_manual = (bm.label_at(8, 12) == lbl_static) && (bm.label_at(8, 2) == lbl_sky);
        const bool undo_ok = bm.undo() && (bm.label_at(8, 2) == kUnassignedLabel) && (bm.label_at(8, 12) == lbl_static);
        check(painted == 128 && r03_kept_manual && undo_ok,
              "apply_ai_class_suggestions enforces Brain Rule R-03 (manual pixels untouched, Ctrl+Z reverts cleanly)");
    }

    // 12. Observe 1.1 Full Suite: Tie Points (JSON, Stitch, PnP Rescue, Metric Scale), QEM Decimation, Large Hole Fill, Normal Map + GLB, SmartBrush
    {
        // 12A: JSON roundtrip for ControlPoints, DistanceConstraints & MeshPreview::normal_texture_path
        Project p11;
        p11.id = "obs-11-json";
        p11.name = "Observe 1.1 Test";
        ControlPoint cp1;
        cp1.id = "TP-1"; cp1.name = "Esquina Mesa";
        cp1.observations.push_back({"ph-0", {0.25f, 0.40f}, 4.0});
        cp1.observations.push_back({"ph-1", {0.62f, 0.44f}, 4.0});
        cp1.world_position = glm::dvec3(1.25, 0.75, -0.50);
        p11.control_points.push_back(cp1);
        p11.distance_constraints.push_back({"dc-1", "TP-1", "TP-2", 1.45});
        Group g11;
        g11.id = "g1"; g11.name = "G1"; g11.kind = GroupKind::Atomic;
        ModelAsset ma;
        ma.id = "m1"; ma.name = "Mesh";
        ma.preview.texture_path = "mesh_albedo.png";
        ma.preview.normal_texture_path = "mesh_normal.png";
        g11.models.push_back(ma);
        p11.groups.push_back(g11);

        const std::string j11 = serialize_project_to_json(p11);
        std::string jerr;
        auto p11_rt = deserialize_project_from_json(j11, &jerr);
        const bool rt_ok = p11_rt.has_value() &&
                           p11_rt->control_points.size() == 1 &&
                           p11_rt->control_points[0].observations.size() == 2 &&
                           p11_rt->control_points[0].world_position.has_value() &&
                           glm::length(*p11_rt->control_points[0].world_position - *cp1.world_position) < 1e-6 &&
                           p11_rt->distance_constraints.size() == 1 &&
                           std::abs(p11_rt->distance_constraints[0].distance_m - 1.45) < 1e-6 &&
                           !p11_rt->groups.empty() && !p11_rt->groups[0].models.empty() &&
                           p11_rt->groups[0].models[0].preview.normal_texture_path == "mesh_normal.png";
        check(rt_ok, "Observe 1.1 JSON roundtrip preserves ControlPoints, DistanceConstraints & normal_texture_path");

        // 12B: Tie Points -> Island Sim(3) Stitch + Orphan Photo PnP Rescue + Exact Metric Scale
        Project ptp;
        ptp.id = "tp-sfm-test";
        Group gtp; gtp.id = "g1"; gtp.name = "TPGroup"; gtp.kind = GroupKind::Atomic;
        const int tpW = 800, tpH = 600;
        const IntrinsicsMatrix Ktp{720.0, 720.0, 400.0, 300.0};

        // 5 known 3D points (non-coplanar) in true world coordinates
        const std::array<glm::dvec3, 5> gt_pts = {
            glm::dvec3(-0.60, 0.20, 0.00),
            glm::dvec3( 0.60, 0.20, 0.00), // distance TP-1 <-> TP-2 is 1.20m
            glm::dvec3( 0.60, 1.10, -0.35),
            glm::dvec3(-0.60, 1.10, -0.35),
            glm::dvec3( 0.00, 0.65,  0.45)
        };
        const CameraPose cam_a0 = CameraPose::look_at({-1.1, 0.85, 2.4}, {0.0, 0.65, 0.0}, Provenance::Computed);
        const CameraPose cam_a1 = CameraPose::look_at({ 1.1, 0.85, 2.4}, {0.0, 0.65, 0.0}, Provenance::Computed);
        const CameraPose cam_b0_gt = CameraPose::look_at({-0.8, 1.35, 2.2}, {0.0, 0.65, 0.0}, Provenance::Computed);
        const CameraPose cam_b1_gt = CameraPose::look_at({ 0.9, 1.35, 2.2}, {0.0, 0.65, 0.0}, Provenance::Computed);
        const CameraPose cam_orphan_gt = CameraPose::look_at({0.15, 0.40, 2.55}, {0.0, 0.65, 0.0}, Provenance::Computed);

        // Deliberately misplace Island B by scale 1.8x + yaw 40 deg + translation (5, -2, 3)
        const double b_scale = 1.8;
        const glm::dquat b_rot = glm::angleAxis(glm::radians(40.0), glm::dvec3(0.0, 1.0, 0.0));
        const glm::dvec3 b_trans(5.0, -2.0, 3.0);
        auto warp_pose = [&](const CameraPose& p) -> CameraPose {
            CameraPose w = p;
            w.position = b_scale * (b_rot * p.position) + b_trans;
            w.orientation = glm::normalize(b_rot * p.orientation);
            return w;
        };

        auto add_tp_photo = [&](const std::string& pid, std::optional<CameraPose> comp) {
            Photo ph;
            ph.id = pid; ph.name = pid + ".jpg";
            ph.width = tpW; ph.height = tpH;
            ph.intrinsics.focal_length_px = Ktp.fx; ph.intrinsics.cx = Ktp.cx; ph.intrinsics.cy = Ktp.cy;
            ph.computed_pose = comp;
            ptp.photos.push_back(ph);
            gtp.photo_ids.push_back(pid);
        };
        add_tp_photo("a0", cam_a0);
        add_tp_photo("a1", cam_a1);
        add_tp_photo("b0", warp_pose(cam_b0_gt));
        add_tp_photo("b1", warp_pose(cam_b1_gt));
        add_tp_photo("orphan", std::nullopt);

        SfmIsland islA; islA.id = "island-1"; islA.name = "Isla 1"; islA.photo_ids = {"a0", "a1"};
        SfmIsland islB; islB.id = "island-2"; islB.name = "Isla 2"; islB.photo_ids = {"b0", "b1"};
        gtp.environment.islands = {islA, islB};
        for (const auto& p3 : gt_pts) {
            EnvironmentPoint epA; epA.position = p3; epA.island_id = "island-1";
            gtp.environment.points.push_back(epA);
            EnvironmentPoint epB; epB.position = b_scale * (b_rot * p3) + b_trans; epB.island_id = "island-2";
            gtp.environment.points.push_back(epB);
        }
        ptp.groups.push_back(std::move(gtp));

        // Project all 5 ground-truth 3D points into a0, a1, b0, b1, and orphan as Tie Point observations
        const std::vector<std::pair<std::string, CameraPose>> obs_cams = {
            {"a0", cam_a0}, {"a1", cam_a1}, {"b0", cam_b0_gt}, {"b1", cam_b1_gt}, {"orphan", cam_orphan_gt}
        };
        for (std::size_t ti = 0; ti < gt_pts.size(); ++ti) {
            const std::string tpid = "TP-" + std::to_string(ti + 1);
            for (const auto& [pid, gt_cam] : obs_cams) {
                const Extrinsics ext = camera_pose_to_extrinsics(gt_cam);
                const glm::dvec2 px = Ktp.project_cam(ext.world_to_cam(gt_pts[ti]));
                ptp.upsert_control_point_observation(tpid, pid, {px.x / tpW, px.y / tpH});
            }
        }

        // Stitch Island 2 onto Island 1 via Tie Points
        const IslandStitchResult tp_stitch = stitch_sfm_islands_by_control_points(ptp, "g1", "island-1", "island-2", true);
        const Photo* pb0 = ptp.find_photo("b0");
        const double b0_err = (pb0 && pb0->computed_pose) ? glm::length(pb0->computed_pose->position - cam_b0_gt.position) : 99.0;
        check(tp_stitch.success && tp_stitch.merged && b0_err < 0.02,
              "stitch_sfm_islands_by_control_points recovers exact Sim(3) between islands (b0_err=" + std::to_string(b0_err) + "m)");

        // Rescue orphan photo via PnP using the triangulated Tie Points
        const PhotoRescueResult rescue = rescue_photo_by_control_points(ptp, "g1", "orphan");
        const Photo* porph = ptp.find_photo("orphan");
        const double orph_err = (porph && porph->computed_pose) ? glm::length(porph->computed_pose->position - cam_orphan_gt.position) : 99.0;
        check(rescue.success && porph && porph->computed_pose.has_value() && orph_err < 0.03,
              "rescue_photo_by_control_points registers orphan camera via PnP (err=" + std::to_string(orph_err) + "m)");

        // Apply exact metric distance bar: set TP-1 <-> TP-2 = 2.40 m (2.0x true 1.20 m)
        ptp.distance_constraints.push_back({"dc-scale", "TP-1", "TP-2", 2.40});
        std::string scale_sum;
        const bool scaled_ok = apply_control_point_metric_scale(ptp, "g1", &scale_sum);
        const ControlPoint* cpa = ptp.find_control_point("TP-1");
        const ControlPoint* cpb = ptp.find_control_point("TP-2");
        const double new_dist = (cpa && cpb && cpa->world_position && cpb->world_position)
            ? glm::length(*cpa->world_position - *cpb->world_position) : 0.0;
        check(scaled_ok && std::abs(new_dist - 2.40) < 1e-3,
              "apply_control_point_metric_scale rescales scene to exact meters (dist=" + std::to_string(new_dist) + "m)");

        // 12C: Garland-Heckbert QEM Mesh Decimation preserving UVs & boundary
        MeshPreview qem_mesh;
        const int gN = 31; // 30x30 quads = 1800 tris
        for (int iy = 0; iy < gN; ++iy) {
            for (int ix = 0; ix < gN; ++ix) {
                const float u = static_cast<float>(ix) / static_cast<float>(gN - 1);
                const float v = static_cast<float>(iy) / static_cast<float>(gN - 1);
                const float x = (u - 0.5f) * 2.0f;
                const float z = (v - 0.5f) * 2.0f;
                const float y = 0.25f * std::sin(x * 2.5f) * std::cos(z * 2.5f);
                qem_mesh.vertices.push_back({x, y, z});
                qem_mesh.normals.push_back({0.0f, 1.0f, 0.0f});
                qem_mesh.colors.push_back({u, 0.6f, v});
                qem_mesh.uvs.push_back({u, v});
            }
        }
        for (int iy = 0; iy < gN - 1; ++iy) {
            for (int ix = 0; ix < gN - 1; ++ix) {
                const auto i0 = static_cast<std::uint32_t>(iy * gN + ix);
                const auto i1 = static_cast<std::uint32_t>(iy * gN + ix + 1);
                const auto i2 = static_cast<std::uint32_t>((iy + 1) * gN + ix + 1);
                const auto i3 = static_cast<std::uint32_t>((iy + 1) * gN + ix);
                qem_mesh.indices.insert(qem_mesh.indices.end(), {i0, i1, i2, i0, i2, i3});
            }
        }
        const std::size_t qem_after = decimate_mesh_qem(qem_mesh, 450);
        bool qem_valid = (qem_after > 100 && qem_after <= 520 &&
                          qem_mesh.uvs.size() == qem_mesh.vertices.size() &&
                          qem_mesh.colors.size() == qem_mesh.vertices.size() &&
                          qem_mesh.normals.size() == qem_mesh.vertices.size());
        for (std::uint32_t idx : qem_mesh.indices) {
            if (idx >= qem_mesh.vertices.size()) { qem_valid = false; break; }
        }
        check(qem_valid, "decimate_mesh_qem simplifies 1800 tris -> " + std::to_string(qem_after) + " tris preserving UVs/RGB/normals");

        // 12D: Large 24-edge Smooth Hole Filling (2-ring harmonic patch)
        MeshPreview hole_mesh;
        const int hN = 13; // 12x12 grid, punch out center 6x6 quads -> 24-edge hole loop!
        for (int iy = 0; iy < hN; ++iy) {
            for (int ix = 0; ix < hN; ++ix) {
                hole_mesh.vertices.push_back({static_cast<float>(ix) * 0.1f, 0.0f, static_cast<float>(iy) * 0.1f});
                hole_mesh.normals.push_back({0.0f, 1.0f, 0.0f});
                hole_mesh.colors.push_back({0.7f, 0.7f, 0.7f});
            }
        }
        for (int iy = 0; iy < hN - 1; ++iy) {
            for (int ix = 0; ix < hN - 1; ++ix) {
                if (ix >= 3 && ix < 9 && iy >= 3 && iy < 9) continue; // 24-edge interior hole!
                const auto i0 = static_cast<std::uint32_t>(iy * hN + ix);
                const auto i1 = static_cast<std::uint32_t>(iy * hN + ix + 1);
                const auto i2 = static_cast<std::uint32_t>((iy + 1) * hN + ix + 1);
                const auto i3 = static_cast<std::uint32_t>((iy + 1) * hN + ix);
                hole_mesh.indices.insert(hole_mesh.indices.end(), {i0, i1, i2, i0, i2, i3});
            }
        }
        const std::size_t added_hole_tris = close_mesh_holes(hole_mesh, 48);
        check(added_hole_tris >= 24 && hole_mesh.indices.size() / 3 > 216,
              "close_mesh_holes closes 24-edge hole smoothly with 2-ring patch (added_tris=" + std::to_string(added_hole_tris) + ")");

        // 12E: Tangent-Space Normal Map Baking + GLB embedded normalTexture
        Project pnm;
        pnm.id = "nm-glb-test";
        Group gnm; gnm.id = "g1"; gnm.name = "NM"; gnm.kind = GroupKind::Atomic;
        Photo phnm;
        phnm.id = "p0"; phnm.name = "p0.png";
        phnm.width = 64; phnm.height = 64;
        phnm.intrinsics.focal_length_px = 64.0; phnm.intrinsics.cx = 32.0; phnm.intrinsics.cy = 32.0;
        phnm.computed_pose = CameraPose::look_at({0.0, 0.0, 2.0}, {0.0, 0.0, 0.0}, Provenance::Computed);

        // Write a tiny high-contrast procedural BMP/PNG? Even simpler: bake albedo+normal directly via MeshTextureBaker?
        // Reuse our synthetic rendered view on disk via stbi or write a 64x64 PPM? Wait: stbi loads PNG/BMP/TGA/JPG/PPM!
        // Write a tiny valid 64x64 binary PPM (P6) which stb_image decodes natively!
        std::error_code tec;
        const auto tmp_dir = std::filesystem::temp_directory_path(tec) / "observe_test_v11_nm";
        std::filesystem::create_directories(tmp_dir, tec);
        const auto ppm_path = tmp_dir / "tex_src.ppm";
        {
            std::ofstream ofs(ppm_path, std::ios::binary | std::ios::trunc);
            ofs << "P6\n64 64\n255\n";
            for (int y = 0; y < 64; ++y) {
                for (int x = 0; x < 64; ++x) {
                    const unsigned char v = (((x / 8) + (y / 8)) & 1) ? 220u : 60u;
                    const char rgb[3] = {static_cast<char>(v), static_cast<char>(v), static_cast<char>(128)};
                    ofs.write(rgb, 3);
                }
            }
        }
        phnm.file_path = observe::core::path_to_utf8(ppm_path);
        pnm.photos.push_back(phnm);
        gnm.photo_ids = {"p0"};

        ModelAsset mnm;
        mnm.id = "mesh-0"; mnm.name = "Quad";
        mnm.preview.vertices = {{-0.5f, -0.5f, 0.0f}, {0.5f, -0.5f, 0.0f}, {0.5f, 0.5f, 0.0f}, {-0.5f, 0.5f, 0.0f}};
        mnm.preview.normals = {{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}};
        mnm.preview.indices = {0, 1, 2, 0, 2, 3};
        gnm.models.push_back(mnm);
        pnm.groups.push_back(gnm);

        TextureBakeOptions nm_opts;
        nm_opts.atlas_size = 256;
        nm_opts.bake_normal_map = true;
        const auto out_alb = tmp_dir / "nm_albedo.png";
        const auto nm_res = MeshTextureBaker::bake_group_mesh_texture(pnm, "g1", tmp_dir, out_alb, nm_opts);
        bool glb_has_normal_tex = false;
        if (nm_res.success && !nm_res.normal_png_path.empty() && std::filesystem::exists(nm_res.normal_png_path, tec)) {
            apply_texture_bake_to_project(pnm, "g1", nm_res);
            const auto out_glb = tmp_dir / "nm_mesh.glb";
            std::string gerr;
            if (export_mesh_glb(pnm.groups[0].models[0].preview, out_glb, &gerr, tmp_dir)) {
                std::ifstream gifs(out_glb, std::ios::binary);
                std::string raw((std::istreambuf_iterator<char>(gifs)), std::istreambuf_iterator<char>());
                glb_has_normal_tex = (raw.find("\"normalTexture\"") != std::string::npos);
            }
        }
        check(nm_res.success && !nm_res.normal_png_path.empty() && glb_has_normal_tex,
              "MeshTextureBaker bakes *_normal.png and export_mesh_glb embeds glTF 2.0 normalTexture");

        // 12F: SemanticBitmapMask::paint_pixel_indices (SmartBrush) + protect_assigned + single-step undo
        SemanticBitmapMask sbm(16, 16);
        const std::uint8_t l_stat = encode_semantic_label(SemanticClass::Static);
        const std::uint8_t l_gnd = encode_semantic_label(SemanticClass::Ground);
        sbm.paint_rect(0, 0, 3, 3, l_gnd, 0, false);
        std::vector<std::size_t> px_list = {0, 1, 4, 5, 64, 20}; // 0,1 are already Ground; 4,5,64,20 are Unassigned
        const std::size_t spainted = sbm.paint_pixel_indices(px_list, l_stat, 0, true);
        const bool sbm_ok = (spainted == 4) && (sbm.label_at(0, 0) == l_gnd) && (sbm.label_at(4, 0) == l_stat) &&
                            sbm.undo() && (sbm.label_at(4, 0) == kUnassignedLabel) && (sbm.label_at(0, 0) == l_gnd);
        check(sbm_ok, "SemanticBitmapMask::paint_pixel_indices respects protect_assigned and single-step undo");
    }

    // Test 13 (Observe 1.6): ACMP 8-Direction Planar Prior reconstructs a completely blank textureless flat white wall!
    {
        Project pw;
        pw.id = "planar-wall-test";
        pw.name = "Flat White Wall Test";
        Group gw;
        gw.id = "g-wall";
        gw.name = "Wall";
        gw.kind = GroupKind::Atomic;

        const int w = 240, h = 180;
        const double fx = 220.0, fy = 220.0, cx = 120.0, cy = 90.0;
        const double wall_z = 0.0; // Plane Z = 0, facing +Z

        // 4 calibrated cameras looking at the flat white wall (center X in [-0.45, +0.45], Y in [-0.30, +0.30] is 100% BLANK WHITE!)
        const glm::dvec3 cam_positions[4] = {
            {-0.35,  0.10, 1.85},
            {-0.12, -0.08, 1.80},
            { 0.14,  0.09, 1.82},
            { 0.36, -0.06, 1.86}
        };

        std::vector<std::vector<unsigned char>> buffers(4);
        std::vector<InMemoryImageView> views_mem;
        for (int ci = 0; ci < 4; ++ci) {
            Photo ph;
            ph.id = "wcam-" + std::to_string(ci);
            ph.name = ph.id + ".png";
            ph.width = w;
            ph.height = h;
            ph.intrinsics.focal_length_px = fx;
            ph.intrinsics.cx = cx;
            ph.intrinsics.cy = cy;
            ph.intrinsics.fov_y_deg = glm::degrees(2.0 * std::atan(0.5 * static_cast<double>(h) / fy));
            ph.computed_pose = CameraPose::look_at(cam_positions[ci], {0.0, 0.0, 0.0}, Provenance::Computed, 1.0);
            pw.photos.push_back(ph);
            gw.photo_ids.push_back(ph.id);

            const Extrinsics ext = camera_pose_to_extrinsics(*ph.computed_pose);
            const glm::dmat3 R_c2w = glm::transpose(ext.R);
            const glm::dvec3 Cw = ext.camera_center();

            buffers[static_cast<std::size_t>(ci)].resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u, 255u);
            auto& buf = buffers[static_cast<std::size_t>(ci)];
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const double xn = (static_cast<double>(x) + 0.5 - cx) / fx;
                    const double yn = (cy - (static_cast<double>(y) + 0.5)) / fy;
                    const glm::dvec3 dir_w = R_c2w * glm::dvec3(xn, yn, -1.0);
                    const double t = (wall_z - Cw.z) / dir_w.z;
                    const double wx = Cw.x + t * dir_w.x;
                    const double wy = Cw.y + t * dir_w.y;

                    // Pure smooth matte white interior (|wx| < 0.42 && |wy| < 0.28): ZERO texture!
                    // Surrounded by gently textured off-white wall trim (same base white tone so color-gate steps cleanly off anchor!)
                    double r = 224.0, g = 222.0, b = 218.0;
                    const bool in_blank = (std::abs(wx) < 0.42 && std::abs(wy) < 0.28);
                    if (!in_blank) {
                        const double pat = 18.0 * std::sin(wx * 28.0) * std::cos(wy * 28.0) +
                                           10.0 * std::sin((wx + wy) * 55.0);
                        r = std::clamp(220.0 + pat, 170.0, 250.0);
                        g = std::clamp(218.0 + pat * 0.9, 170.0, 250.0);
                        b = std::clamp(214.0 + pat * 0.8, 170.0, 250.0);
                    }
                    const std::size_t off = (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)) * 4u;
                    buf[off + 0] = static_cast<unsigned char>(std::lround(r));
                    buf[off + 1] = static_cast<unsigned char>(std::lround(g));
                    buf[off + 2] = static_cast<unsigned char>(std::lround(b));
                    buf[off + 3] = 255u;
                }
            }
            views_mem.push_back({ph.id, buf.data(), w, h});
        }
        // Seed 16 sparse SfM points on the textured border so depth bounds are known
        for (int iy = -2; iy <= 2; ++iy) {
            for (int ix = -2; ix <= 2; ++ix) {
                if (std::abs(ix) < 2 && std::abs(iy) < 2) continue;
                gw.environment.points.push_back({{ix * 0.35, iy * 0.24, 0.0}, {0.85f, 0.85f, 0.85f}, SemanticClass::Static, "", 1.0f, ""});
            }
        }
        pw.groups.push_back(gw);

        MvsDenseOptions opts_off;
        opts_off.max_image_dim = 240;
        opts_off.iterations = 3;
        opts_off.enable_ai_depth_fill = false;
        opts_off.enable_planar_prior = false;
        const MvsDenseResult res_off = MvsDenseEngine::reconstruct_dense_from_rgba(pw, "g-wall", views_mem, opts_off);

        MvsDenseOptions opts_on = opts_off;
        opts_on.enable_planar_prior = true;
        const MvsDenseResult res_on = MvsDenseEngine::reconstruct_dense_from_rgba(pw, "g-wall", views_mem, opts_on);

        auto measure_blank_interior = [](const std::vector<EnvironmentPoint>& pts, double& out_rms_z) -> std::size_t {
            std::size_t cnt = 0;
            double sum_z2 = 0.0;
            for (const auto& p : pts) {
                if (std::abs(p.position.x) < 0.34 && std::abs(p.position.y) < 0.20) {
                    ++cnt;
                    sum_z2 += p.position.z * p.position.z;
                }
            }
            out_rms_z = (cnt > 0) ? std::sqrt(sum_z2 / static_cast<double>(cnt)) : 999.0;
            return cnt;
        };

        double rms_off = 999.0, rms_on = 999.0;
        const std::size_t blank_off = measure_blank_interior(res_off.dense_points, rms_off);
        const std::size_t blank_on = measure_blank_interior(res_on.dense_points, rms_on);
        std::cout << "    [Info Planar Prior Wall] blank_pts off=" << blank_off
                  << " -> on=" << blank_on << " (planar_px=" << res_on.planar_prior_pixels
                  << ", rms_z=" << rms_on << "m)\n";
        check(res_on.success && res_on.planar_prior_pixels >= 5000 &&
              blank_on >= blank_off + 200 && rms_on < 0.015,
              "ACMP 8-dir Planar Prior fills blank white wall interior accurately (off=" +
              std::to_string(blank_off) + ", on=" + std::to_string(blank_on) +
              ", rms_z=" + std::to_string(rms_on) + "m)");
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
            auto out_glb = out_json;
            out_glb.replace_extension(".glb");
            std::string perr;
            if (export_mesh_glb(final_preview, out_glb, &perr, out_json.parent_path())) {
                std::cout << "[BENCH] Exported GLB" << (tex_ok ? " (embedded PNG)" : "")
                          << ": " << observe::core::path_to_utf8(out_glb) << "\n";
            }
            auto out_obj = out_json;
            out_obj.replace_extension(".obj");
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
        auto out_glb = ppath;
        out_glb.replace_extension(".glb");
        (void)export_mesh_glb(loaded->groups[0].models.back().preview, out_glb, &err, ppath.parent_path());
        auto out_obj = ppath;
        out_obj.replace_extension(".obj");
        (void)export_mesh_obj(loaded->groups[0].models.back().preview, out_obj, &err, ppath.parent_path());
        std::cout << "[RETEX] Updated project + GLB (embedded PNG) + OBJ (+MTL+PNG): " << observe::core::path_to_utf8(out_glb) << "\n";
        return 0;
    }

    std::cout << "=== Observe SfM Test Suite ===\n";
    test_math_primitives();
    test_end_to_end_multiview_sfm_and_additive();
    std::cout << "=== Finished with " << g_failures << " failure(s) ===\n";
    return g_failures == 0 ? 0 : 1;
}
