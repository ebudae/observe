#include "observe/core/demo_project.hpp"

#include <glm/gtc/constants.hpp>

#include <cmath>
#include <cstdint>

namespace observe::core {

namespace {

// Deterministic LCG for reproducible demo point clouds
struct SimpleRng {
    std::uint32_t state = 1337u;
    float next_unit() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    }
    float range(float lo, float hi) { return lo + (hi - lo) * next_unit(); }
};

void add_box_points(Environment& env,
                    const glm::dvec3& center,
                    const glm::dvec3& half_extents,
                    int count,
                    SemanticClass cls,
                    const std::string& instance_id,
                    SimpleRng& rng) {
    const glm::vec3 base_col = default_color_for(cls);
    for (int i = 0; i < count; ++i) {
        const int face = i % 6;
        double x = rng.range(static_cast<float>(-half_extents.x), static_cast<float>(half_extents.x));
        double y = rng.range(static_cast<float>(-half_extents.y), static_cast<float>(half_extents.y));
        double z = rng.range(static_cast<float>(-half_extents.z), static_cast<float>(half_extents.z));
        if (face == 0) x = half_extents.x;
        else if (face == 1) x = -half_extents.x;
        else if (face == 2) y = half_extents.y;
        else if (face == 3) y = -half_extents.y;
        else if (face == 4) z = half_extents.z;
        else z = -half_extents.z;

        EnvironmentPoint pt;
        pt.position = center + glm::dvec3(x, y, z);
        const float shade = rng.range(0.82f, 1.12f);
        pt.color = glm::clamp(base_col * shade, glm::vec3(0.05f), glm::vec3(1.0f));
        pt.semantic_class = cls;
        pt.instance_id = instance_id;
        pt.confidence = rng.range(0.75f, 1.0f);
        env.points.push_back(std::move(pt));
    }
}

void add_tree_points(Environment& env, const glm::dvec3& base, double height, SimpleRng& rng) {
    // Trunk
    add_box_points(env, base + glm::dvec3(0.0, height * 0.28, 0.0), {0.16, height * 0.28, 0.16},
                   35, SemanticClass::Tree, "", rng);
    // Foliage canopy sphere
    const glm::dvec3 canopy_center = base + glm::dvec3(0.0, height * 0.72, 0.0);
    const double radius = height * 0.34;
    const glm::vec3 col = default_color_for(SemanticClass::Tree);
    for (int i = 0; i < 110; ++i) {
        const double u = rng.range(-1.0f, 1.0f);
        const double theta = rng.range(0.0f, glm::two_pi<float>());
        const double r = radius * std::cbrt(static_cast<double>(rng.range(0.35f, 1.0f)));
        const double s = std::sqrt(std::max(0.0, 1.0 - u * u));
        EnvironmentPoint pt;
        pt.position = canopy_center + glm::dvec3(r * s * std::cos(theta), r * u, r * s * std::sin(theta));
        pt.color = glm::clamp(col * rng.range(0.75f, 1.18f), glm::vec3(0.05f), glm::vec3(1.0f));
        pt.semantic_class = SemanticClass::Tree;
        pt.confidence = 0.65f;
        env.points.push_back(std::move(pt));
    }
}

MeshPreview make_box_mesh(const glm::vec3& center, const glm::vec3& half_extents) {
    MeshPreview mesh;
    const glm::vec3 mn = center - half_extents;
    const glm::vec3 mx = center + half_extents;
    mesh.vertices = {
        {mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z}, {mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z},
        {mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z}, {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z},
    };
    mesh.indices = {
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        3, 2, 6, 3, 6, 7,
        0, 3, 7, 0, 7, 4,
        1, 5, 6, 1, 6, 2
    };
    return mesh;
}

} // namespace

Project create_demo_project() {
    Project proj;
    proj.schema_version = "1.0.0";
    proj.id = "proj-plaza-demo";
    proj.name = "Plaza del Reloj (Demo)";
    proj.root_directory = ".";
    proj.policy_matrix = SemanticPolicyMatrix::make_default();

    // Heterogeneous camera profiles (Rule R-10: mixing mirrorless + phone/drone inside project)
    proj.camera_profiles = {
        {"cam-mirrorless-28", "Camara Full-Frame 28mm", 28.0, 36.0, CameraIntrinsics{2100.0, 2000.0, 1500.0, 48.0}, true},
        {"cam-phone-wide", "Movil Gran Angular 24mm", 24.0, 8.0, CameraIntrinsics{1650.0, 2000.0, 1500.0, 56.0}, false}
    };

    // Global InstanceId catalog (used across photos and for non-destructive group merging)
    proj.instances = {
        {"statue-01", "Estatua Central", SemanticClass::Identified, {0.98f, 0.82f, 0.18f},
         "Monumento central visible desde Plaza Norte y Plaza Sur; ancla clave para fusion."},
        {"arch-north-02", "Arco Norte #2", SemanticClass::Repetitive, {0.68f, 0.50f, 0.96f},
         "Arco repetitivo desambiguado manualmente con ID."}
    };

    SimpleRng rng{2026u};

    // ==================== GROUP 1: Plaza Norte (Manana) ====================
    Group grp_north;
    grp_north.id = "grp-north";
    grp_north.name = "Plaza Norte - Manana";
    grp_north.folder_path = "photos/plaza_norte";
    grp_north.kind = GroupKind::Atomic;
    grp_north.accent_color = {0.28f, 0.74f, 0.98f};
    grp_north.environment.scale_preset = ScalePreset::RoomOrBuilding;
    grp_north.environment.chunk_size_m = 4.0;
    grp_north.environment.chunks = {
        {"chk-n-west", {-1, 0, -1}, {-6.5, 0.0, -5.5}, {0.0, 4.5, 3.5}, 0.02, ChunkState::Clean, 0.90f, {"photo-n01", "photo-n02"}},
        {"chk-n-east", {0, 0, -1}, {0.0, 0.0, -5.5}, {6.5, 4.5, 3.5}, 0.02, ChunkState::Clean, 0.85f, {"photo-n03", "photo-n04", "photo-n05"}}
    };

    // Ground plane points
    for (int i = 0; i < 240; ++i) {
        EnvironmentPoint pt;
        pt.position = {rng.range(-6.5f, 6.5f), rng.range(-0.02f, 0.02f), rng.range(-5.5f, 3.5f)};
        pt.color = glm::clamp(default_color_for(SemanticClass::Ground) * rng.range(0.85f, 1.15f),
                              glm::vec3(0.05f), glm::vec3(1.0f));
        pt.semantic_class = SemanticClass::Ground;
        grp_north.environment.points.push_back(std::move(pt));
    }

    // Central monument (Identified statue-01)
    add_box_points(grp_north.environment, {0.0, 0.55, 0.0}, {0.75, 0.55, 0.75}, 120,
                   SemanticClass::Static, "", rng);
    add_box_points(grp_north.environment, {0.0, 1.85, 0.0}, {0.38, 0.75, 0.38}, 140,
                   SemanticClass::Identified, "statue-01", rng);

    // North facade (Static) + Repetitive arches along Z = -4.8
    add_box_points(grp_north.environment, {0.0, 2.2, -5.0}, {5.6, 2.2, 0.35}, 240,
                   SemanticClass::Static, "", rng);
    for (int arch = -2; arch <= 2; ++arch) {
        const std::string arch_id = (arch == 0) ? "arch-north-02" : "";
        add_box_points(grp_north.environment, {static_cast<double>(arch) * 2.1, 1.5, -4.55}, {0.25, 1.5, 0.22},
                       45, SemanticClass::Repetitive, arch_id, rng);
    }

    // Parked van tagged Intermittent (usable in same-session SfM, excluded from mesh/textures)
    add_box_points(grp_north.environment, {3.4, 0.95, 1.2}, {1.3, 0.9, 0.8}, 120,
                   SemanticClass::Intermittent, "", rng);

    // Walking pedestrian (Person) + cyclist (Dynamic) — excluded from both calculation and model
    add_box_points(grp_north.environment, {-2.4, 0.9, 1.6}, {0.22, 0.85, 0.22}, 35,
                   SemanticClass::Person, "", rng);
    add_box_points(grp_north.environment, {-1.0, 0.75, 2.5}, {0.55, 0.65, 0.22}, 35,
                   SemanticClass::Dynamic, "", rng);

    // Trees on west flank (separate foliage layer)
    add_tree_points(grp_north.environment, {-4.8, 0.0, -1.8}, 3.8, rng);
    add_tree_points(grp_north.environment, {4.9, 0.0, -2.1}, 3.4, rng);

    // Preview models & textures for Group 1
    ModelAsset north_static_model;
    north_static_model.id = "mdl-north-static";
    north_static_model.name = "Fachada Norte y Pedestal";
    north_static_model.layer = ModelLayer::StaticMain;
    north_static_model.mesh_file_path = "groups/north/static_mesh.glb";
    north_static_model.preview = make_box_mesh({0.0f, 2.2f, -5.0f}, {5.6f, 2.2f, 0.35f});
    grp_north.models.push_back(std::move(north_static_model));

    ModelAsset north_statue_submesh;
    north_statue_submesh.id = "mdl-statue-01";
    north_statue_submesh.name = "Submalla Estatua Central (statue-01)";
    north_statue_submesh.layer = ModelLayer::InstanceSubmesh;
    north_statue_submesh.instance_id = "statue-01";
    north_statue_submesh.mesh_file_path = "groups/north/instance_statue-01.glb";
    north_statue_submesh.preview = make_box_mesh({0.0f, 1.85f, 0.0f}, {0.38f, 0.75f, 0.38f});
    grp_north.models.push_back(std::move(north_statue_submesh));

    grp_north.textures.push_back({"tex-north-01", "Atlas Plaza Norte 4K",
                                  "groups/north/albedo.png", "groups/north/normal.png", "groups/north/roughness.png"});

    // 5 photos in Group 1 with slightly noisy Manual Priors + accurate Computed Poses
    for (int i = 0; i < 5; ++i) {
        const double angle = glm::radians(-52.0 + 26.0 * static_cast<double>(i));
        const double radius = 5.4;
        const glm::dvec3 true_pos(radius * std::sin(angle), 1.65, radius * std::cos(angle) - 0.8);
        const glm::dvec3 prior_pos = true_pos + glm::dvec3(rng.range(-0.35f, 0.35f),
                                                           rng.range(-0.15f, 0.15f),
                                                           rng.range(-0.35f, 0.35f));

        Photo ph;
        ph.id = "photo-n0" + std::to_string(i + 1);
        ph.name = "NORTE_00" + std::to_string(i + 1) + ".jpg";
        ph.file_path = "photos/plaza_norte/" + ph.name;
        ph.width = 4000;
        ph.height = 3000;
        ph.capture_session_id = "session-north-morning";
        ph.camera_profile_id = (i < 3) ? "cam-mirrorless-28" : "cam-phone-wide";
        ph.additive_mode = AdditiveMode::FillAndRefine;
        ph.integrated_in_model = true;
        ph.intrinsics.fov_y_deg = 48.0;
        ph.prior_pose = CameraPose::look_at(prior_pos, {0.0, 1.5, -1.2}, Provenance::Manual, 0.78);
        ph.prior_pose->position_sigma_m = 0.6;
        ph.prior_pose->rotation_sigma_deg = 8.0;

        ph.computed_pose = CameraPose::look_at(true_pos, {0.0, 1.5, -1.2}, Provenance::Computed, 0.97);
        ph.computed_pose->reprojection_error_px = 0.42 + 0.05 * static_cast<double>(i);

        // Sample semantic regions for this photo
        ph.regions.push_back({"reg-sky-" + ph.id, SemanticClass::Sky, "",
                              {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.24f}, {0.0f, 0.24f}}, "", Provenance::Manual, 1.0});
        ph.regions.push_back({"reg-statue-" + ph.id, SemanticClass::Identified, "statue-01",
                              {{0.42f, 0.35f}, {0.58f, 0.35f}, {0.58f, 0.70f}, {0.42f, 0.70f}}, "", Provenance::Manual, 1.0});
        ph.regions.push_back({"reg-ground-" + ph.id, SemanticClass::Ground, "",
                              {{0.0f, 0.72f}, {1.0f, 0.72f}, {1.0f, 1.0f}, {0.0f, 1.0f}}, "", Provenance::Manual, 1.0});
        ph.regions.push_back({"reg-arch-" + ph.id, SemanticClass::Repetitive, (i == 2 ? "arch-north-02" : ""),
                              {{0.20f, 0.26f}, {0.80f, 0.26f}, {0.80f, 0.52f}, {0.20f, 0.52f}}, "", Provenance::Manual, 0.9});
        if (i >= 2) {
            ph.regions.push_back({"reg-van-" + ph.id, SemanticClass::Intermittent, "",
                                  {{0.68f, 0.54f}, {0.92f, 0.54f}, {0.92f, 0.76f}, {0.68f, 0.76f}}, "", Provenance::Manual, 0.95});
        }
        if (i == 1) {
            ph.regions.push_back({"reg-person-" + ph.id, SemanticClass::Person, "",
                                  {{0.18f, 0.56f}, {0.28f, 0.56f}, {0.28f, 0.82f}, {0.18f, 0.82f}}, "", Provenance::Manual, 1.0});
        }

        // Sample structural constraints: vertical pillar edge + horizontal cornice + flat horizontal ground
        ph.structural_constraints.push_back({
            "sc-vert-" + ph.id, StructuralConstraintKind::VerticalLine, "Pilar vertical",
            {{0.22f, 0.28f}, {0.22f, 0.58f}}, 3.0, 1.0f, true, Provenance::Manual, 1.0});
        ph.structural_constraints.push_back({
            "sc-horiz-" + ph.id, StructuralConstraintKind::HorizontalLine, "Cornisa horizontal",
            {{0.16f, 0.27f}, {0.84f, 0.27f}}, 0.0, 1.0f, true, Provenance::Manual, 1.0});
        if (i == 0) {
            ph.structural_constraints.push_back({
                "sc-floor-" + ph.id, StructuralConstraintKind::FlatHorizontalPlane, "Suelo plano sin rugosidad",
                {{0.05f, 0.75f}, {0.95f, 0.75f}, {0.95f, 0.96f}, {0.05f, 0.96f}}, 0.0, 1.0f, true, Provenance::Manual, 1.0});
        }

        grp_north.photo_ids.push_back(ph.id);
        proj.photos.push_back(std::move(ph));
    }

    // ==================== GROUP 2: Plaza Sur (Tarde) ====================
    // Captured in its own local frame (later aligned non-destructively into the merged group)
    Group grp_south;
    grp_south.id = "grp-south";
    grp_south.name = "Plaza Sur - Tarde";
    grp_south.folder_path = "photos/plaza_sur";
    grp_south.kind = GroupKind::Atomic;
    grp_south.accent_color = {0.98f, 0.62f, 0.25f};

    for (int i = 0; i < 180; ++i) {
        EnvironmentPoint pt;
        pt.position = {rng.range(-5.8f, 5.8f), rng.range(-0.02f, 0.02f), rng.range(-2.0f, 6.2f)};
        pt.color = glm::clamp(default_color_for(SemanticClass::Ground) * rng.range(0.82f, 1.12f),
                              glm::vec3(0.05f), glm::vec3(1.0f));
        pt.semantic_class = SemanticClass::Ground;
        grp_south.environment.points.push_back(std::move(pt));
    }

    // Shared central monument observed from the south side (same InstanceId statue-01)
    add_box_points(grp_south.environment, {0.0, 1.85, 0.0}, {0.38, 0.75, 0.38}, 100,
                   SemanticClass::Identified, "statue-01", rng);

    // Southern portico (Static) at local Z = +5.2
    add_box_points(grp_south.environment, {0.0, 2.0, 5.2}, {4.8, 2.0, 0.35}, 210,
                   SemanticClass::Static, "", rng);
    add_tree_points(grp_south.environment, {-4.4, 0.0, 3.6}, 3.6, rng);

    ModelAsset south_static_model;
    south_static_model.id = "mdl-south-static";
    south_static_model.name = "Portico Sur";
    south_static_model.layer = ModelLayer::StaticMain;
    south_static_model.mesh_file_path = "groups/south/static_mesh.glb";
    south_static_model.preview = make_box_mesh({0.0f, 2.0f, 5.2f}, {4.8f, 2.0f, 0.35f});
    grp_south.models.push_back(std::move(south_static_model));

    grp_south.textures.push_back({"tex-south-01", "Atlas Plaza Sur 4K",
                                  "groups/south/albedo.png", "groups/south/normal.png", "groups/south/roughness.png"});

    for (int i = 0; i < 4; ++i) {
        const double angle = glm::radians(135.0 + 30.0 * static_cast<double>(i));
        const double radius = 4.9;
        const glm::dvec3 true_pos(radius * std::sin(angle), 1.65, radius * std::cos(angle) + 2.6);
        const glm::dvec3 prior_pos = true_pos + glm::dvec3(rng.range(-0.30f, 0.30f),
                                                           rng.range(-0.12f, 0.12f),
                                                           rng.range(-0.30f, 0.30f));

        Photo ph;
        ph.id = "photo-s0" + std::to_string(i + 1);
        ph.name = "SUR_00" + std::to_string(i + 1) + ".jpg";
        ph.file_path = "photos/plaza_sur/" + ph.name;
        ph.width = 4000;
        ph.height = 3000;
        ph.capture_session_id = "session-south-afternoon";
        ph.camera_profile_id = "cam-phone-wide";
        ph.additive_mode = AdditiveMode::FillAndRefine;
        ph.integrated_in_model = (i < 3); // Photo 4 pending additive integration
        ph.intrinsics.fov_y_deg = 48.0;
        ph.prior_pose = CameraPose::look_at(prior_pos, {0.0, 1.6, 2.0}, Provenance::Manual, 0.80);

        // Leave the last photo with ONLY a manual prior (not yet computed!) so user sees both states clearly.
        if (i < 3) {
            ph.computed_pose = CameraPose::look_at(true_pos, {0.0, 1.6, 2.0}, Provenance::Computed, 0.95);
            ph.computed_pose->reprojection_error_px = 0.51;
        }

        ph.regions.push_back({"reg-statue-" + ph.id, SemanticClass::Identified, "statue-01",
                              {{0.40f, 0.34f}, {0.60f, 0.34f}, {0.60f, 0.68f}, {0.40f, 0.68f}}, "", Provenance::Manual, 1.0});
        ph.regions.push_back({"reg-ground-" + ph.id, SemanticClass::Ground, "",
                              {{0.0f, 0.70f}, {1.0f, 0.70f}, {1.0f, 1.0f}, {0.0f, 1.0f}}, "", Provenance::Manual, 1.0});

        grp_south.photo_ids.push_back(ph.id);
        proj.photos.push_back(std::move(ph));
    }

    proj.groups.push_back(std::move(grp_north));
    proj.groups.push_back(std::move(grp_south));

    return proj;
}

} // namespace observe::core
