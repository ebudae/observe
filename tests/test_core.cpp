#include "observe/core/demo_project.hpp"
#include "observe/core/exif_reader.hpp"
#include "observe/core/pipeline.hpp"
#include "observe/core/project.hpp"
#include "observe/core/semantics.hpp"
#include "observe/core/serialization.hpp"

#include <glm/gtc/constants.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace observe::core;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] Line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool approx(double a, double b, double eps = 1e-5) {
    return std::abs(a - b) <= eps;
}

void test_default_semantic_policy_matrix() {
    const auto m = SemanticPolicyMatrix::make_default();

    // Sky
    const auto& sky = m.policy_for(SemanticClass::Sky);
    CHECK(sky.sfm_intra_group == SfmUsage::Exclude);
    CHECK(sky.sfm_inter_group == SfmUsage::Exclude);
    CHECK(!sky.include_in_mesh);
    CHECK(!sky.include_in_texture);
    CHECK(sky.environment_role == EnvironmentRole::SkyBackdrop);

    // Static
    const auto& st = m.policy_for(SemanticClass::Static);
    CHECK(st.sfm_intra_group == SfmUsage::Full);
    CHECK(st.sfm_inter_group == SfmUsage::Full);
    CHECK(st.include_in_mesh);
    CHECK(st.include_in_texture);

    // Intermittent: intra-group SfM OK, excluded from inter-group, mesh, textures
    const auto& inter = m.policy_for(SemanticClass::Intermittent);
    CHECK(inter.sfm_intra_group == SfmUsage::Full);
    CHECK(inter.sfm_inter_group == SfmUsage::Exclude);
    CHECK(!inter.include_in_mesh);
    CHECK(!inter.include_in_texture);

    // Dynamic & Person: excluded everywhere
    for (auto cls : {SemanticClass::Dynamic, SemanticClass::Person}) {
        const auto& p = m.policy_for(cls);
        CHECK(p.sfm_intra_group == SfmUsage::Exclude);
        CHECK(p.sfm_inter_group == SfmUsage::Exclude);
        CHECK(!p.include_in_mesh);
        CHECK(!p.include_in_texture);
    }

    // Tree: low weight + separate foliage layer
    const auto& tree = m.policy_for(SemanticClass::Tree);
    CHECK(tree.sfm_intra_group == SfmUsage::LowWeight);
    CHECK(tree.include_in_mesh);
    CHECK(tree.separate_mesh_layer);
    CHECK(tree.sfm_weight < 0.5);

    // Ground: ground plane constraint
    const auto& ground = m.policy_for(SemanticClass::Ground);
    CHECK(ground.environment_role == EnvironmentRole::GroundPlane);
    CHECK(ground.include_in_mesh);

    // Identified: strong weight, supports ID & submesh isolation
    const auto& ident = m.policy_for(SemanticClass::Identified);
    CHECK(ident.supports_instance_id);
    CHECK(ident.isolate_submesh_by_id);
    CHECK(ident.sfm_weight > 1.0);

    // Repetitive: prior gated & supports optional ID disambiguation
    const auto& rep = m.policy_for(SemanticClass::Repetitive);
    CHECK(rep.sfm_intra_group == SfmUsage::PriorGated);
    CHECK(rep.requires_prior_gating);
    CHECK(rep.supports_instance_id);

    // Reflective: excluded from raw SfM, included in mesh & texture with reflection compensation enabled
    const auto& refl = m.policy_for(SemanticClass::Reflective);
    CHECK(refl.sfm_intra_group == SfmUsage::Exclude);
    CHECK(refl.sfm_inter_group == SfmUsage::Exclude);
    CHECK(refl.include_in_mesh);
    CHECK(refl.include_in_texture);
    CHECK(refl.compensate_reflections);
}

void test_correspondence_rules() {
    const auto m = SemanticPolicyMatrix::make_default();

    // Dynamic, Person & Reflective rejected in raw SfM matching
    {
        FeatureCorrespondenceCandidate c;
        c.class_a = SemanticClass::Reflective;
        c.class_b = SemanticClass::Reflective;
        CHECK(!evaluate_correspondence(m, c, MatchContext::IntraGroup).allowed);
    }
    {
        FeatureCorrespondenceCandidate c;
        c.class_a = SemanticClass::Person;
        c.class_b = SemanticClass::Person;
        CHECK(!evaluate_correspondence(m, c, MatchContext::IntraGroup).allowed);
    }
    {
        FeatureCorrespondenceCandidate c;
        c.class_a = SemanticClass::Dynamic;
        c.class_b = SemanticClass::Static;
        CHECK(!evaluate_correspondence(m, c, MatchContext::IntraGroup).allowed);
    }

    // Intermittent allowed within same session intra-group, rejected across sessions or inter-group
    {
        FeatureCorrespondenceCandidate c;
        c.class_a = SemanticClass::Intermittent;
        c.class_b = SemanticClass::Intermittent;
        c.session_a = "sess-1";
        c.session_b = "sess-1";
        CHECK(evaluate_correspondence(m, c, MatchContext::IntraGroup).allowed);
        CHECK(!evaluate_correspondence(m, c, MatchContext::InterGroup).allowed);

        c.session_b = "sess-2";
        CHECK(!evaluate_correspondence(m, c, MatchContext::IntraGroup).allowed);
    }

    // Repetitive rejected if inconsistent with camera priors, allowed if consistent OR same InstanceId
    {
        FeatureCorrespondenceCandidate c;
        c.class_a = SemanticClass::Repetitive;
        c.class_b = SemanticClass::Repetitive;
        c.prior_consistent = false;
        CHECK(!evaluate_correspondence(m, c, MatchContext::IntraGroup).allowed);

        c.prior_consistent = true;
        CHECK(evaluate_correspondence(m, c, MatchContext::IntraGroup).allowed);

        // Explicit matching InstanceId disambiguates repetitive elements
        c.prior_consistent = false;
        c.instance_id_a = "arch-02";
        c.instance_id_b = "arch-02";
        const auto dec = evaluate_correspondence(m, c, MatchContext::InterGroup);
        CHECK(dec.allowed);
        CHECK(dec.weight > m.policy_for(SemanticClass::Repetitive).sfm_weight);
    }

    // Conflicting InstanceIds must always be rejected
    {
        FeatureCorrespondenceCandidate c;
        c.class_a = SemanticClass::Identified;
        c.class_b = SemanticClass::Identified;
        c.instance_id_a = "statue-01";
        c.instance_id_b = "statue-02";
        CHECK(!evaluate_correspondence(m, c, MatchContext::InterGroup).allowed);
    }
}

void test_rule_r03_ai_provenance_protection() {
    Photo ph;
    ph.id = "p1";

    CameraPose manual_pose = CameraPose::look_at({1.0, 2.0, 3.0}, {0.0, 0.0, 0.0}, Provenance::Manual, 1.0);
    CHECK(ph.set_prior_pose_safe(manual_pose));
    CHECK(ph.prior_pose.has_value());

    // AI suggestion must NOT overwrite Manual pose
    CameraPose ai_pose = CameraPose::look_at({9.0, 9.0, 9.0}, {0.0, 0.0, 0.0}, Provenance::AiSuggested, 0.9);
    CHECK(!ph.set_prior_pose_safe(ai_pose));
    CHECK(approx(ph.prior_pose->position.x, 1.0));

    // Manual update CAN overwrite Manual pose
    manual_pose.position.x = 4.5;
    CHECK(ph.set_prior_pose_safe(manual_pose));
    CHECK(approx(ph.prior_pose->position.x, 4.5));

    // Same R-03 rule for semantic regions
    SemanticRegion ai_reg{"r1", SemanticClass::Static, "", {}, "", Provenance::AiSuggested, 0.7};
    CHECK(ph.upsert_region_safe(ai_reg));

    SemanticRegion verified_reg = ai_reg;
    verified_reg.provenance = Provenance::AiVerified;
    CHECK(ph.upsert_region_safe(verified_reg));

    SemanticRegion ai_overwrite = ai_reg;
    ai_overwrite.semantic_class = SemanticClass::Dynamic;
    CHECK(!ph.upsert_region_safe(ai_overwrite));
    CHECK(ph.regions[0].semantic_class == SemanticClass::Static);
}

void test_non_destructive_group_merge_and_cycles() {
    Project proj;

    Photo p1;
    p1.id = "p1";
    p1.name = "P1.jpg";
    p1.prior_pose = CameraPose::look_at({1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}, Provenance::Manual);
    p1.regions.push_back({"r1", SemanticClass::Identified, "anchor-A", {}, "", Provenance::Manual, 1.0});

    Photo p2;
    p2.id = "p2";
    p2.name = "P2.jpg";
    p2.prior_pose = CameraPose::look_at({0.0, 1.0, 2.0}, {0.0, 1.0, 0.0}, Provenance::Manual);
    p2.regions.push_back({"r2", SemanticClass::Identified, "anchor-A", {}, "", Provenance::Manual, 1.0});

    proj.photos = {p1, p2};

    Group g1;
    g1.id = "g1";
    g1.name = "Group 1";
    g1.kind = GroupKind::Atomic;
    g1.photo_ids = {"p1"};
    g1.environment.points.push_back({{1.0, 0.0, 0.0}, {1, 1, 1}, SemanticClass::Static, "", 1.0f, ""});

    Group g2;
    g2.id = "g2";
    g2.name = "Group 2";
    g2.kind = GroupKind::Atomic;
    g2.photo_ids = {"p2"};
    g2.environment.points.push_back({{2.0, 0.0, 0.0}, {1, 1, 1}, SemanticClass::Identified, "anchor-A", 1.0f, ""});

    proj.groups = {g1, g2};

    // Merge with child 2 translated by (+10, 0, 0)
    MergedGroupChild ch1{"g1", Transform3D{}, true, Provenance::Manual};
    MergedGroupChild ch2{"g2", Transform3D{{10.0, 0.0, 0.0}, glm::dquat(1, 0, 0, 0), {1.0, 1.0, 1.0}}, false, Provenance::Manual};

    std::string err;
    Group* merged = proj.create_merged_group("g-merged", "Merged 1+2", {ch1, ch2}, {}, &err);
    CHECK(merged != nullptr);

    // Absorbed source groups must be hidden/archived so photos never appear in multiple active groups (Rule R-04),
    // while their underlying geometry/photos remain completely intact.
    CHECK(!proj.find_group("g1")->visible);
    CHECK(!proj.find_group("g2")->visible);
    CHECK(proj.find_group("g-merged")->visible);
    CHECK(approx(proj.find_group("g2")->environment.points[0].position.x, 2.0));
    CHECK(approx(proj.find_photo("p2")->prior_pose->position.x, 0.0));

    // Resolved merged scene has transformed coordinates + shared InstanceId
    auto scene = proj.resolve_group_scene("g-merged", &err);
    CHECK(scene.has_value());
    CHECK(scene->cameras.size() == 2);
    CHECK(scene->environment_points.size() == 2);
    CHECK(approx(scene->environment_points[1].position.x, 12.0));
    CHECK(approx(scene->cameras[1].world_prior_pose->position.x, 10.0));
    CHECK(scene->shared_instance_ids.size() == 1);
    CHECK(scene->shared_instance_ids[0] == "anchor-A");

    // Nested merge + dirty propagation
    MergedGroupChild nested_ch{"g-merged", Transform3D{{0.0, 5.0, 0.0}, glm::dquat(1, 0, 0, 0), {1.0, 1.0, 1.0}}, false, Provenance::Manual};
    Group* super_merged = proj.create_merged_group("g-super", "Super Merged", {nested_ch}, {}, &err);
    CHECK(super_merged != nullptr);
    CHECK(!proj.find_group("g-merged")->dirty);
    CHECK(!proj.find_group("g-super")->dirty);

    proj.mark_dependents_dirty("g1");
    CHECK(proj.find_group("g-merged")->dirty);
    CHECK(proj.find_group("g-super")->dirty);

    // Cycle prevention checks
    CHECK(proj.would_create_cycle("g-merged", "g-merged"));
    CHECK(proj.would_create_cycle("g-merged", "g-super"));
    CHECK(!proj.would_create_cycle("g-super", "g2"));
}

void test_group_policy_override() {
    Project proj = create_demo_project();
    CHECK(!proj.effective_policy("grp-north", SemanticClass::Intermittent).include_in_mesh);

    SemanticClassPolicy custom = proj.policy_matrix.policy_for(SemanticClass::Intermittent);
    custom.include_in_mesh = true;
    proj.find_group("grp-north")->policy_overrides[SemanticClass::Intermittent] = custom;

    CHECK(proj.effective_policy("grp-north", SemanticClass::Intermittent).include_in_mesh);
    CHECK(!proj.effective_policy("grp-south", SemanticClass::Intermittent).include_in_mesh);
}

void test_json_serialization_roundtrip() {
    const Project original = create_demo_project();
    const std::string json = serialize_project_to_json(original);
    CHECK(!json.empty());

    std::string err;
    auto parsed_opt = deserialize_project_from_json(json, &err);
    CHECK(parsed_opt.has_value());
    if (!parsed_opt) {
        std::cerr << "Deserialize error: " << err << "\n";
        return;
    }

    const Project& parsed = *parsed_opt;
    CHECK(parsed.schema_version == original.schema_version);
    CHECK(parsed.id == original.id);
    CHECK(parsed.name == original.name);
    CHECK(parsed.camera_profiles.size() == original.camera_profiles.size());
    CHECK(parsed.instances.size() == original.instances.size());
    CHECK(parsed.photos.size() == original.photos.size());
    CHECK(parsed.groups.size() == original.groups.size());

    // Check deep fidelity of a photo, prior pose, regions, and merged group
    const Photo* p_orig = original.find_photo("photo-n01");
    const Photo* p_new = parsed.find_photo("photo-n01");
    CHECK(p_orig != nullptr && p_new != nullptr);
    CHECK(p_new->regions.size() == p_orig->regions.size());
    CHECK(p_new->prior_pose.has_value() && p_orig->prior_pose.has_value());
    CHECK(approx(p_new->prior_pose->position.x, p_orig->prior_pose->position.x));
    CHECK(approx(p_new->prior_pose->orientation.w, p_orig->prior_pose->orientation.w));

    const Group* g_orig = original.find_group("grp-north");
    const Group* g_new = parsed.find_group("grp-north");
    CHECK(g_orig != nullptr && g_new != nullptr);
    CHECK(g_new->kind == GroupKind::Atomic);
    CHECK(g_new->photo_ids.size() == g_orig->photo_ids.size());
    CHECK(g_new->models.size() == g_orig->models.size());
    CHECK(g_new->textures.size() == g_orig->textures.size());
    CHECK(g_new->environment.chunks.size() == g_orig->environment.chunks.size());
    CHECK(g_new->environment.scale_preset == g_orig->environment.scale_preset);

    // Also test file save/load round-trip in temp directory
    const auto temp_path = std::filesystem::temp_directory_path() / "observe_roundtrip_test.observe.json";
    CHECK(save_project_file(original, temp_path, &err));
    auto file_loaded = load_project_file(temp_path, &err);
    CHECK(file_loaded.has_value());
    std::error_code ec;
    std::filesystem::remove(temp_path, ec);
}

void test_pipeline_validation_stage() {
    Project proj = create_demo_project();
    PipelineRunner runner;
    runner.add_stage(std::make_unique<SemanticValidationStage>());

    PipelineContext ctx;
    ctx.project = &proj;
    ctx.target_group_id = "grp-north";

    float last_progress = 0.0f;
    const StageResult res = runner.run(ctx, [&](float p, std::string_view) { last_progress = p; });
    CHECK(res.success);
    CHECK(ctx.photos_with_priors == 5);
    CHECK(ctx.identified_regions >= 5);
    CHECK(ctx.excluded_regions >= 5);
    CHECK(approx(static_cast<double>(last_progress), 1.0, 1e-3));
}

void test_additive_chunks_and_camera_profiles() {
    Project proj = create_demo_project();

    // Heterogeneous camera profiles preserved (Rule R-10)
    CHECK(proj.camera_profiles.size() == 2);
    CHECK(proj.find_camera_profile("cam-mirrorless-28") != nullptr);
    CHECK(proj.find_camera_profile("cam-phone-wide") != nullptr);

    // Demo south group has 1 photo pending additive integration (photo-s04)
    const auto south_pending = proj.pending_additive_photos("grp-south");
    CHECK(south_pending.size() == 1);
    CHECK(south_pending[0] == "photo-s04");

    // Add a new photo in FillGapsOnly mode vs FillAndRefine mode on grp-north chunks
    Group* north = proj.find_group("grp-north");
    CHECK(north != nullptr && north->environment.chunks.size() == 2);
    // Lower confidence on east chunk to simulate a gap, lock west chunk? First test FillGapsOnly with high confidence
    north->environment.chunks[0].coverage_confidence = 0.92f; // Consolidated
    north->environment.chunks[1].coverage_confidence = 0.20f; // Gap / low confidence

    Photo new_ph;
    new_ph.id = "photo-additive-1";
    new_ph.name = "ADD_001.jpg";
    new_ph.camera_profile_id = "cam-phone-wide";
    new_ph.additive_mode = AdditiveMode::FillGapsOnly;
    new_ph.integrated_in_model = false;
    new_ph.prior_pose = CameraPose::look_at({0.0, 1.8, 5.5}, {0.0, 1.5, -2.0}, Provenance::Manual, 0.9);
    proj.photos.push_back(new_ph);
    north->photo_ids.push_back(new_ph.id);

    // FillGapsOnly must skip high-confidence clean chunk 0 and only dirty low-confidence chunk 1
    const std::size_t marked_gaps = proj.mark_chunks_dirty_for_photo("grp-north", new_ph.id);
    CHECK(marked_gaps == 1);
    CHECK(north->environment.chunks[0].state == ChunkState::Clean);
    CHECK(north->environment.chunks[1].state == ChunkState::DirtyGeometry);

    // FillAndRefine marks chunk 0 dirty too unless Locked
    proj.find_photo(new_ph.id)->additive_mode = AdditiveMode::FillAndRefine;
    north->environment.chunks[1].state = ChunkState::Locked;
    const std::size_t marked_refine = proj.mark_chunks_dirty_for_photo("grp-north", new_ph.id);
    CHECK(marked_refine == 1);
    CHECK(north->environment.chunks[0].state == ChunkState::DirtyGeometry);
    CHECK(north->environment.chunks[1].state == ChunkState::Locked);
}

void test_panoptic_bitmap_mask() {
    // 1. Label encoding (0 = Unassigned, 1..10 = Sky..Reflective)
    CHECK(!decode_semantic_label(kUnassignedLabel).has_value());
    CHECK(encode_semantic_label(SemanticClass::Sky) == 1);
    CHECK(encode_semantic_label(SemanticClass::Repetitive) == 9);
    CHECK(encode_semantic_label(SemanticClass::Reflective) == 10);
    CHECK(decode_semantic_label(10) == SemanticClass::Reflective);
    CHECK(decode_semantic_label(8) == SemanticClass::Identified);

    SemanticBitmapMask mask(64, 64);
    CHECK(mask.label_at(10, 10) == kUnassignedLabel);

    // 2. Paint rectangle with Identified + InstanceId
    const std::uint16_t statue_idx = mask.intern_instance_id("statue-01");
    CHECK(statue_idx == 1);
    mask.push_undo_snapshot();
    mask.paint_rect(10, 10, 25, 25, encode_semantic_label(SemanticClass::Identified), statue_idx, false);
    CHECK(mask.label_at(15, 15) == encode_semantic_label(SemanticClass::Identified));
    CHECK(mask.instance_id_for_index(mask.instance_index_at(15, 15)) == "statue-01");

    // 3. Protect already assigned pixels when painting Sky over the same area
    mask.push_undo_snapshot();
    mask.paint_rect(0, 0, 30, 30, encode_semantic_label(SemanticClass::Sky), 0, true);
    CHECK(mask.label_at(5, 5) == encode_semantic_label(SemanticClass::Sky));
    CHECK(mask.label_at(15, 15) == encode_semantic_label(SemanticClass::Identified)); // Protected!

    // 4. Eraser (label 0) ALWAYS erases even when protect_assigned = true
    mask.push_undo_snapshot();
    mask.paint_disc(15.0f, 15.0f, 3.0f, kUnassignedLabel, 0, true);
    CHECK(mask.label_at(15, 15) == kUnassignedLabel);
    CHECK(mask.instance_index_at(15, 15) == 0);

    // 5. Undo & Redo
    CHECK(mask.undo());
    CHECK(mask.label_at(15, 15) == encode_semantic_label(SemanticClass::Identified));
    CHECK(mask.redo());
    CHECK(mask.label_at(15, 15) == kUnassignedLabel);

    // 6. Concave/convex polygon scanline fill + Repetitive with disambiguating InstanceId
    const std::uint16_t arch_idx = mask.intern_instance_id("arch-north-02");
    mask.paint_polygon_uv({{0.5f, 0.5f}, {0.9f, 0.5f}, {0.9f, 0.9f}, {0.5f, 0.9f}},
                          encode_semantic_label(SemanticClass::Repetitive), arch_idx, false);
    CHECK(mask.class_at_uv(0.7f, 0.7f) == SemanticClass::Repetitive);
    CHECK(mask.instance_id_at_uv(0.7f, 0.7f) == "arch-north-02");

    // 7. Flood fill on unassigned corner
    const std::size_t filled = mask.flood_fill(60, 2, encode_semantic_label(SemanticClass::Ground), 0);
    CHECK(filled > 100);
    CHECK(mask.label_at(60, 2) == encode_semantic_label(SemanticClass::Ground));

    // 8. Demo photo auto-rasterization into bitmap mask
    Project proj = create_demo_project();
    Photo* ph = proj.find_photo("photo-n01");
    CHECK(ph != nullptr);
    ph->ensure_bitmap_mask(256);
    CHECK(!ph->bitmap_mask.empty());
    CHECK(ph->bitmap_mask.class_at_uv(0.50f, 0.10f) == SemanticClass::Sky);
    CHECK(ph->bitmap_mask.class_at_uv(0.50f, 0.50f) == SemanticClass::Identified);
    CHECK(ph->bitmap_mask.instance_id_at_uv(0.50f, 0.50f) == "statue-01");
    CHECK(ph->bitmap_mask.class_at_uv(0.50f, 0.90f) == SemanticClass::Ground);
}

void test_structural_constraints_and_exif() {
    // 1. Structural constraints serialization round-trip (VerticalLine, HorizontalLine, FlatHorizontalPlane)
    Project proj = create_demo_project();
    const Photo* n1 = proj.find_photo("photo-n01");
    CHECK(n1 != nullptr);
    CHECK(n1->structural_constraints.size() == 3);
    CHECK(n1->structural_constraints[0].kind == StructuralConstraintKind::VerticalLine);
    CHECK(approx(n1->structural_constraints[0].known_length_m, 3.0));
    CHECK(n1->structural_constraints[2].kind == StructuralConstraintKind::FlatHorizontalPlane);
    CHECK(n1->structural_constraints[2].enforce_zero_roughness);

    const std::string json = serialize_project_to_json(proj);
    auto parsed = deserialize_project_from_json(json);
    CHECK(parsed.has_value());
    const Photo* n1_parsed = parsed->find_photo("photo-n01");
    CHECK(n1_parsed != nullptr);
    CHECK(n1_parsed->structural_constraints.size() == 3);
    CHECK(n1_parsed->structural_constraints[0].kind == StructuralConstraintKind::VerticalLine);
    CHECK(approx(n1_parsed->structural_constraints[0].known_length_m, 3.0));
    CHECK(n1_parsed->structural_constraints[2].kind == StructuralConstraintKind::FlatHorizontalPlane);

    // 2. Construct a real minimal JPEG + APP1 Little-Endian EXIF buffer (Model="Pixel 9", Focal35mm=24)
    std::vector<std::uint8_t> jpeg;
    auto push_u16_be = [&](std::uint16_t v) { jpeg.push_back(static_cast<std::uint8_t>(v >> 8)); jpeg.push_back(static_cast<std::uint8_t>(v & 0xFF)); };

    std::vector<std::uint8_t> tiff;
    auto push_u16_le = [&](std::uint16_t v) { tiff.push_back(static_cast<std::uint8_t>(v & 0xFF)); tiff.push_back(static_cast<std::uint8_t>(v >> 8)); };
    auto push_u32_le = [&](std::uint32_t v) {
        tiff.push_back(static_cast<std::uint8_t>(v & 0xFF));
        tiff.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFF));
        tiff.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFF));
        tiff.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFF));
    };

    // TIFF Header (8 bytes): "II", 42, IFD0 offset = 8
    tiff.push_back('I'); tiff.push_back('I');
    push_u16_le(42);
    push_u32_le(8);

    // IFD0 at offset 8: 2 entries (2 + 2*12 + 4 = 30 bytes -> ends at offset 38)
    // String "Pixel 9\0" (8 bytes) placed at offset 38..46; ExifSubIFD placed at offset 46
    push_u16_le(2);
    // Entry 1: Model (0x0110), ASCII(2), count 8, offset 38
    push_u16_le(0x0110); push_u16_le(2); push_u32_le(8); push_u32_le(38);
    // Entry 2: ExifIFD (0x8769), LONG(4), count 1, offset 46
    push_u16_le(0x8769); push_u16_le(4); push_u32_le(1); push_u32_le(46);
    push_u32_le(0); // Next IFD = 0

    const char model_str[] = "Pixel 9";
    for (int i = 0; i < 8; ++i) tiff.push_back(static_cast<std::uint8_t>(model_str[i]));

    // ExifSubIFD at offset 46: 1 entry (FocalLengthIn35mmFilm 0xA405 = 24)
    push_u16_le(1);
    push_u16_le(0xA405); push_u16_le(3); push_u32_le(1); push_u16_le(24); push_u16_le(0);
    push_u32_le(0);

    // Wrap TIFF in JPEG SOI + APP1 ("Exif\0\0")
    jpeg.push_back(0xFF); jpeg.push_back(0xD8);
    jpeg.push_back(0xFF); jpeg.push_back(0xE1);
    push_u16_be(static_cast<std::uint16_t>(2 + 6 + tiff.size()));
    const char exif_hdr[6] = {'E', 'x', 'i', 'f', '\0', '\0'};
    jpeg.insert(jpeg.end(), exif_hdr, exif_hdr + 6);
    jpeg.insert(jpeg.end(), tiff.begin(), tiff.end());
    jpeg.push_back(0xFF); jpeg.push_back(0xD9);

    const ExifMetadata exif = parse_jpeg_exif_bytes(jpeg.data(), jpeg.size());
    CHECK(exif.found);
    CHECK(exif.model == "Pixel 9");
    CHECK(approx(exif.focal_length_35mm_eq, 24.0));

    const auto intr = exif.estimate_intrinsics(4000, 3000);
    CHECK(approx(intr.focal_length_px, (24.0 / 36.0) * 4000.0, 1e-2));
    CHECK(intr.fov_y_deg > 45.0 && intr.fov_y_deg < 65.0);

    // Multiple phone photos with same EXIF must automatically share ONE CameraProfile
    Project phone_proj;
    auto& p1 = phone_proj.find_or_create_camera_profile_from_exif(exif, 4000, 3000);
    const std::string p1_id = p1.id;
    auto& p2 = phone_proj.find_or_create_camera_profile_from_exif(exif, 4000, 3000);
    CHECK(p1_id == p2.id);
    CHECK(phone_proj.camera_profiles.size() == 1);

    // Different focal length (zoomed) creates a separate profile
    ExifMetadata zoomed = exif;
    zoomed.focal_length_35mm_eq = 70.0;
    auto& p3 = phone_proj.find_or_create_camera_profile_from_exif(zoomed, 4000, 3000);
    CHECK(p3.id != p1_id);
    CHECK(phone_proj.camera_profiles.size() == 2);

    // 3. Sharpness / blur detector (Laplacian variance)
    std::vector<std::uint8_t> blurry(32 * 32, 128);
    std::vector<std::uint8_t> sharp(32 * 32, 0);
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            sharp[static_cast<std::size_t>(y) * 32 + x] = ((x + y) & 1) ? 240 : 15;
        }
    }
    const double blur_var = compute_laplacian_variance(blurry.data(), 32, 32);
    const double sharp_var = compute_laplacian_variance(sharp.data(), 32, 32);
    CHECK(blur_var < 1.0);
    CHECK(sharp_var > 5000.0);
}

void test_proxy_guide_objects_and_roundtrip() {
    Project proj = create_demo_project();
    Group* north = proj.find_group("grp-north");
    CHECK(north != nullptr);

    ProxyGuideObject desk;
    desk.id = "guide-01";
    desk.name = "Mesa PC (guia)";
    desk.instance_id = "mesa-pc";
    desk.shape = ProxyGuideShape::Box;
    desk.transform.position = {1.2, 0.38, -0.5};
    desk.transform.scale = {1.6, 0.76, 0.8};
    desk.exact_metric_scale = true;
    desk.tolerance_m = 0.05;
    north->environment.guide_objects.push_back(desk);

    const auto box_mesh = build_proxy_guide_mesh(ProxyGuideShape::Box);
    const auto plane_mesh = build_proxy_guide_mesh(ProxyGuideShape::Plane);
    const auto cyl_mesh = build_proxy_guide_mesh(ProxyGuideShape::Cylinder);
    CHECK(box_mesh.vertices.size() == 8 && box_mesh.indices.size() == 36);
    CHECK(plane_mesh.vertices.size() == 4 && plane_mesh.indices.size() == 6);
    CHECK(cyl_mesh.vertices.size() > 16 && cyl_mesh.indices.size() > 48);

    const auto scene = proj.resolve_group_scene("grp-north");
    CHECK(scene.has_value());
    CHECK(scene->guides.size() == 1);
    CHECK(scene->guides[0].guide.instance_id == "mesa-pc");
    CHECK(approx(scene->guides[0].world_transform.scale.x, 1.6));

    const std::string json = serialize_project_to_json(proj);
    const auto parsed = deserialize_project_from_json(json);
    CHECK(parsed.has_value());
    const Group* parsed_north = parsed->find_group("grp-north");
    CHECK(parsed_north != nullptr);
    CHECK(parsed_north->environment.guide_objects.size() == 1);
    CHECK(parsed_north->environment.guide_objects[0].instance_id == "mesa-pc");
    CHECK(parsed_north->environment.guide_objects[0].exact_metric_scale);
    CHECK(approx(parsed_north->environment.guide_objects[0].tolerance_m, 0.05));
}

} // namespace

int main() {
    test_default_semantic_policy_matrix();
    test_correspondence_rules();
    test_rule_r03_ai_provenance_protection();
    test_non_destructive_group_merge_and_cycles();
    test_group_policy_override();
    test_json_serialization_roundtrip();
    test_pipeline_validation_stage();
    test_additive_chunks_and_camera_profiles();
    test_panoptic_bitmap_mask();
    test_structural_constraints_and_exif();
    test_proxy_guide_objects_and_roundtrip();

    if (g_failures == 0) {
        std::cout << "[PASS] All Observe core tests passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " assertion(s) failed.\n";
    return 1;
}
