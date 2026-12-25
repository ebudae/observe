#include "observe/core/project.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <set>
#include <unordered_set>

namespace observe::core {

bool Photo::set_prior_pose_safe(const CameraPose& pose) {
    if (prior_pose.has_value() && pose.provenance == Provenance::AiSuggested &&
        !can_ai_overwrite(prior_pose->provenance)) {
        return false;
    }
    prior_pose = pose;
    return true;
}

bool Photo::upsert_region_safe(const SemanticRegion& region) {
    for (auto& existing : regions) {
        if (existing.id == region.id) {
            if (region.provenance == Provenance::AiSuggested && !can_ai_overwrite(existing.provenance)) {
                return false;
            }
            existing = region;
            return true;
        }
    }
    regions.push_back(region);
    return true;
}

double Photo::aspect_ratio() const noexcept {
    if (height <= 0 || width <= 0) {
        return 16.0 / 9.0;
    }
    return static_cast<double>(width) / static_cast<double>(height);
}

std::string_view to_string(MaskReviewState s) noexcept {
    switch (s) {
        case MaskReviewState::Untouched: return "Untouched";
        case MaskReviewState::InProgress: return "InProgress";
        case MaskReviewState::Reviewed: return "Reviewed";
    }
    return "Untouched";
}

std::optional<MaskReviewState> mask_review_state_from_string(std::string_view s) noexcept {
    if (s == "Untouched") return MaskReviewState::Untouched;
    if (s == "InProgress") return MaskReviewState::InProgress;
    if (s == "Reviewed") return MaskReviewState::Reviewed;
    return std::nullopt;
}

void Photo::ensure_bitmap_mask(int max_dim) {
    if (!bitmap_mask.empty()) return;

    int mw = width > 0 ? width : 640;
    int mh = height > 0 ? height : 480;
    const int cap = std::max(64, max_dim);
    if (mw > cap || mh > cap) {
        const double scale = static_cast<double>(cap) / static_cast<double>(std::max(mw, mh));
        mw = std::max(1, static_cast<int>(std::round(static_cast<double>(mw) * scale)));
        mh = std::max(1, static_cast<int>(std::round(static_cast<double>(mh) * scale)));
    }

    bitmap_mask.reset(mw, mh);
    if (!regions.empty()) {
        bitmap_mask.rasterize_regions(regions);
    }
    sync_mask_summary();
}

void Photo::sync_mask_summary() {
    std::uint16_t bits = 0;
    std::set<std::string> ids;
    for (const auto& reg : regions) {
        const auto idx = static_cast<std::size_t>(reg.semantic_class);
        if (idx < kSemanticClassCount) {
            bits = static_cast<std::uint16_t>(bits | (1u << idx));
        }
        if (!reg.instance_id.empty()) {
            ids.insert(reg.instance_id);
        }
    }
    if (!bitmap_mask.empty()) {
        const auto counts = bitmap_mask.count_pixels_by_label();
        for (std::size_t c = 0; c < kSemanticClassCount; ++c) {
            if (counts[c + 1] > 0) {
                bits = static_cast<std::uint16_t>(bits | (1u << c));
            }
        }
        for (const auto& inst_id : bitmap_mask.active_instance_ids()) {
            ids.insert(inst_id);
        }
    }
    mask_class_bitmask = bits;
    mask_instance_ids.assign(ids.begin(), ids.end());
}

std::string_view to_string(ProxyGuideShape s) noexcept {
    switch (s) {
        case ProxyGuideShape::Box: return "Box";
        case ProxyGuideShape::Plane: return "Plane";
        case ProxyGuideShape::Cylinder: return "Cylinder";
    }
    return "Box";
}

std::optional<ProxyGuideShape> proxy_guide_shape_from_string(std::string_view s) noexcept {
    if (s == "Box") return ProxyGuideShape::Box;
    if (s == "Plane") return ProxyGuideShape::Plane;
    if (s == "Cylinder") return ProxyGuideShape::Cylinder;
    return std::nullopt;
}

MeshPreview build_proxy_guide_mesh(ProxyGuideShape shape) {
    MeshPreview mesh;
    if (shape == ProxyGuideShape::Box) {
        mesh.vertices = {
            {-0.5f, -0.5f, -0.5f}, { 0.5f, -0.5f, -0.5f}, { 0.5f,  0.5f, -0.5f}, {-0.5f,  0.5f, -0.5f},
            {-0.5f, -0.5f,  0.5f}, { 0.5f, -0.5f,  0.5f}, { 0.5f,  0.5f,  0.5f}, {-0.5f,  0.5f,  0.5f}
        };
        mesh.indices = {
            0, 2, 1, 0, 3, 2, // back
            4, 5, 6, 4, 6, 7, // front
            0, 1, 5, 0, 5, 4, // bottom
            3, 7, 6, 3, 6, 2, // top
            0, 4, 7, 0, 7, 3, // left
            1, 2, 6, 1, 6, 5  // right
        };
    } else if (shape == ProxyGuideShape::Plane) {
        mesh.vertices = {
            {-0.5f, 0.0f, -0.5f}, { 0.5f, 0.0f, -0.5f},
            { 0.5f, 0.0f,  0.5f}, {-0.5f, 0.0f,  0.5f}
        };
        mesh.indices = {0, 1, 2, 0, 2, 3};
    } else {
        // 16-sided unit cylinder (radius 0.5, height 1.0 centered at origin)
        constexpr int kSegs = 16;
        constexpr float kPi = 3.14159265358979323846f;
        mesh.vertices.reserve(static_cast<std::size_t>(kSegs * 2 + 2));
        for (int i = 0; i < kSegs; ++i) {
            const float a = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
            const float x = 0.5f * std::cos(a);
            const float z = 0.5f * std::sin(a);
            mesh.vertices.emplace_back(x, -0.5f, z);
            mesh.vertices.emplace_back(x,  0.5f, z);
        }
        const auto bot_center = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.emplace_back(0.0f, -0.5f, 0.0f);
        const auto top_center = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.emplace_back(0.0f,  0.5f, 0.0f);

        for (int i = 0; i < kSegs; ++i) {
            const auto next = (i + 1) % kSegs;
            const auto b0 = static_cast<std::uint32_t>(i * 2);
            const auto t0 = static_cast<std::uint32_t>(i * 2 + 1);
            const auto b1 = static_cast<std::uint32_t>(next * 2);
            const auto t1 = static_cast<std::uint32_t>(next * 2 + 1);
            mesh.indices.insert(mesh.indices.end(), {b0, b1, t1, b0, t1, t0});
            mesh.indices.insert(mesh.indices.end(), {bot_center, b1, b0});
            mesh.indices.insert(mesh.indices.end(), {top_center, t0, t1});
        }
    }
    return mesh;
}

std::string_view to_string(GroupKind k) noexcept {
    switch (k) {
        case GroupKind::Atomic: return "Atomic";
        case GroupKind::Merged: return "Merged";
    }
    return "Atomic";
}

std::optional<GroupKind> group_kind_from_string(std::string_view s) noexcept {
    if (s == "Atomic") return GroupKind::Atomic;
    if (s == "Merged") return GroupKind::Merged;
    return std::nullopt;
}

std::string_view to_string(AlignmentConstraintType t) noexcept {
    switch (t) {
        case AlignmentConstraintType::ManualTransform: return "ManualTransform";
        case AlignmentConstraintType::SharedInstanceId: return "SharedInstanceId";
        case AlignmentConstraintType::VisualBridgePhotos: return "VisualBridgePhotos";
    }
    return "ManualTransform";
}

std::optional<AlignmentConstraintType> alignment_constraint_type_from_string(std::string_view s) noexcept {
    if (s == "ManualTransform") return AlignmentConstraintType::ManualTransform;
    if (s == "SharedInstanceId") return AlignmentConstraintType::SharedInstanceId;
    if (s == "VisualBridgePhotos") return AlignmentConstraintType::VisualBridgePhotos;
    return std::nullopt;
}

CameraProfile* Project::find_camera_profile(std::string_view profile_id) {
    for (auto& cp : camera_profiles) {
        if (cp.id == profile_id) return &cp;
    }
    return nullptr;
}

const CameraProfile* Project::find_camera_profile(std::string_view profile_id) const {
    for (const auto& cp : camera_profiles) {
        if (cp.id == profile_id) return &cp;
    }
    return nullptr;
}

CameraProfile& Project::find_or_create_camera_profile_from_exif(const ExifMetadata& exif, int image_w, int image_h) {
    const std::string cam_name = exif.display_camera_name();
    const double focal_key = (exif.focal_length_35mm_eq > 0.5)
        ? exif.focal_length_35mm_eq
        : (exif.focal_length_mm > 0.5 ? exif.focal_length_mm : 26.0);

    // Reuse existing shared profile if same camera name, focal length (~0.5mm tolerance), AND same dimensions/orientation
    for (auto& cp : camera_profiles) {
        const bool same_dims = (cp.ref_width == 0 && cp.ref_height == 0) ||
                               (cp.ref_width == image_w && cp.ref_height == image_h);
        if (cp.make_model == cam_name && std::abs(cp.focal_mm - focal_key) < 0.5 && same_dims) {
            if (cp.ref_width == 0 && image_w > 0 && image_h > 0) {
                cp.ref_width = image_w;
                cp.ref_height = image_h;
            }
            return cp;
        }
    }

    CameraProfile cp;
    cp.id = "cam-" + std::to_string(camera_profiles.size() + 1);
    cp.make_model = cam_name;
    cp.focal_mm = focal_key;
    cp.sensor_width_mm = 36.0;
    cp.ref_width = image_w;
    cp.ref_height = image_h;
    cp.intrinsics = exif.estimate_intrinsics(image_w, image_h);
    cp.shared_calibration = true;
    camera_profiles.push_back(std::move(cp));
    return camera_profiles.back();
}

Photo* Project::find_photo(std::string_view photo_id) {
    for (auto& p : photos) {
        if (p.id == photo_id) return &p;
    }
    return nullptr;
}

const Photo* Project::find_photo(std::string_view photo_id) const {
    for (const auto& p : photos) {
        if (p.id == photo_id) return &p;
    }
    return nullptr;
}

Group* Project::find_group(std::string_view group_id) {
    for (auto& g : groups) {
        if (g.id == group_id) return &g;
    }
    return nullptr;
}

const Group* Project::find_group(std::string_view group_id) const {
    for (const auto& g : groups) {
        if (g.id == group_id) return &g;
    }
    return nullptr;
}

InstanceDefinition* Project::find_instance(std::string_view instance_id) {
    for (auto& inst : instances) {
        if (inst.id == instance_id) return &inst;
    }
    return nullptr;
}

const InstanceDefinition* Project::find_instance(std::string_view instance_id) const {
    for (const auto& inst : instances) {
        if (inst.id == instance_id) return &inst;
    }
    return nullptr;
}

SemanticClassPolicy Project::effective_policy(std::string_view group_id, SemanticClass cls) const {
    if (const Group* g = find_group(group_id)) {
        const auto it = g->policy_overrides.find(cls);
        if (it != g->policy_overrides.end()) {
            return it->second;
        }
    }
    return policy_matrix.policy_for(cls);
}

SemanticClassPolicy Project::effective_policy_for_bits(std::string_view group_id, LayerBits bits) const {
    const LayerBits sem = bits & kAllSemanticClassBitMask;
    SemanticClassPolicy out{};
    if (sem == 0) {
        out = effective_policy(group_id, effective_default_class(group_id));
    } else {
        auto min_usage = [](SfmUsage a, SfmUsage b) noexcept -> SfmUsage {
            return (static_cast<int>(a) <= static_cast<int>(b)) ? a : b;
        };

        bool first = true;
        bool has_identified = false;
        double identified_w = 1.5;
        bool has_non_identified = false;
        double min_non_id_w = 1e9;

        for (std::size_t c = 0; c < kSemanticClassCount; ++c) {
            if ((sem & (LayerBits{1} << c)) == 0) continue;
            const auto cls = static_cast<SemanticClass>(c);
            const SemanticClassPolicy p = effective_policy(group_id, cls);
            if (cls == SemanticClass::Identified) {
                has_identified = true;
                identified_w = p.sfm_weight;
            } else {
                has_non_identified = true;
                min_non_id_w = std::min(min_non_id_w, p.sfm_weight);
            }

            if (first) {
                out = p;
                first = false;
            } else {
                out.sfm_intra_group = min_usage(out.sfm_intra_group, p.sfm_intra_group);
                out.sfm_inter_group = min_usage(out.sfm_inter_group, p.sfm_inter_group);
                out.include_in_mesh = out.include_in_mesh && p.include_in_mesh;
                out.include_in_texture = out.include_in_texture && p.include_in_texture;
                out.separate_mesh_layer = out.separate_mesh_layer || p.separate_mesh_layer;
                out.requires_prior_gating = out.requires_prior_gating || p.requires_prior_gating;
                out.supports_instance_id = out.supports_instance_id || p.supports_instance_id;
                out.isolate_submesh_by_id = out.isolate_submesh_by_id || p.isolate_submesh_by_id;
                out.compensate_reflections = out.compensate_reflections || p.compensate_reflections;
                if (p.environment_role == EnvironmentRole::SkyBackdrop) {
                    out.environment_role = EnvironmentRole::SkyBackdrop;
                } else if (p.environment_role == EnvironmentRole::GroundPlane &&
                           out.environment_role == EnvironmentRole::None) {
                    out.environment_role = EnvironmentRole::GroundPlane;
                }
            }
        }

        if (out.sfm_intra_group == SfmUsage::Exclude) {
            out.sfm_weight = 0.0;
        } else if (has_identified) {
            out.sfm_weight = has_non_identified
                ? ((min_non_id_w >= 1.0) ? std::max(min_non_id_w, identified_w) : min_non_id_w)
                : identified_w;
        } else if (has_non_identified) {
            out.sfm_weight = min_non_id_w;
        }
    }

    // Apply Axis-4 per-pixel pipeline override flags
    if ((bits & kBitForceExcludeSfM) != 0) {
        out.sfm_intra_group = SfmUsage::Exclude;
        out.sfm_inter_group = SfmUsage::Exclude;
        out.sfm_weight = 0.0;
    }
    if ((bits & kBitForceExcludeMVS) != 0) {
        out.include_in_mesh = false;
    }
    if ((bits & kBitForceExcludeTexture) != 0) {
        out.include_in_texture = false;
    }
    if ((bits & kBitAnchorHighWeight) != 0 && out.sfm_intra_group != SfmUsage::Exclude) {
        out.sfm_weight = std::max(out.sfm_weight, 1.5);
    }
    return out;
}

SemanticClass Project::effective_default_class(std::string_view group_id) const noexcept {
    if (const Group* g = find_group(group_id)) {
        if (g->default_unassigned_class_override.has_value()) {
            return *g->default_unassigned_class_override;
        }
    }
    return default_unassigned_class;
}

namespace {

bool can_reach_group(const Project& project,
                     std::string_view start_id,
                     std::string_view target_id,
                     std::unordered_set<std::string>& visited) {
    if (start_id == target_id) {
        return true;
    }
    if (!visited.insert(std::string(start_id)).second) {
        return false;
    }
    const Group* g = project.find_group(start_id);
    if (!g || g->kind != GroupKind::Merged) {
        return false;
    }
    for (const auto& child : g->merged_children) {
        if (can_reach_group(project, child.child_group_id, target_id, visited)) {
            return true;
        }
    }
    return false;
}

void collect_instance_ids_recursive(const Project& project,
                                    std::string_view group_id,
                                    std::unordered_set<std::string>& visited_groups,
                                    std::set<std::string>& out_ids) {
    if (!visited_groups.insert(std::string(group_id)).second) {
        return;
    }
    const Group* g = project.find_group(group_id);
    if (!g) return;

    if (g->kind == GroupKind::Atomic) {
        for (const auto& pid : g->photo_ids) {
            if (const Photo* p = project.find_photo(pid)) {
                for (const auto& reg : p->regions) {
                    if (!reg.instance_id.empty()) {
                        out_ids.insert(reg.instance_id);
                    }
                }
                for (const auto& mid : p->mask_instance_ids) {
                    if (!mid.empty()) out_ids.insert(mid);
                }
                if (!p->bitmap_mask.empty()) {
                    for (const auto& bid : p->bitmap_mask.active_instance_ids()) {
                        out_ids.insert(bid);
                    }
                }
            }
        }
        for (const auto& pt : g->environment.points) {
            if (!pt.instance_id.empty()) {
                out_ids.insert(pt.instance_id);
            }
        }
        for (const auto& gd : g->environment.guide_objects) {
            if (!gd.instance_id.empty()) {
                out_ids.insert(gd.instance_id);
            }
        }
    } else {
        for (const auto& child : g->merged_children) {
            collect_instance_ids_recursive(project, child.child_group_id, visited_groups, out_ids);
        }
    }
}

bool resolve_recursive(const Project& project,
                       std::string_view group_id,
                       const Transform3D& world_xform,
                       std::unordered_set<std::string>& active_stack,
                       ResolvedGroupScene& out_scene,
                       std::map<std::string, std::set<std::string>>& instance_to_groups,
                       std::string* error_out) {
    if (!active_stack.insert(std::string(group_id)).second) {
        if (error_out) {
            *error_out = "Cycle detected in group merge graph involving group '" + std::string(group_id) + "'";
        }
        return false;
    }

    const Group* g = project.find_group(group_id);
    if (!g) {
        active_stack.erase(std::string(group_id));
        if (error_out) {
            *error_out = "Referenced group not found: '" + std::string(group_id) + "'";
        }
        return false;
    }

    if (g->kind == GroupKind::Atomic) {
        out_scene.participating_group_ids.push_back(g->id);

        for (const auto& pid : g->photo_ids) {
            const Photo* photo = project.find_photo(pid);
            if (!photo) continue;

            ResolvedCamera cam;
            cam.photo_id = photo->id;
            cam.photo_name = photo->name;
            cam.source_group_id = g->id;
            cam.source_group_color = g->accent_color;
            cam.fov_y_deg = photo->intrinsics.fov_y_deg;
            cam.aspect_ratio = photo->aspect_ratio();
            cam.region_count = photo->regions.size();

            if (photo->prior_pose.has_value()) {
                cam.world_prior_pose = photo->prior_pose->transformed_by(world_xform);
            }
            if (photo->computed_pose.has_value()) {
                cam.world_computed_pose = photo->computed_pose->transformed_by(world_xform);
            }

            for (const auto& reg : photo->regions) {
                if (!reg.instance_id.empty()) {
                    instance_to_groups[reg.instance_id].insert(g->id);
                }
            }
            for (const auto& mid : photo->mask_instance_ids) {
                if (!mid.empty()) {
                    instance_to_groups[mid].insert(g->id);
                }
            }
            if (!photo->bitmap_mask.empty()) {
                for (const auto& bid : photo->bitmap_mask.active_instance_ids()) {
                    instance_to_groups[bid].insert(g->id);
                }
            }

            out_scene.cameras.push_back(std::move(cam));
        }

        for (const auto& pt : g->environment.points) {
            EnvironmentPoint transformed = pt;
            transformed.position = world_xform.transform_point(pt.position);
            transformed.source_group_id = g->id;
            if (!transformed.instance_id.empty()) {
                instance_to_groups[transformed.instance_id].insert(g->id);
            }
            out_scene.environment_points.push_back(std::move(transformed));
        }

        for (const auto& model : g->models) {
            ResolvedModelInstance inst;
            inst.asset = model;
            inst.world_transform = world_xform;
            inst.source_group_id = g->id;
            inst.source_group_color = g->accent_color;
            out_scene.models.push_back(std::move(inst));
        }

        for (const auto& guide : g->environment.guide_objects) {
            ResolvedGuideObject rg;
            rg.guide = guide;
            rg.world_transform = Transform3D::compose(world_xform, guide.transform);
            rg.source_group_id = g->id;
            if (!guide.instance_id.empty()) {
                instance_to_groups[guide.instance_id].insert(g->id);
            }
            out_scene.guides.push_back(std::move(rg));
        }
    } else {
        for (const auto& child : g->merged_children) {
            const Group* child_group = project.find_group(child.child_group_id);
            if (!child_group) {
                active_stack.erase(std::string(group_id));
                if (error_out) {
                    *error_out = "Merged group '" + g->id + "' references missing child '" + child.child_group_id + "'";
                }
                return false;
            }
            // Note: Source child groups are intentionally hidden/archived (visible=false) when merged
            // so a photo never appears in multiple active groups simultaneously; resolving the merged
            // group always traverses its archived children.
            const Transform3D child_world = Transform3D::compose(world_xform, child.transform);
            if (!resolve_recursive(project, child.child_group_id, child_world, active_stack,
                                   out_scene, instance_to_groups, error_out)) {
                active_stack.erase(std::string(group_id));
                return false;
            }
        }
    }

    active_stack.erase(std::string(group_id));
    return true;
}

} // namespace

bool Project::would_create_cycle(std::string_view parent_group_id,
                                 std::string_view candidate_child_id) const {
    if (parent_group_id == candidate_child_id) {
        return true;
    }
    std::unordered_set<std::string> visited;
    return can_reach_group(*this, candidate_child_id, parent_group_id, visited);
}

Group* Project::create_merged_group(std::string group_id,
                                    std::string group_name,
                                    std::vector<MergedGroupChild> children,
                                    std::vector<AlignmentConstraint> constraints,
                                    std::string* error_out) {
    if (group_id.empty()) {
        if (error_out) *error_out = "Merged group id cannot be empty";
        return nullptr;
    }
    if (find_group(group_id) != nullptr) {
        if (error_out) *error_out = "Group id already exists: " + group_id;
        return nullptr;
    }
    if (children.empty()) {
        if (error_out) *error_out = "Merged group requires at least one child group";
        return nullptr;
    }

    for (const auto& child : children) {
        if (find_group(child.child_group_id) == nullptr) {
            if (error_out) *error_out = "Child group does not exist: " + child.child_group_id;
            return nullptr;
        }
        if (would_create_cycle(group_id, child.child_group_id)) {
            if (error_out) *error_out = "Merging would introduce a cycle with child: " + child.child_group_id;
            return nullptr;
        }
    }

    // Rule R-04: Hide/archive absorbed child groups so no photo belongs to multiple active groups at once.
    for (const auto& child : children) {
        if (Group* cg = find_group(child.child_group_id)) {
            cg->visible = false;
        }
    }

    Group merged;
    merged.id = std::move(group_id);
    merged.name = std::move(group_name);
    merged.kind = GroupKind::Merged;
    merged.visible = true;
    merged.accent_color = {0.32f, 0.92f, 0.65f};
    merged.merged_children = std::move(children);
    merged.alignment_constraints = std::move(constraints);
    merged.dirty = false;

    groups.push_back(std::move(merged));
    return &groups.back();
}

void Project::mark_dependents_dirty(std::string_view edited_group_id) {
    std::unordered_set<std::string> dirty_set;
    dirty_set.insert(std::string(edited_group_id));

    bool changed = true;
    while (changed) {
        changed = false;
        for (auto& g : groups) {
            if (g.kind != GroupKind::Merged) continue;
            if (dirty_set.contains(g.id)) continue;

            for (const auto& child : g.merged_children) {
                if (dirty_set.contains(child.child_group_id)) {
                    g.dirty = true;
                    dirty_set.insert(g.id);
                    changed = true;
                    break;
                }
            }
        }
    }
}

std::optional<ResolvedGroupScene> Project::resolve_group_scene(std::string_view group_id,
                                                               std::string* error_out) const {
    const Group* root = find_group(group_id);
    if (!root) {
        if (error_out) *error_out = "Group not found: " + std::string(group_id);
        return std::nullopt;
    }

    ResolvedGroupScene scene;
    scene.group_id = root->id;
    scene.group_name = root->name;
    scene.kind = root->kind;

    std::unordered_set<std::string> active_stack;
    std::map<std::string, std::set<std::string>> instance_to_groups;

    if (!resolve_recursive(*this, group_id, Transform3D{}, active_stack, scene, instance_to_groups, error_out)) {
        return std::nullopt;
    }

    for (const auto& [inst_id, grp_set] : instance_to_groups) {
        if (grp_set.size() >= 2) {
            scene.shared_instance_ids.push_back(inst_id);
        }
    }

    return scene;
}

std::vector<std::string> Project::pending_additive_photos(std::string_view group_id) const {
    std::vector<std::string> pending;
    const Group* g = find_group(group_id);
    if (!g) return pending;
    for (const auto& pid : g->photo_ids) {
        if (const Photo* p = find_photo(pid)) {
            if (!p->integrated_in_model && !p->excluded_blurry) {
                pending.push_back(p->id);
            }
        }
    }
    return pending;
}

std::size_t Project::mark_chunks_dirty_for_photo(std::string_view group_id,
                                                 std::string_view photo_id,
                                                 double max_range_m) {
    Group* g = find_group(group_id);
    const Photo* photo = find_photo(photo_id);
    if (!g || !photo) return 0;

    const auto& pose_opt = photo->computed_pose.has_value() ? photo->computed_pose : photo->prior_pose;
    if (!pose_opt.has_value()) return 0;

    const glm::dvec3 cam_pos = pose_opt->position;
    const glm::dvec3 cam_fwd = pose_opt->forward();

    std::size_t marked = 0;
    for (auto& chunk : g->environment.chunks) {
        if (chunk.state == ChunkState::Locked) {
            continue;
        }
        // In FillGapsOnly mode, skip already consolidated high-confidence clean chunks
        if (photo->additive_mode == AdditiveMode::FillGapsOnly &&
            chunk.state == ChunkState::Clean &&
            chunk.coverage_confidence >= 0.75f) {
            continue;
        }

        const glm::dvec3 center = (chunk.bbox_min + chunk.bbox_max) * 0.5;
        const double radius = glm::length(chunk.bbox_max - chunk.bbox_min) * 0.5;
        const glm::dvec3 to_chunk = center - cam_pos;
        const double dist = glm::length(to_chunk);
        const double proj_fwd = glm::dot(to_chunk, cam_fwd);

        // Coarse frustum sphere test: chunk is within range and in front of camera plane
        if (dist <= (max_range_m + radius) && proj_fwd >= -radius) {
            chunk.state = ChunkState::DirtyGeometry;
            ++marked;
        }
    }
    return marked;
}

std::vector<std::string> Project::find_photos_with_instance(std::string_view instance_id) const {
    std::vector<std::string> result;
    if (instance_id.empty()) return result;

    for (const auto& p : photos) {
        bool found = false;
        for (const auto& reg : p.regions) {
            if (reg.instance_id == instance_id) {
                found = true;
                break;
            }
        }
        if (!found) {
            for (const auto& mid : p.mask_instance_ids) {
                if (mid == instance_id) {
                    found = true;
                    break;
                }
            }
        }
        if (!found && !p.bitmap_mask.empty()) {
            for (const auto& bid : p.bitmap_mask.active_instance_ids()) {
                if (bid == instance_id) {
                    found = true;
                    break;
                }
            }
        }
        if (found) {
            result.push_back(p.id);
        }
    }
    return result;
}

std::vector<std::string> Project::find_shared_instances(std::string_view group_a_id,
                                                        std::string_view group_b_id) const {
    std::unordered_set<std::string> vis_a;
    std::unordered_set<std::string> vis_b;
    std::set<std::string> ids_a;
    std::set<std::string> ids_b;

    collect_instance_ids_recursive(*this, group_a_id, vis_a, ids_a);
    collect_instance_ids_recursive(*this, group_b_id, vis_b, ids_b);

    std::vector<std::string> shared;
    std::set_intersection(ids_a.begin(), ids_a.end(),
                          ids_b.begin(), ids_b.end(),
                          std::back_inserter(shared));
    return shared;
}

ControlPoint* Project::find_control_point(std::string_view cp_id) {
    for (auto& cp : control_points) {
        if (cp.id == cp_id) return &cp;
    }
    return nullptr;
}

const ControlPoint* Project::find_control_point(std::string_view cp_id) const {
    for (const auto& cp : control_points) {
        if (cp.id == cp_id) return &cp;
    }
    return nullptr;
}

ControlPoint& Project::upsert_control_point_observation(std::string_view cp_id,
                                                        std::string_view photo_id,
                                                        const glm::vec2& uv) {
    ControlPoint* cp = find_control_point(cp_id);
    if (!cp) {
        static constexpr glm::vec3 kCpPalette[8] = {
            {0.98f, 0.28f, 0.72f}, {0.22f, 0.94f, 0.86f}, {0.98f, 0.80f, 0.18f}, {0.42f, 0.96f, 0.34f},
            {0.98f, 0.45f, 0.22f}, {0.58f, 0.48f, 0.98f}, {0.96f, 0.96f, 0.30f}, {0.32f, 0.74f, 0.98f}
        };
        ControlPoint created;
        created.id = std::string(cp_id);
        created.name = std::string(cp_id);
        created.color = kCpPalette[control_points.size() % 8];
        created.provenance = Provenance::Manual;
        control_points.push_back(std::move(created));
        cp = &control_points.back();
    }
    const glm::vec2 clamped(std::clamp(uv.x, 0.0f, 1.0f), std::clamp(uv.y, 0.0f, 1.0f));
    for (auto& obs : cp->observations) {
        if (obs.photo_id == photo_id) {
            obs.uv = clamped;
            return *cp;
        }
    }
    cp->observations.push_back({std::string(photo_id), clamped, 4.0});
    return *cp;
}

bool Project::remove_control_point_observation(std::string_view cp_id, std::string_view photo_id) {
    ControlPoint* cp = find_control_point(cp_id);
    if (!cp) return false;
    const auto old_sz = cp->observations.size();
    cp->observations.erase(
        std::remove_if(cp->observations.begin(), cp->observations.end(),
                       [&](const TiePointObservation& o) { return o.photo_id == photo_id; }),
        cp->observations.end());
    return cp->observations.size() != old_sz;
}

} // namespace observe::core
