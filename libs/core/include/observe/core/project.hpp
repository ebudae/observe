#pragma once

#include "observe/core/bitmap_mask.hpp"
#include "observe/core/environment.hpp"
#include "observe/core/exif_reader.hpp"
#include "observe/core/semantics.hpp"
#include "observe/core/types.hpp"

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace observe::core {

enum class MaskReviewState {
    Untouched,
    InProgress,
    Reviewed
};

[[nodiscard]] std::string_view to_string(MaskReviewState s) noexcept;
[[nodiscard]] std::optional<MaskReviewState> mask_review_state_from_string(std::string_view s) noexcept;

struct Photo {
    std::string id;
    std::string name;
    std::string file_path;
    int width = 1920;
    int height = 1080;
    std::string capture_session_id = "default-session";
    std::string camera_profile_id; // Optional reference into Project::camera_profiles (Rule R-10)
    AdditiveMode additive_mode = AdditiveMode::FillAndRefine;
    bool integrated_in_model = false;
    double sharpness_score = -1.0; // Laplacian variance (< 0 means not analyzed yet)
    bool excluded_blurry = false;  // Excludes blurry/shaken photos from SfM & texturing
    CameraIntrinsics intrinsics;
    std::optional<CameraPose> prior_pose;
    std::optional<CameraPose> computed_pose;
    std::vector<SemanticRegion> regions;
    std::vector<StructuralConstraint> structural_constraints; // Vertical/horizontal lines & flat/zero-roughness faces
    std::string class_mask_file_path; // Optional indexed 8-bit PNG label map (0=Base/Unassigned, 1..10=classes)
    MaskReviewState mask_review_state = MaskReviewState::Untouched;
    std::uint16_t mask_class_bitmask = 0; // Bit i = SemanticClass(i) present in mask/regions
    std::vector<std::string> mask_instance_ids; // Cached InstanceIds painted in bitmap_mask
    bool mask_dirty = false;          // Transient flag: bitmap_mask modified since last PNG save
    SemanticBitmapMask bitmap_mask;   // In-memory panoptic bitmap mask (lazy initialized on demand)

    // Ensures bitmap_mask is allocated (capped to max_dim preserving aspect) and initialized from regions if empty
    void ensure_bitmap_mask(int max_dim = 1024);
    // Updates lightweight mask_class_bitmask & mask_instance_ids summary from bitmap_mask + regions
    void sync_mask_summary();

    // Enforces Rule R-03: AI suggestions cannot overwrite Manual or AiVerified poses.
    bool set_prior_pose_safe(const CameraPose& pose);
    // Enforces Rule R-03 when updating an existing region by id.
    bool upsert_region_safe(const SemanticRegion& region);

    [[nodiscard]] double aspect_ratio() const noexcept;
};

enum class GroupKind {
    Atomic,
    Merged
};

[[nodiscard]] std::string_view to_string(GroupKind k) noexcept;
[[nodiscard]] std::optional<GroupKind> group_kind_from_string(std::string_view s) noexcept;

struct MergedGroupChild {
    std::string child_group_id;
    Transform3D transform;
    bool locked = false;
    Provenance provenance = Provenance::Manual;
};

enum class AlignmentConstraintType {
    ManualTransform,
    SharedInstanceId,
    VisualBridgePhotos
};

[[nodiscard]] std::string_view to_string(AlignmentConstraintType t) noexcept;
[[nodiscard]] std::optional<AlignmentConstraintType> alignment_constraint_type_from_string(std::string_view s) noexcept;

struct AlignmentConstraint {
    std::string id;
    AlignmentConstraintType type = AlignmentConstraintType::ManualTransform;
    std::string group_a_id;
    std::string group_b_id;
    std::string shared_instance_id;
    std::string photo_a_id;
    std::string photo_b_id;
    double weight = 1.0;
};

struct Group {
    std::string id;
    std::string name;
    std::string folder_path;
    GroupKind kind = GroupKind::Atomic;
    bool visible = true;
    glm::vec3 accent_color{0.35f, 0.72f, 0.95f};

    // Atomic group photo membership
    std::vector<std::string> photo_ids;

    // Optional group-level overrides over the project policy matrix
    std::map<SemanticClass, SemanticClassPolicy> policy_overrides;
    std::optional<SemanticClass> default_unassigned_class_override;

    // Reconstructed visual results for this group
    Environment environment;
    std::vector<ModelAsset> models;
    std::vector<TextureSet> textures;

    // Non-destructive merge graph data (when kind == GroupKind::Merged)
    std::vector<MergedGroupChild> merged_children;
    std::vector<AlignmentConstraint> alignment_constraints;
    bool dirty = false;
};

struct ResolvedCamera {
    std::string photo_id;
    std::string photo_name;
    std::string source_group_id;
    glm::vec3 source_group_color{0.35f, 0.72f, 0.95f};
    std::optional<CameraPose> world_prior_pose;
    std::optional<CameraPose> world_computed_pose;
    double fov_y_deg = 50.0;
    double aspect_ratio = 16.0 / 9.0;
    std::size_t region_count = 0;
};

struct ResolvedModelInstance {
    ModelAsset asset;
    Transform3D world_transform;
    std::string source_group_id;
    glm::vec3 source_group_color{0.35f, 0.72f, 0.95f};
};

struct ResolvedGuideObject {
    ProxyGuideObject guide;
    Transform3D world_transform;
    std::string source_group_id;
};

struct ResolvedGroupScene {
    std::string group_id;
    std::string group_name;
    GroupKind kind = GroupKind::Atomic;
    std::vector<ResolvedCamera> cameras;
    std::vector<EnvironmentPoint> environment_points;
    std::vector<ResolvedModelInstance> models;
    std::vector<ResolvedGuideObject> guides;
    std::vector<std::string> participating_group_ids;
    std::vector<std::string> shared_instance_ids;
};

struct Project {
    std::string schema_version = "1.0.0";
    std::string id = "project-01";
    std::string name = "Untitled Observe Project";
    std::string root_directory;

    SemanticPolicyMatrix policy_matrix = SemanticPolicyMatrix::make_default();
    SemanticClass default_unassigned_class = SemanticClass::Static; // Fallback semantic class for label 0 (Rule R-05)
    std::vector<CameraProfile> camera_profiles;
    std::vector<InstanceDefinition> instances;
    std::vector<ControlPoint> control_points;                   // Manual 2D-2D / 3D Tie Points (Observe 1.1)
    std::vector<TiePointDistanceConstraint> distance_constraints; // Exact metric scale bars between Tie Points
    std::vector<Photo> photos;
    std::vector<Group> groups;

    [[nodiscard]] CameraProfile* find_camera_profile(std::string_view profile_id);
    [[nodiscard]] const CameraProfile* find_camera_profile(std::string_view profile_id) const;
    // Automatically matches or registers a shared CameraProfile from photo EXIF & dimensions (Rule R-10)
    CameraProfile& find_or_create_camera_profile_from_exif(const ExifMetadata& exif, int image_w, int image_h);

    [[nodiscard]] Photo* find_photo(std::string_view photo_id);
    [[nodiscard]] const Photo* find_photo(std::string_view photo_id) const;

    [[nodiscard]] Group* find_group(std::string_view group_id);
    [[nodiscard]] const Group* find_group(std::string_view group_id) const;

    [[nodiscard]] InstanceDefinition* find_instance(std::string_view instance_id);
    [[nodiscard]] const InstanceDefinition* find_instance(std::string_view instance_id) const;

    [[nodiscard]] ControlPoint* find_control_point(std::string_view cp_id);
    [[nodiscard]] const ControlPoint* find_control_point(std::string_view cp_id) const;
    // Sets or updates a photo's 2D UV observation on a ControlPoint (creates ControlPoint if missing).
    ControlPoint& upsert_control_point_observation(std::string_view cp_id,
                                                   std::string_view photo_id,
                                                   const glm::vec2& uv);
    bool remove_control_point_observation(std::string_view cp_id, std::string_view photo_id);

    [[nodiscard]] SemanticClassPolicy effective_policy(std::string_view group_id, SemanticClass cls) const;
    // Composes orthogonal active bit-planes (Base + Modifiers + Overrides) via exact lattice rules (O(1)).
    [[nodiscard]] SemanticClassPolicy effective_policy_for_bits(std::string_view group_id, LayerBits bits) const;
    [[nodiscard]] SemanticClass effective_default_class(std::string_view group_id) const noexcept;

    // Non-destructive group merge operations (Rule R-04)
    [[nodiscard]] bool would_create_cycle(std::string_view parent_group_id,
                                          std::string_view candidate_child_id) const;

    Group* create_merged_group(std::string group_id,
                               std::string group_name,
                               std::vector<MergedGroupChild> children,
                               std::vector<AlignmentConstraint> constraints = {},
                               std::string* error_out = nullptr);

    void mark_dependents_dirty(std::string_view edited_group_id);

    [[nodiscard]] std::optional<ResolvedGroupScene> resolve_group_scene(std::string_view group_id,
                                                                        std::string* error_out = nullptr) const;

    // Additive / incremental spatial chunk helpers (Rule R-09)
    [[nodiscard]] std::vector<std::string> pending_additive_photos(std::string_view group_id) const;
    std::size_t mark_chunks_dirty_for_photo(std::string_view group_id,
                                            std::string_view photo_id,
                                            double max_range_m = 18.0);

    // Cross-photo and cross-group InstanceId helpers
    [[nodiscard]] std::vector<std::string> find_photos_with_instance(std::string_view instance_id) const;
    [[nodiscard]] std::vector<std::string> find_shared_instances(std::string_view group_a_id,
                                                                 std::string_view group_b_id) const;
};

} // namespace observe::core
