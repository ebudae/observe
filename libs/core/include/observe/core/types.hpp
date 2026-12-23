#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace observe::core {

enum class Provenance {
    Manual,
    AiSuggested,
    AiVerified,
    Computed
};

[[nodiscard]] std::string_view to_string(Provenance p) noexcept;
[[nodiscard]] std::optional<Provenance> provenance_from_string(std::string_view s) noexcept;

// Enforces Brain Rule R-03: AI inference must never silently overwrite Manual or AiVerified user work.
[[nodiscard]] bool can_ai_overwrite(Provenance existing) noexcept;

enum class AdditiveMode {
    FillAndRefine, // Default: fill empty regions and improve existing geometry/textures
    FillGapsOnly   // Only fill gaps or low-confidence zones without altering consolidated geometry
};

[[nodiscard]] std::string_view to_string(AdditiveMode m) noexcept;
[[nodiscard]] std::optional<AdditiveMode> additive_mode_from_string(std::string_view s) noexcept;

enum class ScalePreset {
    SmallObject,    // ~0.2m - 2m (30 - 200 photos)
    RoomOrBuilding, // ~2m - 50m (100 - 2000+ photos)
    LargeOutdoor    // ~50m+ drone + ground (thousands of photos)
};

[[nodiscard]] std::string_view to_string(ScalePreset p) noexcept;
[[nodiscard]] std::optional<ScalePreset> scale_preset_from_string(std::string_view s) noexcept;
[[nodiscard]] double default_chunk_size_m(ScalePreset p) noexcept;
[[nodiscard]] double default_voxel_size_m(ScalePreset p) noexcept;

struct Transform3D {
    glm::dvec3 position{0.0, 0.0, 0.0};
    glm::dquat rotation{1.0, 0.0, 0.0, 0.0}; // Unit quaternion (w, x, y, z)
    glm::dvec3 scale{1.0, 1.0, 1.0};

    [[nodiscard]] glm::dmat4 to_matrix() const noexcept;
    [[nodiscard]] glm::dvec3 transform_point(const glm::dvec3& pt) const noexcept;
    [[nodiscard]] static Transform3D compose(const Transform3D& parent, const Transform3D& child) noexcept;
};

struct CameraIntrinsics {
    double focal_length_px = 1800.0;
    double cx = 960.0;
    double cy = 540.0;
    double fov_y_deg = 50.0;
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
};

struct CameraProfile {
    std::string id;
    std::string make_model;       // e.g. "Sony A7 IV 28mm", "iPhone 15 Pro Main", "DJI Mavic 3"
    double focal_mm = 28.0;
    double sensor_width_mm = 36.0;
    CameraIntrinsics intrinsics;
    bool shared_calibration = true;
    int ref_width = 0;            // Reference image width (0 = unspecified/legacy)
    int ref_height = 0;           // Reference image height (distinguishes portrait vs landscape)
};

enum class StructuralConstraintKind {
    VerticalLine,        // Real-world vertical edge aligned with +Y gravity axis
    HorizontalLine,      // Real-world horizontal edge perpendicular to +Y
    FlatHorizontalPlane, // Strictly horizontal flat surface (e.g. floor / tabletop) with zero roughness
    FlatVerticalPlane,   // Strictly vertical flat surface (e.g. wall / facade) with zero roughness
    FlatArbitraryPlane,  // Planar face at any angle with zero roughness
    SmoothSurface        // De-roughen / edge-preserving smooth face without forcing strict planarity
};

[[nodiscard]] std::string_view to_string(StructuralConstraintKind k) noexcept;
[[nodiscard]] std::optional<StructuralConstraintKind> structural_constraint_kind_from_string(std::string_view s) noexcept;

struct StructuralConstraint {
    std::string id;
    StructuralConstraintKind kind = StructuralConstraintKind::VerticalLine;
    std::string label;
    std::vector<glm::vec2> points_uv; // 2 endpoints for lines, 3+ polygon vertices for flat/smooth surfaces
    double known_length_m = 0.0;      // Optional metric length (> 0 calibrates scale)
    float smoothness_strength = 1.0f; // [0..1] roughness removal / planarity strength
    bool enforce_zero_roughness = true;
    Provenance provenance = Provenance::Manual;
    double confidence = 1.0;
};

// Exact manual 2D pixel correspondence ("Tie Point" / Control Point) marked across 2+ photos (Observe 1.1).
// Used for sub-pixel island stitching, orphan photo PnP rescue, high-weight BA anchoring & metric scale.
struct TiePointObservation {
    std::string photo_id;
    glm::vec2 uv{0.5f, 0.5f}; // Normalized [0..1] x [0..1] image coordinates
    double weight = 4.0;      // Relative Bundle Adjustment weight vs automatic SIFT features
};

struct ControlPoint {
    std::string id;   // e.g. "TP-1"
    std::string name; // e.g. "Esquina monitor izq"
    glm::vec3 color{0.96f, 0.28f, 0.78f};
    std::vector<TiePointObservation> observations;
    std::optional<glm::dvec3> world_position; // Populated once triangulated in 3D
    Provenance provenance = Provenance::Manual;
};

// Exact real-world metric distance constraint between two ControlPoints (Observe 1.1).
struct TiePointDistanceConstraint {
    std::string id;
    std::string cp_a_id;
    std::string cp_b_id;
    double distance_m = 1.0;
};

struct CameraPose {
    glm::dvec3 position{0.0, 0.0, 0.0};        // Camera center in meters (right-handed Y-up)
    glm::dquat orientation{1.0, 0.0, 0.0, 0.0}; // Camera-to-world unit quaternion (-Z forward, +Y up)
    Provenance provenance = Provenance::Manual;
    double confidence = 1.0;                   // [0.0, 1.0]
    double position_sigma_m = 0.5;             // Prior uncertainty in meters
    double rotation_sigma_deg = 10.0;          // Prior uncertainty in degrees
    double reprojection_error_px = 0.0;        // Populated for Computed poses

    [[nodiscard]] glm::dmat4 to_world_matrix() const noexcept;
    [[nodiscard]] glm::dvec3 forward() const noexcept;
    [[nodiscard]] glm::dvec3 right() const noexcept;
    [[nodiscard]] glm::dvec3 up() const noexcept;

    [[nodiscard]] CameraPose transformed_by(const Transform3D& parent_transform) const noexcept;
    [[nodiscard]] static CameraPose look_at(const glm::dvec3& eye,
                                            const glm::dvec3& target,
                                            Provenance prov = Provenance::Manual,
                                            double conf = 1.0) noexcept;
};

} // namespace observe::core
