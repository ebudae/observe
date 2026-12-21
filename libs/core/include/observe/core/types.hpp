#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <optional>
#include <string>
#include <string_view>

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
