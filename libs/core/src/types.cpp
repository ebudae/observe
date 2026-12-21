#include "observe/core/types.hpp"

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>

#include <cmath>

namespace observe::core {

std::string_view to_string(Provenance p) noexcept {
    switch (p) {
        case Provenance::Manual: return "Manual";
        case Provenance::AiSuggested: return "AiSuggested";
        case Provenance::AiVerified: return "AiVerified";
        case Provenance::Computed: return "Computed";
    }
    return "Manual";
}

std::optional<Provenance> provenance_from_string(std::string_view s) noexcept {
    if (s == "Manual") return Provenance::Manual;
    if (s == "AiSuggested") return Provenance::AiSuggested;
    if (s == "AiVerified") return Provenance::AiVerified;
    if (s == "Computed") return Provenance::Computed;
    return std::nullopt;
}

bool can_ai_overwrite(Provenance existing) noexcept {
    return existing != Provenance::Manual && existing != Provenance::AiVerified;
}

std::string_view to_string(AdditiveMode m) noexcept {
    switch (m) {
        case AdditiveMode::FillAndRefine: return "FillAndRefine";
        case AdditiveMode::FillGapsOnly: return "FillGapsOnly";
    }
    return "FillAndRefine";
}

std::optional<AdditiveMode> additive_mode_from_string(std::string_view s) noexcept {
    if (s == "FillAndRefine") return AdditiveMode::FillAndRefine;
    if (s == "FillGapsOnly") return AdditiveMode::FillGapsOnly;
    return std::nullopt;
}

std::string_view to_string(ScalePreset p) noexcept {
    switch (p) {
        case ScalePreset::SmallObject: return "SmallObject";
        case ScalePreset::RoomOrBuilding: return "RoomOrBuilding";
        case ScalePreset::LargeOutdoor: return "LargeOutdoor";
    }
    return "RoomOrBuilding";
}

std::optional<ScalePreset> scale_preset_from_string(std::string_view s) noexcept {
    if (s == "SmallObject") return ScalePreset::SmallObject;
    if (s == "RoomOrBuilding") return ScalePreset::RoomOrBuilding;
    if (s == "LargeOutdoor") return ScalePreset::LargeOutdoor;
    return std::nullopt;
}

double default_chunk_size_m(ScalePreset p) noexcept {
    switch (p) {
        case ScalePreset::SmallObject: return 0.25;
        case ScalePreset::RoomOrBuilding: return 2.0;
        case ScalePreset::LargeOutdoor: return 8.0;
    }
    return 2.0;
}

double default_voxel_size_m(ScalePreset p) noexcept {
    switch (p) {
        case ScalePreset::SmallObject: return 0.002;
        case ScalePreset::RoomOrBuilding: return 0.02;
        case ScalePreset::LargeOutdoor: return 0.08;
    }
    return 0.02;
}

std::string_view to_string(StructuralConstraintKind k) noexcept {
    switch (k) {
        case StructuralConstraintKind::VerticalLine: return "VerticalLine";
        case StructuralConstraintKind::HorizontalLine: return "HorizontalLine";
        case StructuralConstraintKind::FlatHorizontalPlane: return "FlatHorizontalPlane";
        case StructuralConstraintKind::FlatVerticalPlane: return "FlatVerticalPlane";
        case StructuralConstraintKind::FlatArbitraryPlane: return "FlatArbitraryPlane";
        case StructuralConstraintKind::SmoothSurface: return "SmoothSurface";
    }
    return "VerticalLine";
}

std::optional<StructuralConstraintKind> structural_constraint_kind_from_string(std::string_view s) noexcept {
    if (s == "VerticalLine") return StructuralConstraintKind::VerticalLine;
    if (s == "HorizontalLine") return StructuralConstraintKind::HorizontalLine;
    if (s == "FlatHorizontalPlane") return StructuralConstraintKind::FlatHorizontalPlane;
    if (s == "FlatVerticalPlane") return StructuralConstraintKind::FlatVerticalPlane;
    if (s == "FlatArbitraryPlane") return StructuralConstraintKind::FlatArbitraryPlane;
    if (s == "SmoothSurface") return StructuralConstraintKind::SmoothSurface;
    return std::nullopt;
}

namespace {

glm::dquat safe_normalize_quat(const glm::dquat& q) noexcept {
    if (!std::isfinite(q.w) || !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
        return {1.0, 0.0, 0.0, 0.0};
    }
    const double n2 = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if (n2 < 1e-12) {
        return {1.0, 0.0, 0.0, 0.0};
    }
    return glm::normalize(q);
}

} // namespace

glm::dmat4 Transform3D::to_matrix() const noexcept {
    const glm::dmat4 t = glm::translate(glm::dmat4(1.0), position);
    const glm::dmat4 r = glm::toMat4(safe_normalize_quat(rotation));
    const glm::dmat4 s = glm::scale(glm::dmat4(1.0), scale);
    return t * r * s;
}

glm::dvec3 Transform3D::transform_point(const glm::dvec3& pt) const noexcept {
    const glm::dquat q = safe_normalize_quat(rotation);
    return position + (q * (scale * pt));
}

Transform3D Transform3D::compose(const Transform3D& parent, const Transform3D& child) noexcept {
    Transform3D out;
    out.scale = parent.scale * child.scale;
    out.rotation = safe_normalize_quat(safe_normalize_quat(parent.rotation) * safe_normalize_quat(child.rotation));
    out.position = parent.transform_point(child.position);
    return out;
}

glm::dmat4 CameraPose::to_world_matrix() const noexcept {
    const glm::dmat4 t = glm::translate(glm::dmat4(1.0), position);
    const glm::dmat4 r = glm::toMat4(safe_normalize_quat(orientation));
    return t * r;
}

glm::dvec3 CameraPose::forward() const noexcept {
    return glm::normalize(safe_normalize_quat(orientation) * glm::dvec3(0.0, 0.0, -1.0));
}

glm::dvec3 CameraPose::right() const noexcept {
    return glm::normalize(safe_normalize_quat(orientation) * glm::dvec3(1.0, 0.0, 0.0));
}

glm::dvec3 CameraPose::up() const noexcept {
    return glm::normalize(safe_normalize_quat(orientation) * glm::dvec3(0.0, 1.0, 0.0));
}

CameraPose CameraPose::transformed_by(const Transform3D& parent_transform) const noexcept {
    CameraPose out = *this;
    out.position = parent_transform.transform_point(position);
    out.orientation = safe_normalize_quat(safe_normalize_quat(parent_transform.rotation) * safe_normalize_quat(orientation));
    return out;
}

CameraPose CameraPose::look_at(const glm::dvec3& eye,
                               const glm::dvec3& target,
                               Provenance prov,
                               double conf) noexcept {
    CameraPose pose;
    pose.position = eye;
    pose.provenance = prov;
    pose.confidence = conf;

    glm::dvec3 dir = target - eye;
    if (glm::length(dir) < 1e-9) {
        pose.orientation = glm::dquat(1.0, 0.0, 0.0, 0.0);
        return pose;
    }

    const glm::dvec3 fwd = glm::normalize(dir);
    glm::dvec3 world_up(0.0, 1.0, 0.0);
    if (std::abs(glm::dot(fwd, world_up)) > 0.999) {
        world_up = glm::dvec3(0.0, 0.0, 1.0);
    }

    const glm::dvec3 r = glm::normalize(glm::cross(fwd, world_up));
    const glm::dvec3 u = glm::normalize(glm::cross(r, fwd));

    // Camera-to-world rotation matrix: columns are right (+X), up (+Y), back (+Z = -fwd)
    glm::dmat3 rot(1.0);
    rot[0] = r;
    rot[1] = u;
    rot[2] = -fwd;

    pose.orientation = glm::normalize(glm::quat_cast(rot));
    return pose;
}

} // namespace observe::core
