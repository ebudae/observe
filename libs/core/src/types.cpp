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

glm::dmat4 Transform3D::to_matrix() const noexcept {
    const glm::dmat4 t = glm::translate(glm::dmat4(1.0), position);
    const glm::dmat4 r = glm::toMat4(glm::normalize(rotation));
    const glm::dmat4 s = glm::scale(glm::dmat4(1.0), scale);
    return t * r * s;
}

glm::dvec3 Transform3D::transform_point(const glm::dvec3& pt) const noexcept {
    const glm::dquat q = glm::normalize(rotation);
    return position + (q * (scale * pt));
}

Transform3D Transform3D::compose(const Transform3D& parent, const Transform3D& child) noexcept {
    Transform3D out;
    out.scale = parent.scale * child.scale;
    out.rotation = glm::normalize(parent.rotation * child.rotation);
    out.position = parent.transform_point(child.position);
    return out;
}

glm::dmat4 CameraPose::to_world_matrix() const noexcept {
    const glm::dmat4 t = glm::translate(glm::dmat4(1.0), position);
    const glm::dmat4 r = glm::toMat4(glm::normalize(orientation));
    return t * r;
}

glm::dvec3 CameraPose::forward() const noexcept {
    return glm::normalize(glm::normalize(orientation) * glm::dvec3(0.0, 0.0, -1.0));
}

glm::dvec3 CameraPose::right() const noexcept {
    return glm::normalize(glm::normalize(orientation) * glm::dvec3(1.0, 0.0, 0.0));
}

glm::dvec3 CameraPose::up() const noexcept {
    return glm::normalize(glm::normalize(orientation) * glm::dvec3(0.0, 1.0, 0.0));
}

CameraPose CameraPose::transformed_by(const Transform3D& parent_transform) const noexcept {
    CameraPose out = *this;
    out.position = parent_transform.transform_point(position);
    out.orientation = glm::normalize(parent_transform.rotation * orientation);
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
