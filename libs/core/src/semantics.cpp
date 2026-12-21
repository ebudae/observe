#include "observe/core/semantics.hpp"
#include "observe/core/environment.hpp"

namespace observe::core {

SemanticPolicyMatrix::SemanticPolicyMatrix() {
    // 1. Sky: backdrop/environment only, never SfM or mesh
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Exclude;
        p.sfm_inter_group = SfmUsage::Exclude;
        p.sfm_weight = 0.0;
        p.include_in_mesh = false;
        p.separate_mesh_layer = false;
        p.include_in_texture = false;
        p.environment_role = EnvironmentRole::SkyBackdrop;
        p.requires_prior_gating = false;
        p.supports_instance_id = false;
        p.isolate_submesh_by_id = false;
        policies_[static_cast<std::size_t>(SemanticClass::Sky)] = p;
    }

    // 2. Static: primary rigid backbone for SfM, mesh, and textures
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Full;
        p.sfm_inter_group = SfmUsage::Full;
        p.sfm_weight = 1.0;
        p.include_in_mesh = true;
        p.separate_mesh_layer = false;
        p.include_in_texture = true;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = false;
        p.supports_instance_id = true;
        p.isolate_submesh_by_id = false;
        policies_[static_cast<std::size_t>(SemanticClass::Static)] = p;
    }

    // 3. Intermittent ("a veces si, a veces no"): useful within same session/group, excluded from model/textures/inter-group
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Full;
        p.sfm_inter_group = SfmUsage::Exclude;
        p.sfm_weight = 0.65;
        p.include_in_mesh = false;
        p.separate_mesh_layer = false;
        p.include_in_texture = false;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = false;
        p.supports_instance_id = false;
        p.isolate_submesh_by_id = false;
        policies_[static_cast<std::size_t>(SemanticClass::Intermittent)] = p;
    }

    // 4. Dynamic: moving objects excluded from everything
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Exclude;
        p.sfm_inter_group = SfmUsage::Exclude;
        p.sfm_weight = 0.0;
        p.include_in_mesh = false;
        p.separate_mesh_layer = false;
        p.include_in_texture = false;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = false;
        p.supports_instance_id = false;
        p.isolate_submesh_by_id = false;
        policies_[static_cast<std::size_t>(SemanticClass::Dynamic)] = p;
    }

    // 5. Person: excluded from everything, distinct class for AI/privacy
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Exclude;
        p.sfm_inter_group = SfmUsage::Exclude;
        p.sfm_weight = 0.0;
        p.include_in_mesh = false;
        p.separate_mesh_layer = false;
        p.include_in_texture = false;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = false;
        p.supports_instance_id = false;
        p.isolate_submesh_by_id = false;
        policies_[static_cast<std::size_t>(SemanticClass::Person)] = p;
    }

    // 6. Tree: low weight for pose estimation, separate foliage mesh layer
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::LowWeight;
        p.sfm_inter_group = SfmUsage::LowWeight;
        p.sfm_weight = 0.15;
        p.include_in_mesh = true;
        p.separate_mesh_layer = true;
        p.include_in_texture = true;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = false;
        p.supports_instance_id = true;
        p.isolate_submesh_by_id = false;
        policies_[static_cast<std::size_t>(SemanticClass::Tree)] = p;
    }

    // 7. Ground: full SfM + mesh + ground plane constraint
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Full;
        p.sfm_inter_group = SfmUsage::Full;
        p.sfm_weight = 1.0;
        p.include_in_mesh = true;
        p.separate_mesh_layer = false;
        p.include_in_texture = true;
        p.environment_role = EnvironmentRole::GroundPlane;
        p.requires_prior_gating = false;
        p.supports_instance_id = false;
        p.isolate_submesh_by_id = false;
        policies_[static_cast<std::size_t>(SemanticClass::Ground)] = p;
    }

    // 8. Identified (objects with ID): strong correspondence anchor across photos & groups + isolated submesh support
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Full;
        p.sfm_inter_group = SfmUsage::Full;
        p.sfm_weight = 1.5;
        p.include_in_mesh = true;
        p.separate_mesh_layer = false;
        p.include_in_texture = true;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = false;
        p.supports_instance_id = true;
        p.isolate_submesh_by_id = true;
        policies_[static_cast<std::size_t>(SemanticClass::Identified)] = p;
    }

    // 9. Repetitive: prior-gated matching to prevent false matches / scene collapse, optional ID disambiguation
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::PriorGated;
        p.sfm_inter_group = SfmUsage::PriorGated;
        p.sfm_weight = 0.4;
        p.include_in_mesh = true;
        p.separate_mesh_layer = false;
        p.include_in_texture = true;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = true;
        p.supports_instance_id = true;
        p.isolate_submesh_by_id = false;
        p.compensate_reflections = false;
        policies_[static_cast<std::size_t>(SemanticClass::Repetitive)] = p;
    }

    // 10. Reflective: excluded from raw SfM/triangulation to prevent phantom geometry behind mirrors/glass,
    // reconstructed via boundary/planar interpolation with multi-view specular/reflection compensation in textures.
    {
        SemanticClassPolicy p;
        p.sfm_intra_group = SfmUsage::Exclude;
        p.sfm_inter_group = SfmUsage::Exclude;
        p.sfm_weight = 0.0;
        p.include_in_mesh = true;
        p.separate_mesh_layer = false;
        p.include_in_texture = true;
        p.environment_role = EnvironmentRole::None;
        p.requires_prior_gating = false;
        p.supports_instance_id = true;
        p.isolate_submesh_by_id = false;
        p.compensate_reflections = true;
        policies_[static_cast<std::size_t>(SemanticClass::Reflective)] = p;
    }
}

SemanticPolicyMatrix SemanticPolicyMatrix::make_default() {
    return SemanticPolicyMatrix{};
}

const SemanticClassPolicy& SemanticPolicyMatrix::policy_for(SemanticClass cls) const noexcept {
    const auto idx = static_cast<std::size_t>(cls);
    return policies_[idx < kSemanticClassCount ? idx : static_cast<std::size_t>(SemanticClass::Static)];
}

SemanticClassPolicy& SemanticPolicyMatrix::policy_for(SemanticClass cls) noexcept {
    const auto idx = static_cast<std::size_t>(cls);
    return policies_[idx < kSemanticClassCount ? idx : static_cast<std::size_t>(SemanticClass::Static)];
}

void SemanticPolicyMatrix::set_policy(SemanticClass cls, const SemanticClassPolicy& policy) noexcept {
    const auto idx = static_cast<std::size_t>(cls);
    if (idx < kSemanticClassCount) {
        policies_[idx] = policy;
    }
}

std::string_view to_string(SemanticClass cls) noexcept {
    switch (cls) {
        case SemanticClass::Sky: return "Sky";
        case SemanticClass::Static: return "Static";
        case SemanticClass::Intermittent: return "Intermittent";
        case SemanticClass::Dynamic: return "Dynamic";
        case SemanticClass::Person: return "Person";
        case SemanticClass::Tree: return "Tree";
        case SemanticClass::Ground: return "Ground";
        case SemanticClass::Identified: return "Identified";
        case SemanticClass::Repetitive: return "Repetitive";
        case SemanticClass::Reflective: return "Reflective";
        case SemanticClass::Count: break;
    }
    return "Static";
}

std::string_view display_name_es(SemanticClass cls) noexcept {
    switch (cls) {
        case SemanticClass::Sky: return "Cielo";
        case SemanticClass::Static: return "Estatico";
        case SemanticClass::Intermittent: return "Intermitente";
        case SemanticClass::Dynamic: return "Dinamico";
        case SemanticClass::Person: return "Persona";
        case SemanticClass::Tree: return "Arbol";
        case SemanticClass::Ground: return "Suelo";
        case SemanticClass::Identified: return "Con ID";
        case SemanticClass::Repetitive: return "Repetitivo";
        case SemanticClass::Reflective: return "Reflejo";
        case SemanticClass::Count: break;
    }
    return "Estatico";
}

std::optional<SemanticClass> semantic_class_from_string(std::string_view s) noexcept {
    if (s == "Sky") return SemanticClass::Sky;
    if (s == "Static") return SemanticClass::Static;
    if (s == "Intermittent") return SemanticClass::Intermittent;
    if (s == "Dynamic") return SemanticClass::Dynamic;
    if (s == "Person") return SemanticClass::Person;
    if (s == "Tree") return SemanticClass::Tree;
    if (s == "Ground") return SemanticClass::Ground;
    if (s == "Identified") return SemanticClass::Identified;
    if (s == "Repetitive") return SemanticClass::Repetitive;
    if (s == "Reflective") return SemanticClass::Reflective;
    return std::nullopt;
}

glm::vec3 default_color_for(SemanticClass cls) noexcept {
    switch (cls) {
        case SemanticClass::Sky: return {0.35f, 0.68f, 0.98f};
        case SemanticClass::Static: return {0.78f, 0.80f, 0.84f};
        case SemanticClass::Intermittent: return {0.95f, 0.56f, 0.16f};
        case SemanticClass::Dynamic: return {0.92f, 0.22f, 0.25f};
        case SemanticClass::Person: return {0.94f, 0.30f, 0.68f};
        case SemanticClass::Tree: return {0.26f, 0.72f, 0.34f};
        case SemanticClass::Ground: return {0.52f, 0.46f, 0.38f};
        case SemanticClass::Identified: return {0.98f, 0.82f, 0.18f};
        case SemanticClass::Repetitive: return {0.62f, 0.45f, 0.94f};
        case SemanticClass::Reflective: return {0.20f, 0.92f, 0.92f};
        case SemanticClass::Count: break;
    }
    return {0.8f, 0.8f, 0.8f};
}

std::string_view to_string(SfmUsage u) noexcept {
    switch (u) {
        case SfmUsage::Exclude: return "Exclude";
        case SfmUsage::IdOnly: return "IdOnly";
        case SfmUsage::PriorGated: return "PriorGated";
        case SfmUsage::LowWeight: return "LowWeight";
        case SfmUsage::Full: return "Full";
    }
    return "Exclude";
}

std::optional<SfmUsage> sfm_usage_from_string(std::string_view s) noexcept {
    if (s == "Exclude") return SfmUsage::Exclude;
    if (s == "IdOnly") return SfmUsage::IdOnly;
    if (s == "PriorGated") return SfmUsage::PriorGated;
    if (s == "LowWeight") return SfmUsage::LowWeight;
    if (s == "Full") return SfmUsage::Full;
    return std::nullopt;
}

std::string_view to_string(EnvironmentRole r) noexcept {
    switch (r) {
        case EnvironmentRole::None: return "None";
        case EnvironmentRole::SkyBackdrop: return "SkyBackdrop";
        case EnvironmentRole::GroundPlane: return "GroundPlane";
    }
    return "None";
}

std::optional<EnvironmentRole> environment_role_from_string(std::string_view s) noexcept {
    if (s == "None") return EnvironmentRole::None;
    if (s == "SkyBackdrop") return EnvironmentRole::SkyBackdrop;
    if (s == "GroundPlane") return EnvironmentRole::GroundPlane;
    return std::nullopt;
}

std::string_view to_string(ModelLayer layer) noexcept {
    switch (layer) {
        case ModelLayer::StaticMain: return "StaticMain";
        case ModelLayer::Foliage: return "Foliage";
        case ModelLayer::InstanceSubmesh: return "InstanceSubmesh";
    }
    return "StaticMain";
}

std::optional<ModelLayer> model_layer_from_string(std::string_view s) noexcept {
    if (s == "StaticMain") return ModelLayer::StaticMain;
    if (s == "Foliage") return ModelLayer::Foliage;
    if (s == "InstanceSubmesh") return ModelLayer::InstanceSubmesh;
    return std::nullopt;
}

std::string_view to_string(ChunkState s) noexcept {
    switch (s) {
        case ChunkState::Clean: return "Clean";
        case ChunkState::DirtyGeometry: return "DirtyGeometry";
        case ChunkState::DirtyTexture: return "DirtyTexture";
        case ChunkState::Locked: return "Locked";
    }
    return "Clean";
}

std::optional<ChunkState> chunk_state_from_string(std::string_view s) noexcept {
    if (s == "Clean") return ChunkState::Clean;
    if (s == "DirtyGeometry") return ChunkState::DirtyGeometry;
    if (s == "DirtyTexture") return ChunkState::DirtyTexture;
    if (s == "Locked") return ChunkState::Locked;
    return std::nullopt;
}

} // namespace observe::core
