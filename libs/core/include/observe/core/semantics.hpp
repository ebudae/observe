#pragma once

#include "observe/core/types.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace observe::core {

enum class SemanticClass : std::size_t {
    Sky = 0,
    Static = 1,
    Intermittent = 2,
    Dynamic = 3,
    Person = 4,
    Tree = 5,
    Ground = 6,
    Identified = 7,
    Repetitive = 8,
    Reflective = 9,
    Count = 10
};

constexpr std::size_t kSemanticClassCount = static_cast<std::size_t>(SemanticClass::Count);

enum class SfmUsage {
    Exclude,
    IdOnly,
    PriorGated,
    LowWeight,
    Full
};

enum class EnvironmentRole {
    None,
    SkyBackdrop,
    GroundPlane
};

struct SemanticClassPolicy {
    SfmUsage sfm_intra_group = SfmUsage::Full;
    SfmUsage sfm_inter_group = SfmUsage::Full;
    double sfm_weight = 1.0;
    bool include_in_mesh = true;
    bool separate_mesh_layer = false;
    bool include_in_texture = true;
    EnvironmentRole environment_role = EnvironmentRole::None;
    bool requires_prior_gating = false;
    bool supports_instance_id = false;
    bool isolate_submesh_by_id = false;
    bool compensate_reflections = false;
};

class SemanticPolicyMatrix {
public:
    SemanticPolicyMatrix();

    [[nodiscard]] static SemanticPolicyMatrix make_default();

    [[nodiscard]] const SemanticClassPolicy& policy_for(SemanticClass cls) const noexcept;
    [[nodiscard]] SemanticClassPolicy& policy_for(SemanticClass cls) noexcept;
    void set_policy(SemanticClass cls, const SemanticClassPolicy& policy) noexcept;

private:
    std::array<SemanticClassPolicy, kSemanticClassCount> policies_{};
};

struct SemanticRegion {
    std::string id;
    SemanticClass semantic_class = SemanticClass::Static;
    std::string instance_id;                 // Required for Identified, optional to disambiguate Repetitive
    std::vector<glm::vec2> polygon_uv;       // Normalized [0..1] x [0..1] polygon vertices
    std::string mask_file_path;              // Optional relative path to raster mask (PNG/RLE)
    Provenance provenance = Provenance::Manual;
    double confidence = 1.0;
};

struct InstanceDefinition {
    std::string id;
    std::string label;
    SemanticClass semantic_class = SemanticClass::Identified;
    glm::vec3 color{0.95f, 0.75f, 0.15f};
    std::string notes;
};

[[nodiscard]] std::string_view to_string(SemanticClass cls) noexcept;
[[nodiscard]] std::string_view display_name_es(SemanticClass cls) noexcept;
[[nodiscard]] std::optional<SemanticClass> semantic_class_from_string(std::string_view s) noexcept;
[[nodiscard]] glm::vec3 default_color_for(SemanticClass cls) noexcept;

[[nodiscard]] std::string_view to_string(SfmUsage u) noexcept;
[[nodiscard]] std::optional<SfmUsage> sfm_usage_from_string(std::string_view s) noexcept;

[[nodiscard]] std::string_view to_string(EnvironmentRole r) noexcept;
[[nodiscard]] std::optional<EnvironmentRole> environment_role_from_string(std::string_view s) noexcept;

} // namespace observe::core
