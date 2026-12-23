#pragma once

#include "observe/core/semantics.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace observe::core {

struct EnvironmentPoint {
    glm::dvec3 position{0.0, 0.0, 0.0};
    glm::vec3 color{0.8f, 0.8f, 0.8f};
    SemanticClass semantic_class = SemanticClass::Static;
    std::string instance_id;
    float confidence = 1.0f;
    std::string source_group_id; // Filled when composing merged groups
    std::string island_id;       // Optional SfM connected component ("island-1", "island-2", ...)
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    bool has_normal = false;
};

enum class ChunkState {
    Clean,
    DirtyGeometry,
    DirtyTexture,
    Locked
};

[[nodiscard]] std::string_view to_string(ChunkState s) noexcept;
[[nodiscard]] std::optional<ChunkState> chunk_state_from_string(std::string_view s) noexcept;

struct SpatialChunk {
    std::string id;
    glm::ivec3 grid_coord{0, 0, 0};
    glm::dvec3 bbox_min{0.0, 0.0, 0.0};
    glm::dvec3 bbox_max{2.0, 2.0, 2.0};
    double voxel_size_m = 0.02;
    ChunkState state = ChunkState::Clean;
    float coverage_confidence = 0.0f; // 0 = empty/gap, 1 = dense well-covered geometry
    std::vector<std::string> contributing_photo_ids;
};

struct MeshPreview {
    std::vector<glm::vec3> vertices;
    std::vector<glm::vec3> normals;  // Optional per-vertex normals
    std::vector<glm::vec3> colors;   // Optional per-vertex RGB colors [0..1]
    std::vector<glm::vec2> uvs;      // Optional per-vertex UV coords [0..1] (top-left origin for PNG atlas)
    std::vector<std::uint32_t> indices; // Triangle indices
    std::string texture_path;        // Optional baked photographic texture atlas (.png) path
    std::string normal_texture_path; // Optional baked tangent-space detail normal map (.png) path (Observe 1.1)
};

// Non-destructive 3D semantic guide primitive (Blockout / Proxy) linked to an InstanceId.
// Used as a soft spatial/scale prior before SfM; never exported as part of the reconstructed mesh.
enum class ProxyGuideShape {
    Box,
    Plane,
    Cylinder
};

[[nodiscard]] std::string_view to_string(ProxyGuideShape s) noexcept;
[[nodiscard]] std::optional<ProxyGuideShape> proxy_guide_shape_from_string(std::string_view s) noexcept;
[[nodiscard]] MeshPreview build_proxy_guide_mesh(ProxyGuideShape shape);

struct ProxyGuideObject {
    std::string id;
    std::string name;
    std::string instance_id; // Links this 3D guide to Project::instances and 2D masks
    ProxyGuideShape shape = ProxyGuideShape::Box;
    Transform3D transform;   // position (m), rotation, scale = dimensions X/Y/Z (m)
    glm::vec3 color{0.98f, 0.80f, 0.24f};
    bool exact_metric_scale = false; // If true, dimensions act as metric scale anchor
    double tolerance_m = 0.15;       // Soft prior tolerance in meters
    Provenance provenance = Provenance::Manual;
    bool visible = true;
};

struct SfmIsland {
    std::string id;
    std::string name;
    glm::vec3 accent_color{0.24f, 0.82f, 0.45f};
    std::vector<std::string> photo_ids;
    glm::dvec3 bbox_min{0.0, 0.0, 0.0};
    glm::dvec3 bbox_max{0.0, 0.0, 0.0};
    std::size_t point_count = 0;
    double mean_reprojection_error_px = 0.0;
    bool visible = true;
};

struct Environment {
    ScalePreset scale_preset = ScalePreset::RoomOrBuilding;
    double chunk_size_m = 2.0;
    std::vector<SpatialChunk> chunks;
    std::vector<EnvironmentPoint> points;
    std::vector<SfmIsland> islands;               // Reconstructed SfM connected components (can be stitched by #InstanceId)
    std::vector<ProxyGuideObject> guide_objects;  // Non-destructive 3D semantic proxy guides
    bool has_ground_plane = true;
    glm::dvec3 ground_plane_normal{0.0, 1.0, 0.0};
    double ground_plane_height = 0.0;
    glm::vec3 sky_zenith_color{0.10f, 0.18f, 0.34f};
    glm::vec3 sky_horizon_color{0.25f, 0.36f, 0.50f};
    std::string sky_env_map_path;
};

enum class ModelLayer {
    StaticMain,
    Foliage,
    InstanceSubmesh
};

[[nodiscard]] std::string_view to_string(ModelLayer layer) noexcept;
[[nodiscard]] std::optional<ModelLayer> model_layer_from_string(std::string_view s) noexcept;

struct ModelAsset {
    std::string id;
    std::string name;
    ModelLayer layer = ModelLayer::StaticMain;
    std::string instance_id;    // Populated when layer == InstanceSubmesh
    std::string mesh_file_path; // Relative path (OBJ/PLY/glTF)
    MeshPreview preview;
};

struct TextureSet {
    std::string id;
    std::string name;
    std::string albedo_path;
    std::string normal_path;
    std::string roughness_path;
};

} // namespace observe::core
