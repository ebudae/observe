# Modelo de Datos — Observe

Este documento define las entidades persistidas en `.observe.json` (`schema_version = "1.0.0"`) y su representación en `observe_core`.

---

## 1. Diagrama de entidades

```mermaid
erDiagram
    PROJECT ||--o{ PHOTO : contains
    PROJECT ||--o{ GROUP : organizes
    PROJECT ||--o{ INSTANCE_DEF : catalogs
    PROJECT ||--|| POLICY_MATRIX : defines

    GROUP ||--o{ GROUP_PHOTO_REF : references
    GROUP ||--o{ MERGE_CHILD : composes
    GROUP ||--o{ ALIGNMENT_CONSTRAINT : constrains
    GROUP ||--|| ENVIRONMENT : has
    GROUP ||--o{ MODEL_ASSET : produces
    GROUP ||--o{ TEXTURE_SET : uses

    PHOTO ||--o{ SEMANTIC_REGION : segmented_into
    SEMANTIC_REGION }o--o| INSTANCE_DEF : tagged_with
```

---

## 2. Entidades principales

### 2.1 `Project`
- `schema_version`: string (`"1.0.0"`)
- `id`: UUID / identificador estable
- `name`: nombre del proyecto
- `root_directory`: ruta base opcional para resolver rutas relativas
- `policy_matrix`: `SemanticPolicyMatrix` (políticas por defecto para las 9 clases)
- `camera_profiles`: catálogo de perfiles de cámara/lente (`CameraProfile`: `id`, `make_model`, `focal_mm`, `sensor_width_mm`, `intrinsics`, `shared_calibration`) para soportar mezcla de cámaras y zooms
- `instances`: lista de `InstanceDefinition` (catálogo de IDs del proyecto: `id`, `label`, `semantic_class`, `color_rgb`, `notes`)
- `photos`: colección de `Photo`
- `groups`: colección de `Group` (tanto `Atomic` como `Merged`)

### 2.2 `Photo`
- `id`: identificador único
- `name`: nombre visible
- `file_path`: ruta relativa al proyecto (o absoluta si es externa)
- `width`, `height`: dimensiones en píxeles
- `intrinsics`: modelo de cámara (`focal_length_px`, `cx`, `cy`, `fov_y_deg`, distorsión radial/tangencial)
- `camera_profile_id`: referencia opcional a un `CameraProfile` compartido del proyecto
- `capture_session_id`: identificador de sesión temporal (clave para decidir si los objetos `Intermittent` pertenecen a la misma toma)
- `additive_mode`: `FillAndRefine | FillGapsOnly` (comportamiento al integrarse sobre geometría ya construida)
- `integrated_in_model`: `bool` (indica si esta foto ya fue integrada en el entorno/chunks del grupo o está pendiente de actualización aditiva)
- `sharpness_score`: `double` (puntuación de nitidez por varianza del Laplaciano; `< 0` si aún no se ha evaluado)
- `excluded_blurry`: `bool` (permite excluir fotos borrosas/movidas del cálculo y texturas sin borrarlas del proyecto)
- `prior_pose`: `std::optional<CameraPose>` (estimación opcional manual o IA previa al cálculo; `nullopt` al importar)
- `computed_pose`: `std::optional<CameraPose>` (pose calculada por SfM)
- `regions`: vector de `SemanticRegion`
- `structural_constraints`: vector de `StructuralConstraint` (guías geométricas del mundo real en coordenadas normalizadas `points_uv`: `VerticalLine`, `HorizontalLine`, `FlatHorizontalPlane`, `FlatVerticalPlane`, `FlatArbitraryPlane`, `SmoothSurface`, con `known_length_m` opcional y `enforce_zero_roughness`)

### 2.3 `CameraPose`
- `position`: `glm::dvec3` (metros, Y-up)
- `orientation`: `glm::dquat` (cuaternión unitario `w, x, y, z`)
- `provenance`: `Manual | AiSuggested | AiVerified | Computed`
- `confidence`: `double` `[0.0, 1.0]`
- `position_sigma_m`: incertidumbre posicional en metros (para ponderar el prior en Bundle Adjustment)
- `rotation_sigma_deg`: incertidumbre angular en grados
- `reprojection_error_px`: error medio de reproyección (solo cuando `provenance == Computed`)

### 2.4 `SemanticBitmapMask` (Mapa de bits panóptico) y `SemanticRegion`
Cada foto dispone de un **mapa de bits semántico por píxel** (`SemanticBitmapMask`, almacenamiento principal para consulta `O(1)` en fotogrametría e IA) más regiones vectoriales opcionales (`SemanticRegion` que se rasterizan sobre el mapa):
- `width`, `height`: resolución del mapa de bits (1:1 o proxy escalado siempre con `NEAREST`)
- `class_map`: `std::vector<uint8_t>` (`width * height`) — `0 = Unassigned`, `1 = Sky`, `2 = Static`, `3 = Intermittent`, `4 = Dynamic`, `5 = Person`, `6 = Tree`, `7 = Ground`, `8 = Identified`, `9 = Repetitive`, `10 = Reflective`
- `instance_map`: `std::vector<uint16_t>` (`width * height`) — `0 = sin ID`, `1..65535 = índice en instance_palette`
- `instance_palette`: tabla `index -> InstanceId` del catálogo del proyecto
- `class_mask_file_path`: ruta relativa a PNG indexado de 8 bits en la carpeta de máscaras del proyecto

Regiones vectoriales auxiliares (`SemanticRegion`):
- `id`: identificador único de la región
- `semantic_class`: `Sky | Static | Intermittent | Dynamic | Person | Tree | Ground | Identified | Repetitive`
- `instance_id`: `std::string` opcional (p. ej. `"statue-01"`, `"arch-north-02"`)
- `polygon_uv`: polígono cerrado en coordenadas normalizadas `[0..1] x [0..1]`
- `mask_file_path`: ruta opcional a máscara raster PNG/RLE
- `provenance`: `Manual | AiSuggested | AiVerified | Computed`
- `confidence`: `double` `[0.0, 1.0]`

### 2.5 `SemanticClassPolicy`
Cada clase de `SemanticPolicyMatrix` declara:
- `sfm_intra_group`: `Exclude | PriorGated | LowWeight | Full`
- `sfm_inter_group`: `Exclude | IdOnly | PriorGated | LowWeight | Full`
- `sfm_weight`: `double` `[0.0, 2.0]`
- `include_in_mesh`: `bool`
- `separate_mesh_layer`: `bool` (true por defecto para `Tree`; opcional para `Identified`)
- `include_in_texture`: `bool`
- `environment_role`: `None | SkyBackdrop | GroundPlane`
- `requires_prior_gating`: `bool` (true por defecto para `Repetitive`)
- `supports_instance_id`: `bool`
- `isolate_submesh_by_id`: `bool` (true por defecto para `Identified`)
- `compensate_reflections`: `bool` (true por defecto para `Reflective`)

### 2.6 `Group`
- `id`, `name`, `folder_path`
- `kind`: `Atomic | Merged`
- `visible`: `bool`
- `accent_color`: `glm::vec3` (para distinguir visualmente cada grupo en el visor y en fusiones)
- `photo_ids`: lista de IDs de fotos (usado en grupos `Atomic`)
- `policy_overrides`: mapa opcional `SemanticClass -> SemanticClassPolicy` a nivel de grupo
- `environment`: `Environment`
  - `scale_preset`: `SmallObject | RoomOrBuilding | LargeOutdoor` (determina tamaño base de *chunk* / *voxel*)
  - `chunk_size_m`: tamaño espacial de bloque en metros
  - `chunks`: vector de `SpatialChunk` (`id`, `grid_coord`, `bbox_min`, `bbox_max`, `voxel_size_m`, `state`: `Clean | DirtyGeometry | DirtyTexture | Locked`, `coverage_confidence`, `contributing_photo_ids`)
  - `points`: nube de puntos de geometría (`position`, `color`, `semantic_class`, `instance_id`, `confidence`)
  - `guide_objects`: vector de `ProxyGuideObject` (primitivas guía 3D no destructivas vinculadas a `InstanceId` que **no** entran en la malla final):
    - `id`, `name`, `instance_id`
    - `shape`: `Box | Plane | Cylinder`
    - `transform`: `Transform3D` (`position`, `rotation`, `scale` = dimensiones reales en metros)
    - `exact_metric_scale`: `bool` (si es `true`, fija ancla de escala métrica; si es `false`, guía blanda)
    - `tolerance_m`: `double` (tolerancia blanda en metros, p. ej. `0.15`)
    - `color`, `provenance`, `visible`
  - `has_ground_plane`, `ground_plane_normal`, `ground_plane_height`
  - `sky_zenith_color`, `sky_horizon_color`, `sky_env_map_path`
- `models`: vector de `ModelAsset` (`id`, `name`, `layer`: `StaticMain | Foliage | InstanceSubmesh`, `instance_id`, `mesh_file_path`, vértices/índices opcionales de vista previa)
- `textures`: vector de `TextureSet` (`id`, `name`, `albedo_path`, `normal_path`, `roughness_path`)
- **Campos de fusión no destructiva (cuando `kind == Merged`)**:
  - `merged_children`: vector de `MergedGroupChild`:
    - `child_group_id`: referencia al grupo origen (intacto y editable)
    - `transform`: `Transform3D` (`position`, `rotation`, `scale`)
    - `locked`: `bool`
    - `provenance`: `Manual | AiSuggested | AiVerified | Computed`
  - `alignment_constraints`: vector de `AlignmentConstraint`:
    - `type`: `ManualTransform | SharedInstanceId | VisualBridgePhotos`
    - `group_a_id`, `group_b_id`
    - `shared_instance_id` (si aplica)
    - `photo_a_id`, `photo_b_id` (si aplica)
    - `weight`: `double`
  - `dirty`: `bool` (se marca si cambia algún grupo hijo)

---

## 3. Regla de exclusividad y resolución de grupos fusionados *(fase `v0.6`)*

- **Una foto solo puede pertenecer a un único grupo activo/visible a la vez.**
- Al crear un grupo `Merged`, sus grupos hijos pasan automáticamente a estado oculto/archivado (`visible = false`), desapareciendo del listado activo para evitar duplicar fotos en múltiples grupos simultáneos, pero permaneciendo intactos para poder revertir la fusión.
- Al evaluar un grupo `Merged`, `observe_core` recorre recursivamente el DAG de `merged_children` (garantizando ausencia de ciclos) y compone las transformaciones `T_world = T_parent * T_child` sobre las poses, puntos de entorno y modelos de los hijos archivados sin mutarlos.

---

## 4. Ejemplo mínimo de `.observe.json`

```json
{
  "schema_version": "1.0.0",
  "id": "proj-plaza-demo",
  "name": "Plaza Demo",
  "policy_matrix": { "...": "9 clases semánticas" },
  "instances": [
    {
      "id": "statue-01",
      "label": "Estatua Central",
      "semantic_class": "Identified",
      "color": [0.95, 0.72, 0.15]
    }
  ],
  "photos": [
    {
      "id": "photo-n01",
      "name": "IMG_0001.jpg",
      "file_path": "photos/norte/IMG_0001.jpg",
      "capture_session_id": "session-morning",
      "prior_pose": {
        "position": [-4.0, 1.7, 5.5],
        "orientation": [0.96, 0.0, -0.28, 0.0],
        "provenance": "Manual",
        "confidence": 0.75
      },
      "regions": [
        {
          "id": "reg-01",
          "semantic_class": "Identified",
          "instance_id": "statue-01",
          "polygon_uv": [[0.42, 0.30], [0.58, 0.30], [0.58, 0.72], [0.42, 0.72]],
          "provenance": "Manual",
          "confidence": 1.0
        }
      ]
    }
  ],
  "groups": [
    { "id": "grp-north", "name": "Plaza Norte", "kind": "Atomic", "photo_ids": ["photo-n01"] },
    {
      "id": "grp-merged",
      "name": "Plaza Completa (Fusión)",
      "kind": "Merged",
      "merged_children": [
        { "child_group_id": "grp-north", "transform": { "position": [0, 0, 0], "rotation": [1, 0, 0, 0], "scale": [1, 1, 1] } }
      ]
    }
  ]
}
```
