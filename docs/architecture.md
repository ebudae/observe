# Arquitectura Técnica — Observe

## 1. Visión general de módulos

Observe se estructura como un monorepo C++20 modular dividido en tres capas desacopladas más pruebas:

```mermaid
flowchart TD
    APP["apps/observe (observe_app)\nSDL2 + UI/HUD + Dear ImGui (opcional)"]
    RENDER["libs/render (observe_render)\nIRenderBackend, OpenGLRenderBackend, Cámara 3D, Gizmos"]
    CORE["libs/core (observe_core)\nDominio, Políticas Semánticas, Merge DAG, JSON, Contratos Pipeline/IA"]
    EXT["Adaptadores Futuros (plugins / workers)\nCOLMAP · OpenMVS · OpenCV/Ceres · IA (SAM2/MASt3R/VGGT)"]
    TESTS["tests (observe_tests)\nPruebas unitarias CTest"]

    APP --> RENDER
    APP --> CORE
    RENDER --> CORE
    EXT --> CORE
    TESTS --> CORE
```

### Responsabilidad por módulo

| Módulo | Tipo | Dependencias | Responsabilidad |
| :--- | :--- | :--- | :--- |
| `libs/core` (`observe_core`) | Librería estática | `glm`, `RapidJSON`, STL C++20 | Modelo de datos del proyecto, fotos, grupos, fusión no destructiva (DAG), matriz de políticas semánticas, regiones/IDs, entorno de puntos, contratos de pipeline e IA, serialización JSON |
| `libs/render` (`observe_render`) | Librería estática | `observe_core`, `glm`, `OpenGL` (`Vulkan` futuro) | Interfaz `IRenderBackend`, backend OpenGL 3D, cámara orbital, generación de frustums de cámaras, nube de puntos semántica, malla wireframe y rejilla de suelo |
| `apps/observe` (`observe_app`) | Ejecutable desktop | `observe_core`, `observe_render`, `SDL2`, `stb`, `imgui` (opcional) | Ventana principal, loop de eventos, edición interactiva de priors de cámara, navegación entre grupos y fusión, HUD / paneles Dear ImGui |
| `tests` (`observe_tests`) | Ejecutable CTest | `observe_core` | Verificación determinista de reglas semánticas, fusiones, persistencia JSON y contratos del pipeline |

---

## 2. Pipeline modular de fotogrametría

El motor de cálculo se modela como una secuencia configurable de **etapas (`IPipelineStage`)** que operan sobre un `PipelineContext` compartido y respetan en todo momento la matriz de políticas semánticas y los priors de cámara:

```mermaid
flowchart LR
    S1["1. Ingesta y EXIF\nIntrínsecos + Priors"] --> S2["2. Extracción Features\nMáscaras excluyentes"]
    S2 --> S3["3. Matching Semántico\nPriors + IDs + Repetitivos + Intra/Inter grupo"]
    S3 --> S4["4. SfM / Bundle Adjustment\nPriors ponderados + Plano suelo"]
    S4 --> S5["5. Reconstrucción Densa\nEntorno de puntos por capa"]
    S5 --> S6["6. Mallado y Texturas\nEstáticos / Árboles / Sub-mallas ID"]
    S6 --> S7["7. Composición / Fusión\nAlineación multimodal no destructiva"]
```

### Contratos clave del pipeline

- **`IPipelineStage`**: interfaz base (`id()`, `display_name()`, `execute(PipelineContext&, ProgressCallback)`).
- **`SemanticFilterStage`** (incluido en `observe_core`): demuestra desde el scaffolding el filtrado de regiones y pares de correspondencia según la matriz de políticas (distinguiendo matching intra-grupo vs. inter-grupo, validez de `Intermittent`, anclas `Identified` y restricción por priors de `Repetitive`).
- **Estrategia híbrida de backends**:
  - Cada etapa admite múltiples implementaciones seleccionables por configuración:
    - *Adaptadores externos*: p. ej. `ColmapFeatureAdapter`, `ColmapSfmAdapter`, `OpenMvsDenseAdapter`.
    - *Módulos propios en C++ (OpenCV + Ceres)*: p. ej. `ObserveSemanticMatcher` (matching filtrado por máscaras/IDs/repeticiones) y `ObservePriorBundleAdjuster` (BA con términos de prior de cámara y plano de suelo).
    - *Adaptadores IA futuros*: p. ej. `VggtPosePriorProvider`, `Mast3rMatchProvider`.

---

## 2.1 Motor Aditivo / Incremental por Bloques Espaciales (*Chunks*)

Para soportar la adición dinámica de fotos sin reconstruir toda la escena (**R-09**) y escalar desde objetos de 30 fotos hasta exteriores de miles de fotos:

```mermaid
flowchart LR
    NEW["Fotos nuevas\n(FillAndRefine / FillGapsOnly)"] --> FEAT["Features solo\nde fotos nuevas"]
    FEAT --> NEIGH["Matching local\n(Priors + InstanceId)"]
    NEIGH --> PNP["PnP + BA Local\n(Resto anclado)"]
    PNP --> CHUNK["Detección de Chunks\nintersectados por frustum"]
    CHUNK --> UPDATE["Actualizar solo Chunks Dirty\n(TSDF/Malla + Textura local)"]
    UPDATE --> OPT["Refinamiento Global\n(Opcional bajo demanda)"]
```

- **Particionado espacial adaptativo**: cada `Group` declara un `ScalePreset` (`SmallObject`, `RoomOrBuilding`, `LargeOutdoor`) que define el tamaño de *chunk* y *voxel* base (p. ej. 0.25 m / 1 m / 4 m).
- **Marcado selectivo de *dirty***: cada foto nueva solo marca `DirtyGeometry` / `DirtyTexture` en los *chunks* que caen dentro de su volumen de visión, omitiendo *chunks* `Locked` o ya consolidados cuando la foto está en modo `FillGapsOnly`.
- **Perfiles heterogéneos (`CameraProfile`)**: el solver soporta múltiples modelos intrínsecos simultáneos (móvil, réflex, dron, zooms) dentro del mismo grupo.

---

## 3. Contratos preparados para la capa de IA (fase futura)

Para garantizar que la IA pueda enchufarse más adelante sin refactorizar el modelo de datos ni la UI, `observe_core` expone interfaces limpias en `include/observe/core/ai_interfaces.hpp`:

- **`IAiPosePriorProvider`**: recibe un grupo y sus fotos y devuelve propuestas `CameraPosePrior` con `Provenance::AiSuggested` y confianza `[0..1]`.
- **`IAiSegmentationProvider`**: recibe una foto y devuelve regiones `SemanticRegion` clasificadas (`Sky`, `Static`, `Intermittent`, `Dynamic`, `Person`, `Tree`, `Ground`, `Identified`, `Repetitive`) con confianza.
- **`IAiInstanceMatcher`**: analiza regiones a través de un grupo o varios grupos y propone asignaciones de `InstanceId` compartidos.

La política de fusión de propuestas garantiza **R-03**: las sugerencias de IA nunca sobrescriben regiones o poses con `Provenance::Manual` o `Provenance::AiVerified`.

---

## 4. Abstracción de renderizado (OpenGL hoy -> Vulkan mañana)

`libs/render` expone `IRenderBackend`:
- `begin_frame(width, height, clear_color)`
- `set_camera(view_matrix, proj_matrix)`
- `draw_grid(extent, step, color)`
- `draw_point_cloud(points, point_size)`
- `draw_line_segments(segments, line_width)`
- `draw_camera_frustum(world_transform, fov_y_deg, aspect, scale, color, dashed)`
- `draw_mesh_wireframe(vertices, indices, world_transform, color)`
- `end_frame()`

Actualmente se implementa `OpenGLRenderBackend` (inmediatamente ejecutable con `SDL2` y `OpenGL::GL` sin dependencias externas extra). En la fase de escalado gráfico, añadir `VulkanRenderBackend` únicamente requiere implementar `IRenderBackend` aprovechando los headers/loader de Vulkan ya presentes en `vcpkg`.

---

## 5. Estrategia de UI (SDL2 + Dear ImGui)

- El ejecutable `observe_app` utiliza **SDL2** para gestión de ventana, contexto gráfico y entrada de usuario.
- **Soporte automático de Dear ImGui**:
  - Si `imgui` está instalado en `vcpkg` (`imgui[sdl2-binding,opengl3-binding,docking-experimental]`), CMake define `OBSERVE_HAS_IMGUI=1` y activa la interfaz completa de paneles acoplables.
  - Si `imgui` todavía no está instalado, `observe_app` compila igualmente con el HUD interactivo integrado (`stb_easy_font` + overlays OpenGL), permitiendo probar el visor 3D, los grupos, la fusión no destructiva y el movimiento de priors de cámara desde el primer minuto.
