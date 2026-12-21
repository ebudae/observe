# Roadmap por Versiones — Observe (Estructura para PaTask)

Este roadmap organiza el desarrollo en versiones incrementales y tareas concretas para gestionarlas desde **PaTask**.

---

## `v0.1` · Fundaciones, Dominio y Visor 3D Base *(Entregable inicial)*

- [x] **T-0101** Inicializar repositorio C++20 con CMake, presets vcpkg y estructura modular (`core`, `render`, `app`, `tests`).
- [x] **T-0102** Definir documentación base y reglas fijas para PaTask (`rules.md`, `requirements.md`, `architecture.md`, `data-model.md`, `roadmap.md`).
- [x] **T-0103** Implementar modelo de dominio en `observe_core`: `Project`, `Photo`, `Group`, `Environment`, `ModelAsset`, `TextureSet`, `CameraPose` (prior vs. computed) y `SemanticRegion`.
- [x] **T-0104** Implementar matriz de políticas semánticas configurables (9 clases) y validaciones de fusión no destructiva (DAG sin ciclos y resolución de transformaciones).
- [x] **T-0105** Implementar serialización/deserialización `.observe.json` con RapidJSON y pruebas de *round-trip*.
- [x] **T-0106** Implementar interfaz desktop de paneles fijos estilo Ableton (`SDL2 + Dear ImGui + Segoe UI + OpenGL`) con menú completo, diálogos nativos Windows, importador de fotos (`stb_image`) y modelos 3D (`Assimp`), visor 3D scissored y conmutador central a **Capas de la Foto (2D)** con dibujo de polígonos semánticos e IDs.

---

## `v0.2` · UI Desktop Completa (Dear ImGui), Importación de Fotos y Gizmos 3D

- [x] **T-0201** Integrar paneles acoplables fijos estilo Ableton con **Dear ImGui + Segoe UI**: explorador de proyecto/grupos, inspector de pose/capas/modelos/políticas y tira inferior/consola.
- [x] **T-0202** Añadir importación de carpetas + lector EXIF/focal/orientación (`CameraProfile`) + **detección automática de fotos borrosas** (varianza del Laplaciano).
- [ ] **T-0203** Completar las herramientas de pre-posicionamiento manual: **gizmo 3D de traslación/selección en viewport (hecho)** + aros de rotación 3D + **trazado de ruta/curva** para lotes + **vista en planta 2D**.
- [ ] **T-0204** Añadir selección por raycasting 3D de cámaras, grupos y puntos de geometría en el viewport.
- [ ] **T-0205** Incorporar diálogos nativos de archivo (abrir/guardar proyecto, importar carpetas de fotos) y soporte *Undo/Redo* (Command Pattern).

---

## `v0.3` · Editor 2D de Segmentación Semántica e Instancias con ID

- [x] **T-0301** Construir viewport 2D de fotografía con superposición de mapa de bits panóptico (`0 = Sin asignar`, `1..9 = Clases`, escalado `NEAREST`) y opacidad/visibilidad por capa.
- [x] **T-0302** Implementar herramientas manuales de pintura bitmap: pincel continuo, goma (`0`), líneas, rectángulo, polígono relleno (scanline cóncavo/convexo), cubo de relleno, modo proteger pintado y Undo/Redo.
- [ ] **T-0303** Implementar catálogo y gestor de `InstanceId` (crear, renombrar, filtrar, resaltar todas las fotos donde aparece un ID y vincular instancias entre grupos).
- [ ] **T-0304** Añadir editor visual de la matriz de políticas semánticas a nivel de proyecto y sobrescritura por grupo.
- [ ] **T-0305** Persistir máscaras raster eficientes (PNG indexado / RLE) junto a los polígonos vectoriales en la carpeta del proyecto.

---

## `v0.4` · Motor de Fotogrametría Modular (Fase SfM con Priors y Semántica)

- [ ] **T-0401** Implementar gestor asíncrono de trabajos (*Job Runner*) con progreso, cancelación y logs sin bloquear la UI.
- [ ] **T-0402** Implementar etapa de extracción de características filtrada por máscaras semánticas (excluyendo `Sky`, `Dynamic`, `Person` y etiquetando cada keypoint con su clase e `InstanceId`).
- [ ] **T-0403** Implementar **Matcher Semántico propio**:
  - Emparejamiento normal para `Static` y `Ground`,
  - Permitir `Intermittent` únicamente dentro de la misma `capture_session_id` / grupo,
  - Priorizar anclas con el mismo `InstanceId`,
  - Restringir `Repetitive` usando los priors de cámara y verificación geométrica vecina.
- [ ] **T-0404** Integrar adaptador **COLMAP / Ceres** para SfM con múltiples perfiles de cámara (`CameraProfile`), términos de prior (`position_sigma_m`, `rotation_sigma_deg`) y restricción de plano de suelo (`Ground`).
- [ ] **T-0405** Implementar **registro incremental aditivo** (PnP + Bundle Adjustment local para fotos añadidas dinámicamente) y botón separado de **Refinamiento Global** bajo demanda.

---

## `v0.5` · Reconstrucción Densa, Mallado por Capas y Texturizado

- [ ] **T-0501** Implementar reconstrucción densa y mallado **aditivo por bloques espaciales (*chunks* / TSDF adaptativo)** soportando `FillAndRefine` y `FillGapsOnly`, excluyendo clases no-modelo (`Intermittent`, `Dynamic`, `Person`, `Sky`).
- [ ] **T-0502** Separar geometría reconstruida por capas: malla estática principal, capa de vegetación (`Tree`) y sub-mallas aisladas por `InstanceId`.
- [ ] **T-0503** Implementar texturizado localizado por *chunk* excluyendo píxeles prohibidos (`Intermittent`, `Dynamic`, `Person`, `Sky`) y compensando variaciones de exposición entre sesiones.
- [ ] **T-0504** Extraer entorno de cielo/iluminación básica desde regiones `Sky` para el visor del grupo.
- [ ] **T-0505** Exportación multi-destino: `glTF/GLB`, `FBX`, `OBJ` (PBR / Blender con sub-mallas por ID), `PLY` (nube de puntos) y `STL` cerrado (*watertight*) con calibración de escala métrica estricta.

---

## `v0.6` · Fusión Multimodal Avanzada de Grupos

- [ ] **T-0601** Implementar solver de alineación rígida/similitud (Umeyama/ICP/BA) a partir de transformaciones manuales iniciales + objetos compartidos con el mismo `InstanceId`.
- [ ] **T-0602** Implementar detección y verificación de fotos puente entre grupos (ignorando `Intermittent`, `Dynamic`, `Person`, `Sky`).
- [ ] **T-0603** Añadir vista comparativa de error de alineación y herramienta opcional de exportación/consolidación de la escena fusionada manteniendo la fuente no destructiva.

---

## `v0.8` · Capa de Asistencia por IA (Opcional y Desacoplada)

- [ ] **T-0801** Implementar puente IPC/worker local (Python/ONNX/libtorch) para proveedores de IA sin acoplar el núcleo C++.
- [ ] **T-0802** Conectar proveedor de segmentación semántica e instancias (ej. SAM 2 + detector semántico) generando regiones `AiSuggested`.
- [ ] **T-0803** Conectar estimador inicial de poses por IA (ej. VGGT / MASt3R) generando priors `AiSuggested` con confianza.
- [ ] **T-0804** Flujo de revisión rápida en UI: aprobar (`AiVerified`), corregir (`Manual`) o rechazar sugerencias respetando siempre `R-03`.

---

## `v1.0` · Backend Vulkan, Rendimiento a Gran Escala y Estabilización

- [ ] **T-1001** Implementar `VulkanRenderBackend` sobre `IRenderBackend` para nubes de puntos masivas (LOD / octree) y mallas pesadas.
- [ ] **T-1002** Optimización de memoria, caché de miniaturas y streaming de proyectos con miles de fotos.
- [ ] **T-1003** Empaquetado de release Windows, benchmarks reproducibles y documentación de usuario final.
