# Observe

**Observe** es una aplicación desktop nativa en **C++20** para **fotogrametría guiada por semántica y priors espaciales**, diseñada con un flujo *manual-primero* y contratos preparados para asistencia por IA y motores de reconstrucción modulares.

## Visión general

Cada proyecto en **Observe** organiza sus fotografías en **carpetas o grupos**, donde cada grupo dispone de:
- Su **entorno** (nube de puntos de geometría y resultado visible 3D),
- Su **modelo 3D** (malla estática, capa separada de vegetación/árboles y sub-mallas opcionales por objeto con ID),
- Sus **texturas** y metadatos espaciales,
- Las **poses aproximadas (priors)** colocadas por el usuario o sugeridas por IA antes del cálculo, junto con las **poses calculadas**,
- La **segmentación semántica por foto**, gobernada por una matriz configurable de políticas (*cielo*, *estáticos*, *intermitentes*, *dinámicos*, *personas*, *árboles*, *suelo*, *objetos con ID* y *elementos repetitivos*).

Los grupos pueden **fusionarse de forma no destructiva** en grupos compuestos mediante alineación multimodal (colocación manual 3D, objetos compartidos con el mismo ID y solapamiento visual de fotos), manteniendo siempre intactos y editables los grupos originales.

## Documentación y preparación para PaTask

La documentación del repositorio está estructurada para conectarse directamente a **PaTask** (`patask.app`) y poblar su *Cerebro* (reglas fijas), *Grafo de Conocimiento* y árbol de tareas por versiones:

- [`docs/rules.md`](docs/rules.md) — **Reglas fijas ("Cerebro")**: invariantes arquitectónicos, licencias, semántica obligatoria y restricciones de diseño.
- [`docs/requirements.md`](docs/requirements.md) — **Especificación de Requisitos (PRD)**: requisitos funcionales, matriz semántica, fusión no destructiva y UX.
- [`docs/architecture.md`](docs/architecture.md) — **Arquitectura Técnica**: módulos C++20, pipeline fotogramétrico por etapas, interfaz de renderizado (OpenGL -> Vulkan) y capa extensible de IA.
- [`docs/data-model.md`](docs/data-model.md) — **Modelo de Datos**: entidades, convenciones de coordenadas, formato JSON `.observe.json` y DAG de fusión no destructiva.
- [`docs/roadmap.md`](docs/roadmap.md) — **Roadmap por versiones (`v0.1` -> `v1.0`)**: etapas, hitos y tareas atómicas.
- [`patask/backlog.json`](patask/backlog.json) — Exportación estructurada en JSON con reglas, versiones y tareas iniciales.

## Estructura del repositorio

```text
observe/
├── apps/observe/         # Aplicación desktop y visor 3D interactivo (SDL2 + OpenGL, listo para ImGui)
├── libs/core/            # Núcleo de dominio C++20 sin dependencias gráficas (proyecto, grupos, semántica, JSON, pipeline)
├── libs/render/          # Abstracción de renderizado (IRenderBackend + OpenGLRenderBackend, cámara orbital, geometría 3D)
├── tests/                # Suite de pruebas unitarias CTest (observe_tests)
├── docs/                 # Requisitos, reglas fijas, arquitectura, modelo de datos y roadmap
├── patask/               # Backlog estructurado para importación/sincronización con PaTask
├── CMakeLists.txt
├── CMakePresets.json
└── vcpkg.json
```

## Compilación rápida (Windows / Visual Studio 2022 + vcpkg)

### Opción 1: Reutilizando paquetes ya instalados en `vcpkg` local (sin descargas)

Desde Visual Studio / PowerShell:
```powershell
cmake --preset windows-msvc-local
cmake --build --preset windows-msvc-local
ctest --preset windows-msvc-local --output-on-failure
```

O con **Ninja** (desde *x64 Native Tools Command Prompt for VS 2022*):
```bat
cmake --preset windows-ninja-local
cmake --build --preset windows-ninja-local
ctest --preset windows-ninja-local --output-on-failure
```

### Opción 2: Con manifiesto `vcpkg.json` (instala dependencias incluyendo Dear ImGui)

```powershell
cmake --preset windows-msvc-manifest
cmake --build --preset windows-msvc-manifest
ctest --preset windows-msvc-manifest --output-on-failure
```

> **Tipografía e interfaz fija estilo DAW/Ableton**: `observe_app` utiliza **Dear ImGui** con la fuente **Segoe UI** de Windows (tildes y `ñ` nítidas) y un layout de **paneles fijos acoplados (*tiled panes*)** con divisores arrastrables:
> - **Menú superior**: `Archivo` (Nuevo proyecto, Abrir/Guardar `.observe.json`, Añadir fotos reales, Importar modelo 3D `.obj/.ply/.gltf/.glb/.fbx` vía Assimp, Cargar Demo), `Grupos` (Nuevo grupo, Fusión no destructiva), `Vista`, `Pipeline`.
> - **Panel izquierdo fijo**: Grupos (atómicos y fusionados) + lista de fotos del grupo activo.
> - **Panel central fijo con conmutador**: alterna al instante entre **Modelo 3D y Entorno** y **Capas de la Foto (2D)** (para ver la foto y dibujar/editar polígonos semánticos e IDs).
> - **Panel derecho fijo (Inspector)**: pestañas *Pose*, *Capas*, *Modelos* y *Políticas*.
> - **Panel inferior fijo**: *Tira de Fotos* con miniaturas + *Consola / Pipeline*.

## Controles del visor (`observe_app`)

- **Arrastrar izquierdo / derecho (en el visor 3D)**: Orbitar cámara 3D
- **Arrastrar botón central (o `Shift` + arrastrar)**: Desplazar (pan)
- **Rueda del ratón**: Zoom
- **Botones del panel central**: Cambiar entre **Modelo 3D y Entorno** y **Capas de la Foto (2D)**
- **`[` / `]`** (o clic en la lista/tira inferior): Seleccionar foto / cámara dentro del grupo activo (*doble clic* abre sus Capas 2D)
- **`W/A/S/D/Q/E` y `J/L/I/K`** (o controles del Inspector -> *Pose*): Mover y rotar la pose previa (*Prior*) de la foto seleccionada en 3D
- **`M`**: Alternar filtro *Solo Modelo Limpio* (oculta clases excluidas del modelo)
- **`Ctrl+N` / `Ctrl+O` / `Ctrl+S`**: Nuevo / Abrir / Guardar proyecto `.observe.json`
- **`R`**: Restablecer cámara del visor
