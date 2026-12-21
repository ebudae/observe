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

> **Nota sobre Dear ImGui**: El proyecto detecta automáticamente `imgui` si está instalado (`vcpkg install imgui[sdl2-binding,opengl3-binding,docking-experimental]`). Si no está instalado, compila igualmente usando el HUD integrado sobre OpenGL + `stb_easy_font`.

## Controles del visor inicial (`observe_app`)

- **Arrastrar izquierdo / derecho**: Orbitar cámara 3D
- **Arrastrar botón central (o `Shift` + arrastrar)**: Desplazar (pan)
- **Rueda del ratón**: Zoom
- **`1`, `2`, `3` / `Tab`**: Cambiar entre grupos (incluyendo el grupo fusionado no destructivo)
- **`[` / `]`**: Seleccionar foto / cámara dentro del grupo activo
- **`W/A/S/D/Q/E`**: Mover la pose previa (*Prior*) de la foto seleccionada en 3D
- **`J/L` y `I/K`**: Rotar orientación (*yaw / pitch*) de la pose previa
- **`P` / `C` / `V` / `F` / `G` / `M`**: Mostrar/ocultar priors, poses calculadas, nube de puntos del entorno, mallas preview, rejilla del suelo y filtro de clases excluidas del modelo
- **`Ctrl+S`**: Guardar proyecto actual en `observe_workspace.observe.json`
- **`R`**: Restablecer cámara del visor
