# Reglas Fijas del Proyecto ("Cerebro" para PaTask)

Este documento define las **invariantes no negociables** de **Observe**. Toda decisión de arquitectura, tarea de implementación o revisión automática/humana debe cumplir estas reglas sin excepciones.

---

## R-01 · Stack tecnológico y licencias permisivas

- **Lenguaje principal**: C++20 estándar (MSVC en Windows, manteniendo compatibilidad portable en el núcleo).
- **UI y visor desktop**: **SDL2 + Dear ImGui + OpenGL** (con backend de renderizado abstraído para incorporar **Vulkan** sin reescribir la lógica de aplicación ni del dominio).
- **Licencia obligatoria de dependencias del núcleo y la UI**: Licencias permisivas (MIT, BSD, Zlib, Apache 2.0). **Prohibido** introducir dependencias GPL/LGPL con acoplamiento estático o restricciones de redistribución comercial en `observe_core`, `observe_render` o `observe_app`.
- **Integración con herramientas externas**: Motores externos (ej. COLMAP, OpenMVS) o modelos IA (ej. SAM 2, MASt3R, VGGT) se integrarán mediante **adaptadores desacoplados** (plugins, bibliotecas opcionales o subprocesos IPC), nunca acoplando directamente el núcleo de dominio a una herramienta concreta.

## R-02 · Separación estricta entre dominio, render y UI

- `observe_core` **no puede depender** de SDL2, OpenGL, Vulkan, ImGui ni ningún sistema de ventanas.
- Toda operación de negocio (crear/editar grupos, mover priors, editar regiones semánticas, resolver fusiones no destructivas, guardar/cargar proyectos, filtrar correspondencias) debe residir en `observe_core` y ser verificable con pruebas unitarias headless (`observe_tests`).
- `observe_render` implementa una interfaz `IRenderBackend` desacoplada de la API gráfica concreta (OpenGL inicial, Vulkan futuro).

## R-03 · Manual primero, priors opcionales e IA preparada desde el día 1

- Todas las operaciones de posicionamiento previo (*priors*) y segmentación semántica deben ser **100% utilizables de forma manual** sin requerir ningún modelo de IA ni acceso a red.
- **Los *priors* de cámara son estrictamente opcionales**: al importar fotos nuevas nacen **sin pose previa** (`prior_pose = nullopt`) y nunca se les inventa una pose falsa automática; el usuario (o la IA) puede colocar solo fotos clave, trazar rutas aproximadas o dejar que SfM calcule todas las poses automáticamente.
- Todo dato que pueda ser producido por un humano o por IA (poses previas, regiones/máscaras, asignaciones de `InstanceId`, propuestas de alineación entre grupos) **debe almacenar explícitamente**:
  - `provenance`: `Manual | AiSuggested | AiVerified | Computed`
  - `confidence`: valor normalizado `[0.0, 1.0]`
- Un dato editado manualmente (`Manual`) o verificado (`AiVerified`) **nunca puede ser sobrescrito silenciosamente** por una inferencia automática de IA.

## R-04 · Pertenencia exclusiva de fotos y fusión no destructiva *(fase futura `v0.6`)*

- **Invariante de pertenencia exclusiva**: una misma foto **no puede pertenecer a varios grupos activos/visibles a la vez**.
- Cuando dos o más grupos se fusionan en un grupo compuesto (`GroupKind::Merged`), los grupos originales pasan automáticamente a estado **oculto/archivado** (`visible = false`), de forma que sus fotos solo existen activamente en el grupo fusionado.
- La fusión sigue siendo **no destructiva**: los grupos originales no se borran ni mutan, conservándose archivados para poder restaurarlos si se deshace la fusión.
- El núcleo **debe rechazar** cualquier fusión que introduzca un ciclo en el grafo de grupos.

## R-05 · Matriz de políticas semánticas y mapa de bits panóptico

Toda foto soporta segmentación mediante un **mapa de bits panóptico indexado por píxel** (`class_map: uint8_t` + `instance_map: uint16_t` opcional), con `0 = Sin asignar` y `1..10` para las 10 clases semánticas:
- **Escalado obligatorio `NEAREST`** (vecino más cercano): prohibido usar interpolación lineal sobre mapas de clases o instancias para no mezclar etiquetas.
- Todas las herramientas manuales (pincel, goma `= 0`, líneas, rectángulos, polígonos, relleno) y las futuras salidas de IA (SAM 2 / segmentación semántica) escriben sobre el mismo mapa de bits (persistido como PNG indexado de 8 bits / RLE).

Valores por defecto obligatorios de la matriz de políticas configurables:

| Valor | Clase | SfM intra-grupo | SfM entre grupos | En modelo 3D | En texturas | Reglas especiales |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `Unassigned` (Sin asignar) | Configurable (fallback Estático) | Configurable | Configurable | Configurable | Píxel aún no etiquetado; goma de borrar escribe `0` |
| `1` | `Sky` (Cielo) | No | No | No | No | Contribuye a fondo/entorno del cielo; excluido de geometría |
| `2` | `Static` (Estáticos) | Sí (peso alto) | Sí (peso alto) | Sí (malla principal) | Sí | Base principal del cálculo y reconstrucción |
| `3` | `Intermittent` (A veces sí / a veces no) | Sí (peso medio, misma sesión) | **No** | **No** | **No** | Puede ayudar a estimar poses dentro de una misma sesión, nunca contamina malla, texturas ni fusión entre sesiones |
| `4` | `Dynamic` (En movimiento) | **No** | **No** | **No** | **No** | Excluido completamente de cálculo y reconstrucción |
| `5` | `Person` (Personas) | **No** | **No** | **No** | **No** | Excluido completamente; clase diferenciada para detección IA y privacidad |
| `6` | `Tree` (Árboles) | Bajo / Opcional | Bajo / Opcional | Sí (**capa separada**) | Sí (capa separada) | No debe degradar poses rígidas; reconstruible en malla/capa independiente |
| `7` | `Ground` (Suelo) | Sí (peso alto) | Sí (peso alto) | Sí (malla principal) | Sí | Aporta restricción geométrica de plano base, eje vertical y escala |
| `8` | `Identified` (Con ID) | Sí (ancla fuerte) | Sí (**ancla fuerte por ID**) | Sí (malla principal o **sub-malla aislada por ID**) | Sí | Requiere `InstanceId` (`instance_map > 0`) para correspondencia inequívoca entre fotos y grupos |
| `9` | `Repetitive` (Repetitivos) | **Restringido por prior/vecinos** | **Restringido por prior/ID** | Sí | Sí | Prohibido emparejar libremente por apariencia; requiere coherencia con prior de cámara o `InstanceId` |
| `10` | `Reflective` (Reflejo) | **No** | **No** | Sí (interpolado/plano) | Sí (**compensado**) | Excluido de triangulación SfM para evitar geometría fantasma tras cristales/espejos; activa `compensate_reflections` (rechazo especular multi-vista y rugosidad PBR) |

## R-06 · Convenciones matemáticas y espaciales

- Sistema de coordenadas derecho (*right-handed*): **Y-up** (`+X` derecha, `+Y` arriba, `-Z` frente en espacio de cámara local).
- Unidades en **metros** (`double` para poses/transformaciones de precisión y coordenadas de proyecto; `float` permitido en buffers de render GPU).
- Orientación almacenada como **cuaternión unitario** (`w, x, y, z`) en persistencia y cálculo para evitar *gimbal lock*.

## R-07 · Persistencia legible, versionada y reproducible

- El archivo de proyecto `.observe.json` debe incluir `schema_version` semántico explícito.
- Las rutas de fotos y assets dentro de un proyecto deben resolverse de forma **relativa al directorio del proyecto** siempre que sea posible, garantizando portabilidad entre equipos.
- Toda modificación al formato de persistencia debe incluir prueba de ida y vuelta (*round-trip test*) en `observe_tests`.

## R-08 · Calidad y verificación continua

- Cada hito o tarea cerrada en el repositorio debe compilar sin errores en Windows MSVC (C++20) y pasar el 100% de la suite `ctest`.
- Ningún módulo del pipeline fotogramétrico puede bloquear el hilo principal de la UI: los cálculos pesados deben diseñarse para ejecución asíncrona con progreso y cancelación.

## R-09 · Reconstrucción aditiva por bloques espaciales (*chunks*)

- Añadir nuevas fotos a un grupo ya reconstruido **nunca debe obligar a reconstruir todo el proyecto desde cero**.
- El entorno/modelo de cada grupo se particiona internamente en **bloques espaciales (*chunks*)** con resolución adaptativa según la escala de la escena (*Objeto pequeño*, *Edificio/Interior*, *Exterior extenso*).
- Cada foto registra su modo aditivo (`FillAndRefine` por defecto o `FillGapsOnly`) y su estado de integración (`integrated_in_model`).
- Al ejecutar una actualización aditiva:
  1. Solo se extraen *features* de las fotos nuevas, emparejando contra cámaras vecinas guiadas por *priors* e `InstanceId`.
  2. Se calculan poses nuevas por registro incremental (*PnP*) + *Bundle Adjustment* local.
  3. Solo se marcan *dirty* y se actualizan (geometría/textura) los *chunks* intersectados por las fotos nuevas (respetando *chunks* bloqueados y el modo `FillGapsOnly`).
- El **Refinamiento Global** (BA completo / cierre de bucles / consolidación de costuras) existe siempre como acción separada bajo demanda.

## R-10 · Cámaras heterogéneas, auto-calibración EXIF y escala métrica

- Un mismo grupo debe poder mezclar fotografías de distintas cámaras, móviles, drones y longitudes focales mediante perfiles de cámara (`CameraProfile`) con calibración intrínseca independiente o compartida.
- Al importar fotografías (p. ej. de móvil sin conocer los intrínsecos manualmente), Observe extrae automáticamente fabricante, modelo y focal desde **EXIF** (o aplica auto-calibración compartida dentro del grupo cuando no cambia el zoom).
- Los flujos de exportación deben preservar las unidades métricas reales (calibrables por plano de suelo o cotas de distancia conocida) para compatibilidad con motores 3D, VFX y CAD/impresión 3D.

## R-11 · Restricciones geométricas del mundo real y caras sin rugosidad

- El usuario (y en el futuro la IA) puede anotar sobre las fotos **restricciones estructurales**:
  - **Líneas estrictamente verticales** (`VerticalLine` -> alineadas con `+Y` / gravedad) y **líneas estrictamente horizontales** (`HorizontalLine`), con longitud conocida opcional en metros (`known_length_m`) para fijar escala métrica.
  - **Planos y caras sin rugosidad** (`FlatHorizontalPlane` para suelos/mesas, `FlatVerticalPlane` para paredes/fachadas, `FlatArbitraryPlane` y `SmoothSurface`) que restringen el mallado y el post-procesado para eliminar bultos/ruido preservando aristas vivas.


