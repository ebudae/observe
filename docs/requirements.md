# Especificación de Requisitos de Producto (PRD) — Observe

- **Proyecto**: Observe
- **Versión del documento**: 1.0 (Inicial)
- **Plataforma objetivo**: Desktop nativo Windows (C++20, SDL2 + Dear ImGui + OpenGL, con backend preparado para Vulkan)
- **Flujo de trabajo**: Gestión y desarrollo iterativo con **PaTask**

---

## 1. Propósito y visión

**Observe** es una aplicación de fotogrametría pensada para resolver dos grandes limitaciones de las herramientas tradicionales:
1. **Falta de control previo antes del cálculo**: en escenas complejas, difíciles o con poca superposición, el usuario (y en el futuro la IA) necesita poder situar las fotos aproximadamente donde cree que están antes de lanzar el cálculo (*priors* de cámara).
2. **Contaminación y ambigüedad semántica**: objetos en movimiento, elementos que aparecen solo en algunas tomas, vegetación con viento, cielo y fachadas/objetos repetitivos arruinan el emparejamiento y ensucian el modelo 3D. Observe permite seccionar las fotos en clases semánticas precisas con reglas diferenciadas para el cálculo y para la reconstrucción.

---

## 2. Conceptos fundamentales del dominio

### 2.1 Proyecto (`Project`)
Contenedor raíz persistido en disco (`.observe.json` + carpeta de assets/caché). Contiene:
- Registro de **fotos** (ruta, dimensiones, metadatos EXIF/GPS/cámara, calibración intrínseca estimada o fija).
- Árbol/colección de **carpetas o grupos** (`Group`).
- Catálogo global de **instancias con ID** (`InstanceCatalog`, p. ej. `statue-01`, `lamp-north-03`).
- **Matriz de políticas semánticas** a nivel de proyecto (con posibilidad de sobrescritura por grupo).
- Configuración del **pipeline de reconstrucción** y estado de tareas.

### 2.2 Grupos / Carpetas (`Group`)
Un proyecto organiza sus fotos en grupos. Existen dos tipos de grupo:
1. **Grupo atómico (`Atomic`)**: corresponde a una carpeta, sesión de captura o sub-zona. Contiene referencias a sus fotos, sus poses previas/calculadas y sus resultados propios:
   - **Entorno (`Environment`)**: puntos de geometría (nube de puntos dispersa y densa) y representación visible 3D de la escena del grupo, plano de suelo estimado y contexto de cielo/fondo.
   - **Modelo (`ModelAsset`)**: malla 3D reconstruida (malla estática principal, capa opcional de árboles/vegetación y sub-mallas opcionales por objeto con ID).
   - **Texturas (`TextureSet`)**: mapas de color/albedo, normales, rugosidad y coordenadas UV.
2. **Grupo fusionado (`Merged`, no destructivo — fase futura `v0.6`)**: combina 2 o más grupos existentes. **Regla de exclusividad**: como una misma foto no puede estar en varios grupos activos a la vez, al fusionar dos o más grupos los grupos originales se **ocultan/archivan** automáticamente (conservándose intactos en segundo plano solo por si se deshace la fusión). Almacena:
   - Lista de grupos hijos con su transformación relativa 3D (traslación, rotación, escala).
   - Restricciones de alineación usadas en la fusión:
     - Colocación manual 3D por el usuario,
     - Emparejamiento por **objetos compartidos con el mismo ID** (`InstanceId`),
     - Emparejamiento visual automático mediante fotos solapadas o fotos puente.
   - Resultado compuesto visible (entorno unificado, poses en sistema común y, opcionalmente bajo demanda, vista/exportación consolidada).

### 2.3 Pre-posicionamiento de fotos (*Camera Priors*)
Antes de ejecutar cualquier cálculo de fotogrametría:
- El usuario puede seleccionar una o varias fotos en el visor 3D y colocarlas aproximadamente donde cree que se tomaron (posición 3D + orientación + radio de confianza/incertidumbre).
- Cada foto mantiene separadas:
  - `prior_pose`: estimación inicial (manual o sugerida por IA) con `provenance`, `confidence`, `position_sigma_m` y `rotation_sigma_deg`.
  - `computed_pose`: pose refinada resultante del solver SfM, con error de reproyección e indicador de validez.
- El visor 3D muestra visualmente ambos estados de forma diferenciada (ej. frustum cian/amarillo para *prior*, verde sólido para *calculada*, con línea de desplazamiento si difieren).

### 2.4 Segmentación semántica de fotos
Cada foto puede seccionarse en regiones (polígonos, pinceles/máscaras rasterizadas o superpíxeles en fases futuras), donde cada región tiene:
- Una **clase semántica** (`SemanticClass`),
- Un **ID de instancia opcional** (`InstanceId`), obligatorio para `Identified` y opcional para desambiguar `Repetitive` u otros objetos,
- Metadatos de origen (`provenance` y `confidence`).

#### Clases semánticas soportadas por defecto
1. **Cielo (`Sky`)**: no aporta puntos de cálculo ni geometría de malla; se utiliza para aislar el fondo y construir/iluminar el entorno visual del cielo.
2. **Objetos que no se mueven (`Static`)**: máxima prioridad en el cálculo de poses (intra-grupo e inter-grupo) y en la reconstrucción de malla y texturas.
3. **Objetos que a veces sí, a veces no (`Intermittent`)**: elementos semi-estáticos que no queremos en el modelo final (ej. coches aparcados, muebles temporales, andamios). Por defecto se permiten en el cálculo **dentro de una misma sesión/grupo** si estuvieron inmóviles durante esa toma, pero se excluyen de la malla, de las texturas y del emparejamiento entre sesiones/grupos.
4. **Objetos que se mueven (`Dynamic`)**: excluidos tanto del cálculo como del modelo y las texturas.
5. **Personas (`Person`)**: excluidas de cálculo, modelo y texturas; categoría propia para facilitar detección por IA y futuros filtros de privacidad.
6. **Árboles / Vegetación (`Tree`)**: peso bajo o excluidos del cálculo rígido de cámaras (por movimiento del follaje con el viento), reconstruibles en una capa/malla separada.
7. **Suelo (`Ground`)**: usado en cálculo y modelo, y además aporta restricción geométrica para estimar el plano base, orientación vertical y referencia al fusionar grupos.
8. **Objetos con ID (`Identified`)**: regiones etiquetadas con un identificador de instancia persistente en el proyecto (ej. `puerta-principal`, `estatua-01`). Sirven como anclas fuertes de correspondencia entre fotos del mismo grupo, para alinear fusiones entre grupos distintos y para poder separar/exportar ese objeto como sub-malla independiente.
9. **Cosas que se repiten (`Repetitive`)**: ventanas idénticas, columnas, farolas, patrones arquitectónicos repetidos. El matcher restringe sus emparejamientos usando los priors de cámara y geometría vecina (evitando falsos positivos que colapsen la escena), permitiendo además asignar un `InstanceId` cuando el usuario o la IA desambigüen una instancia concreta.

> Todas las políticas por clase son **configurables** a nivel de proyecto y sobrescribibles por grupo.

---

## 3. Requisitos funcionales

### RF-01 · Gestión de proyectos y fotografías
- Crear, abrir y guardar proyectos en formato `.observe.json`.
- Importar carpetas de fotos creando automáticamente grupos o añadiendo fotos a un grupo existente.
- Leer dimensiones de imagen y metadatos básicos (con soporte progresivo de EXIF/GPS/focal).

### RF-02 · Gestión de grupos (y fusión futura en `v0.6`)
- Listar, crear, renombrar y seleccionar grupos atómicos en el panel izquierdo; cada foto pertenece a un único grupo activo a la vez.
- *(Fase `v0.6`)* Crear un grupo fusionado a partir de 2 o más grupos ocultando automáticamente los grupos origen para mantener la exclusividad de pertenencia de cada foto, sin destruirlos para permitir deshacer la fusión.
- *(Fase `v0.6`)* Ajustar la transformación 3D de alineación, registrar restricciones por `InstanceId` compartido / fotos puente y validar ausencia de ciclos.

### RF-03 · Interfaz de paneles fijos (estilo Ableton) y visor espacial 3D
- Layout desktop de **paneles fijos acoplados (*tiled panes*)** con divisores redimensionables sin ventanas flotantes accidentales: barra de menú superior, explorador izquierdo (grupos y fotos), área central con conmutador rápido entre **Modelo 3D / Entorno** y **Capas de la Foto (2D)**, inspector derecho (pose, capas, modelos, políticas) y panel inferior (tira de fotos con miniaturas y consola de pipeline).
- Visualizar el **entorno** (nube de puntos de geometría) y el **modelo/texturas** (incluyendo modelos 3D importados `.obj/.ply/.gltf/.glb/.fbx`) del grupo activo o de la fusión activa.
- Visualizar la posición y orientación de todas las fotos del grupo mediante frustums 3D (diferenciando *prior* vs. *calculada* y foto seleccionada).
- Cámara orbital fluida (orbitar, pan, zoom, enfocar modelos importados).
- Filtros de visualización por clase semántica (ej. ocultar clases excluidas del modelo para previsualizar el resultado limpio).
- Selección interactiva de fotos y grupos desde paneles y tira inferior.

### RF-04 · Pre-posicionamiento manual de cámaras (priors)
- Mover y rotar la pose previa de cualquier foto en 3D mediante controles directos y gizmos (traslación/rotación).
- Ajustar el radio de incertidumbre/confianza del prior (`position_sigma_m`, `rotation_sigma_deg`).
- Permitir colocar fotos en lote (ej. trayectoria aproximada o rejilla alrededor del objeto) en fases posteriores.

### RF-05 · Editor 2D de segmentación semántica e IDs
- Abrir cualquier foto en un editor 2D con zoom/pan.
- Crear y editar regiones mediante polígonos y pinceles/máscaras, asignando una `SemanticClass`.
- Crear, buscar y asignar `InstanceId` desde el catálogo del proyecto (con código de color consistente en todas las fotos y en el visor 3D).
- Editar la matriz de políticas semánticas del proyecto o sobrescribirla por grupo.

### RF-06 · Pipeline modular de fotogrametría
- Arquitectura por etapas desacopladas con contratos explícitos:
  1. Ingesta y calibración inicial (EXIF / intrínsecos),
  2. Extracción de características (*features*) filtrada por máscaras semánticas,
  3. Emparejamiento (*matching*) consciente de priors, clases (`Intermittent`, `Repetitive`) e `InstanceId`,
  4. Estimación de estructura y movimiento (*SfM / Bundle Adjustment*) con términos de prior de cámara y plano de suelo,
  5. Reconstrucción densa / entorno de puntos de geometría (excluyendo clases prohibidas y separando capas como `Tree` o sub-mallas por ID),
  6. Mallado y texturizado (excluyendo `Intermittent`, `Dynamic`, `Person`, `Sky`),
  7. Alineación y composición de grupos fusionados.
- Soporte para adaptadores de motores externos (COLMAP, OpenMVS) y backends propios/IA (MASt3R/VGGT) enchufables por etapa.

### RF-07 · Extensibilidad para IA (fase posterior)
- Interfaz de proveedor de IA para:
  - Sugerir poses previas (`IA Pose Estimator`),
  - Proponer máscaras semánticas por clase (`IA Semantic Segmenter`),
  - Asociar instancias con el mismo `InstanceId` entre fotos (`IA Instance Tracker`).
- Flujo de revisión humana: aceptar (`AiVerified`), corregir (`Manual`) o descartar propuestas sin sobrescribir trabajo manual.

### RF-08 · Importación y exportación
- Exportar nube de puntos (PLY) y modelos/sub-mallas 3D (OBJ, glTF/GLB) por grupo, por capa semántica o por `InstanceId` (apoyado en Assimp / escritores nativos).

---

## 4. Requisitos no funcionales

- **RNF-01 Rendimiento**: El visor debe mantener interacción fluida (>= 60 FPS en proyectos medianos) separando el hilo de render/UI de los jobs de cálculo.
- **RNF-02 Portabilidad del núcleo**: `observe_core` debe compilar en C++20 estándar sin dependencias de API de Windows ni de GPU.
- **RNF-03 Evolución gráfica**: La capa de renderizado (`observe_render`) debe aislar OpenGL detrás de `IRenderBackend` para facilitar un futuro backend Vulkan.
- **RNF-04 Trazabilidad y testabilidad**: Toda regla de dominio crítica (políticas semánticas, DAG de fusiones, persistencia JSON, filtrado de matching) debe contar con pruebas automatizadas en CTest.
- **RNF-05 Licencia**: Todo el código propio y dependencias obligatorias bajo licencias permisivas (MIT / BSD / Zlib / Apache 2.0).
