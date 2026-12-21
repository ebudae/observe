add_library(observe_core STATIC
    src/types.cpp
    src/semantics.cpp
    src/bitmap_mask.cpp
    src/exif_reader.cpp
    src/project.cpp
    src/pipeline.cpp
    src/serialization.cpp
    src/demo_project.cpp
)

add_library(observe::core ALIAS observe_core)

target_include_directories(observe_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(observe_core
    PUBLIC
        glm::glm
        RapidJSON
)
