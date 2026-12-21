add_library(observe_render STATIC
    src/camera.cpp
    src/opengl_backend.cpp
)

add_library(observe::render ALIAS observe_render)

target_include_directories(observe_render
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(observe_render
    PUBLIC
        observe::core
        glm::glm
        OpenGL::GL
)
