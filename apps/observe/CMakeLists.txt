add_executable(observe_app
    src/main.cpp
    src/hud_overlay.cpp
)

target_include_directories(observe_app
    PRIVATE
        ${Stb_INCLUDE_DIR}
)

target_link_libraries(observe_app
    PRIVATE
        observe::core
        observe::render
        SDL2::SDL2
        SDL2::SDL2main
        OpenGL::GL
)

if(TARGET imgui::imgui)
    target_link_libraries(observe_app PRIVATE imgui::imgui)
    target_compile_definitions(observe_app PRIVATE OBSERVE_HAS_IMGUI=1)
    message(STATUS "Observe: Dear ImGui detected and enabled in observe_app")
else()
    message(STATUS "Observe: Dear ImGui not installed locally; using built-in OpenGL HUD (install imgui via vcpkg to enable docking panels)")
endif()
