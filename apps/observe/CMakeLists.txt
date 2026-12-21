add_executable(observe_app
    src/main.cpp
    src/logger.cpp
    src/file_dialogs.cpp
    src/asset_importers.cpp
    src/imgui_sdl2_bridge.cpp
    src/photo_layer_editor.cpp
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
        imgui::imgui
        assimp::assimp
)

if(WIN32)
    target_link_libraries(observe_app PRIVATE comdlg32 ole32)
endif()
