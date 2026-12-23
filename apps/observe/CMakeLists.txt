add_executable(observe_app
    src/main.cpp
    src/logger.cpp
    src/file_dialogs.cpp
    src/asset_importers.cpp
    src/imgui_sdl2_bridge.cpp
    src/photo_layer_editor.cpp
    src/patask_bridge_controller.cpp
    src/sfm_job_runner.cpp
    src/studio_theme.cpp
    src/video_importer.cpp
)

target_include_directories(observe_app
    PRIVATE
        ${Stb_INCLUDE_DIR}
        ${RAPIDJSON_INCLUDE_DIRS}
)

target_link_libraries(observe_app
    PRIVATE
        observe::core
        observe::sfm
        observe::render
        SDL2::SDL2
        SDL2::SDL2main
        OpenGL::GL
        imgui::imgui
        assimp::assimp
)

if(TARGET patask::bridge_core)
    target_link_libraries(observe_app PRIVATE patask::bridge_core)
    target_compile_definitions(observe_app PRIVATE OBSERVE_HAS_PATASK_SDK=1)
endif()

if(WIN32)
    target_link_libraries(observe_app PRIVATE comdlg32 ole32 shell32 mfplat mfreadwrite mfuuid)
endif()
