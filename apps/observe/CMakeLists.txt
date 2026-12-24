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
    src/ai_vision_engine.cpp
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
    target_link_libraries(observe_app PRIVATE comdlg32 ole32 shell32 mfplat mfreadwrite mfuuid winhttp)
endif()

# Optional ONNX Runtime + DirectML (MIT license, decoupled AI vision provider — Rules R-01 & R-03)
set(OBSERVE_ORT_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime")
if(WIN32 AND EXISTS "${OBSERVE_ORT_DIR}/include/onnxruntime_cxx_api.h" AND EXISTS "${OBSERVE_ORT_DIR}/lib/onnxruntime.lib")
    message(STATUS "Observe AI Vision: ONNX Runtime DirectML enabled (${OBSERVE_ORT_DIR})")
    target_include_directories(observe_app PRIVATE "${OBSERVE_ORT_DIR}/include")
    target_link_libraries(observe_app PRIVATE "${OBSERVE_ORT_DIR}/lib/onnxruntime.lib")
    target_compile_definitions(observe_app PRIVATE OBSERVE_HAS_ONNXRUNTIME=1)
    if(EXISTS "${OBSERVE_ORT_DIR}/include/dml_provider_factory.h")
        target_compile_definitions(observe_app PRIVATE OBSERVE_HAS_DIRECTML=1)
    endif()
    add_custom_command(TARGET observe_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OBSERVE_ORT_DIR}/bin/onnxruntime.dll"
            "$<TARGET_FILE_DIR:observe_app>/onnxruntime.dll"
        COMMENT "Copying onnxruntime.dll next to observe_app.exe"
    )
    if(EXISTS "${OBSERVE_ORT_DIR}/bin/DirectML.dll")
        add_custom_command(TARGET observe_app POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${OBSERVE_ORT_DIR}/bin/DirectML.dll"
                "$<TARGET_FILE_DIR:observe_app>/DirectML.dll"
            COMMENT "Copying DirectML.dll next to observe_app.exe"
        )
    endif()
endif()
