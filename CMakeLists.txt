cmake_minimum_required(VERSION 3.25)

project(observe
    VERSION 0.1.0
    DESCRIPTION "Observe - Semantic & prior-guided photogrammetry application"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OBSERVE_BUILD_APP "Build desktop 3D viewer application (SDL2 + OpenGL)" ON)
option(OBSERVE_BUILD_TESTS "Build observe unit tests" ON)
option(OBSERVE_ENABLE_IMGUI "Enable Dear ImGui panels if imgui is found" ON)

if(MSVC)
    add_compile_options(/W4 /permissive- /utf-8)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(glm CONFIG REQUIRED)
find_package(RapidJSON CONFIG REQUIRED)

add_subdirectory(libs/core)

if(OBSERVE_BUILD_APP)
    find_package(OpenGL REQUIRED)
    find_package(SDL2 CONFIG REQUIRED)
    find_package(Stb REQUIRED)
    if(OBSERVE_ENABLE_IMGUI)
        find_package(imgui CONFIG QUIET)
    endif()

    add_subdirectory(libs/render)
    add_subdirectory(apps/observe)
endif()

if(OBSERVE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
