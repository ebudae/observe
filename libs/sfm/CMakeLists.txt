add_library(observe_sfm STATIC
    src/sfm_math.cpp
    src/feature_extractor.cpp
    src/sfm_engine.cpp
    src/mvs_dense.cpp
    src/mesh_reconstructor.cpp
    src/texture_baker.cpp
)

add_library(observe::sfm ALIAS observe_sfm)

target_include_directories(observe_sfm
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${Stb_INCLUDE_DIR}
)

target_link_libraries(observe_sfm
    PUBLIC
        observe::core
        glm::glm
)
