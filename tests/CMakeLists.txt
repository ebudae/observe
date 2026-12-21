add_executable(observe_tests
    test_core.cpp
)

target_link_libraries(observe_tests
    PRIVATE
        observe::core
)

add_test(NAME observe_core_tests COMMAND observe_tests)

add_executable(observe_sfm_tests
    test_sfm.cpp
)

target_link_libraries(observe_sfm_tests
    PRIVATE
        observe::sfm
)

add_test(NAME observe_sfm_tests COMMAND observe_sfm_tests)
