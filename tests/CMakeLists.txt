add_executable(observe_tests
    test_core.cpp
)

target_link_libraries(observe_tests
    PRIVATE
        observe::core
)

add_test(NAME observe_core_tests COMMAND observe_tests)
