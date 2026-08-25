add_executable(test_types test_types.cpp)
target_link_libraries(test_types PRIVATE slako)
add_test(NAME types COMMAND test_types)

add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE slako)
add_test(NAME core COMMAND test_core)