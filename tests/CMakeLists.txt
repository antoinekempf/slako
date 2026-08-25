add_executable(test_types test_types.cpp)
target_link_libraries(test_types PRIVATE slako)
add_test(NAME types COMMAND test_types)