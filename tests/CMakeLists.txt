add_executable(test_types test_types.cpp)
target_link_libraries(test_types PRIVATE slako)
add_test(NAME types COMMAND test_types)

add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE slako)
add_test(NAME core COMMAND test_core)

add_executable(test_expander test_expander.cpp)
target_link_libraries(test_expander PRIVATE slako)
add_test(NAME expander COMMAND test_expander)

add_executable(test_matrix test_matrix.cpp)
target_link_libraries(test_matrix PRIVATE slako)
add_test(NAME matrix COMMAND test_matrix)

add_executable(test_operator test_operator.cpp)
target_link_libraries(test_operator PRIVATE slako)
add_test(NAME operator COMMAND test_operator)

add_executable(test_spmv test_spmv.cpp)
target_link_libraries(test_spmv PRIVATE slako)
add_test(NAME spmv COMMAND test_spmv)