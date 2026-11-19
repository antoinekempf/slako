# One test per line, in alphabetical order: branches that each add a test then touch
# different lines and merge without conflicts (on a single line they all collided).
set(SLAKO_TESTS
  adaptive
  arith_index
  bandwidth
  core
  delaunay
  ell
  environment
  expander
  families
  fem
  generator
  matrix
  mixed
  operator
  permutation
  rcm
  reorder
  reporter
  runner
  schedule
  sell
  sell_simd
  spmm
  spmv
  spmv_simd
  sweep_order
  threads
  timer
  types
  verification
)

foreach(t IN LISTS SLAKO_TESTS)
  add_executable(test_${t} test_${t}.cpp)
  target_link_libraries(test_${t} PRIVATE slako)
  target_compile_options(test_${t} PRIVATE -UNDEBUG)
  add_test(NAME ${t} COMMAND test_${t})
endforeach()

# The driver as a process (needs the engine, which the unit tests above do not).
add_test(NAME driver_threads
  COMMAND ${CMAKE_COMMAND}
    -DENGINE=$<TARGET_FILE:slako_engine>
    -DWORKDIR=${CMAKE_CURRENT_BINARY_DIR}/driver_threads
    -P ${CMAKE_CURRENT_SOURCE_DIR}/driver_threads.cmake)
