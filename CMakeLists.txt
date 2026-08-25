# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.23)
project(slako
  VERSION 0.1.0
  DESCRIPTION "Sparse Linear Algebra Kernel Optimization"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Dependencies --------------------------------------------------------
include(FetchContent)
FetchContent_Declare(yaml-cpp
  GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
  GIT_TAG 0.8.0
  GIT_SHALLOW TRUE)
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_MakeAvailable(yaml-cpp)
unset(CMAKE_POLICY_VERSION_MINIMUM)

# --- Required Dependencies --------------------------------------------------------
find_package(Kokkos 5.2 REQUIRED)                                           
find_package(KokkosKernels 5.2 REQUIRED)   

# --- Library -------------------------------------------------------------
add_library(slako SHARED
  src/core/Types.cpp
  src/engine/Expander.cpp
  src/engine/ExperimentSpec.cpp
  src/io/MatrixBundle.cpp
  src/io/MatrixMarketSource.cpp
  src/format/Operator.cpp
  src/kernels/Kernel.cpp
  src/kernels/SpmvKernel.cpp
  src/engine/Runner.cpp
  src/engine/Reporter.cpp)

target_include_directories(slako PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

target_link_libraries(slako
  PUBLIC  Kokkos::kokkos Kokkos::kokkoskernels
  PRIVATE yaml-cpp::yaml-cpp)

target_compile_definitions(slako PRIVATE                                    
  SLAKO_VERSION="${PROJECT_VERSION}"
  SLAKO_KOKKOS_VERSION="${Kokkos_VERSION}"
  SLAKO_KOKKOSKERNELS_VERSION="${KokkosKernels_VERSION}")

# --- Driver ---------------------------------------------------------------
add_executable(slako_engine driver/main.cpp)
target_link_libraries(slako_engine PRIVATE slako)

# --- Testing --------------------------------------------------------------
enable_testing()
add_subdirectory(tests)

