# SPDX-License-Identifier: BSD-3-Clause
cmake_minimum_required(VERSION 3.23)
project(slako
  VERSION 0.1.0
  DESCRIPTION "Sparse Linear Algebra Kernel Optimization"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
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
FetchContent_MakeAvailable(yaml-cpp)

# --- Library -------------------------------------------------------------
add_library(slako
  src/core/Types.cpp
  src/engine/Expander.cpp
  src/engine/ExperimentSpec.cpp)

target_include_directories(slako PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

target_link_libraries(slako PRIVATE yaml-cpp::yaml-cpp)

# --- Driver ---------------------------------------------------------------
add_executable(slako_engine driver/main.cpp)
target_link_libraries(slako_engine PRIVATE slako)

# --- Testing --------------------------------------------------------------
enable_testing()
add_subdirectory(tests)

