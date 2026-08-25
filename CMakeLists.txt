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

add_library(slako
  src/core/Types.cpp
  src/engine/Expander.cpp
  src/engine/ExperimentSpec.cpp)

target_include_directories(slako PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

enable_testing()
add_subdirectory(tests)