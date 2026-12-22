# SPDX-License-Identifier: CeCILL-B
cmake_minimum_required(VERSION 3.23)
project(slako
  VERSION 0.2.0
  DESCRIPTION "Sparse Linear Algebra Kernel Optimization"
  LANGUAGES CXX)

# Kokkos 5.x mandates C++20 and propagates it through its INTERFACE target.
# Declared here so the standard is visible in this file rather than silently
# imposed, and so targets that do not link Kokkos use the same standard.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Environment dependencies ---------------------------------------------
# Found, never vendored. The whole point of a SLAKO result is to name the exact
# version it was taken against, so a developer can reproduce it on their own
# branch. Pinning Kokkos as a submodule would freeze precisely the variable
# this framework exists to vary.
#
# 5.2 is the version the project is developed and tested against, not a
# demonstrated minimum: lower it once an older build has been validated.
find_package(Kokkos 5.2 QUIET)
find_package(KokkosKernels 5.2 QUIET)
if(NOT Kokkos_FOUND OR NOT KokkosKernels_FOUND)
  message(FATAL_ERROR
    "SLAKO needs Kokkos >= 5.2 AND KokkosKernels >= 5.2, installed (not just "
    "built) and visible to CMake. Point CMAKE_PREFIX_PATH at the install prefix "
    "that contains lib/cmake/Kokkos and lib/cmake/KokkosKernels, e.g.\n"
    "  cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/kokkos-install\n"
    "or set Kokkos_DIR / KokkosKernels_DIR. Both must be built position-"
    "independent (-DCMAKE_POSITION_INDEPENDENT_CODE=ON). Step-by-step "
    "instructions: README.md, section 'Building Kokkos and KokkosKernels'.\n"
    "Found: Kokkos=${Kokkos_FOUND} KokkosKernels=${KokkosKernels_FOUND}")
endif()

# --- Vendored dependencies ------------------------------------------------
# Release tarballs rather than git clones: a clone pulls the full history for a
# handful of source files -- nlohmann/json took twelve minutes to configure on
# first use. Tarballs are small, hash-verified, and cached by CMake.
#
# Set FETCHCONTENT_BASE_DIR to a shared path to avoid re-downloading on every
# fresh build directory or new machine.
include(FetchContent)

FetchContent_Declare(yaml-cpp
  URL https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz
  URL_HASH SHA256=fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16)
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)

# yaml-cpp 0.8.0 declares cmake_minimum_required(VERSION 3.4), which CMake >= 4
# refuses. Set only while configuring the dependencies, then cleared: left in
# place it would also apply to SLAKO, silently disabling its modern policies.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_MakeAvailable(yaml-cpp)
FetchContent_MakeAvailable(nlohmann_json)
unset(CMAKE_POLICY_VERSION_MINIMUM)

# --- Source provenance ------------------------------------------------------
# The git commit is resolved at BUILD time, not at configure time, so it never
# goes stale after a commit. The generated header is rewritten only when its
# content changes: only Provenance.cpp depends on it and gets recompiled.
# "-dirty" marks uncommitted changes to tracked files; "unknown" means no git
# (e.g. a release tarball).
set(SLAKO_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
add_custom_target(slako_git_sha
  COMMAND ${CMAKE_COMMAND}
    -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}
    -DIN=${CMAKE_CURRENT_SOURCE_DIR}/cmake/slako_git_sha.h.in
    -DOUT=${SLAKO_GENERATED_DIR}/slako_git_sha.h
    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GitSha.cmake
  BYPRODUCTS ${SLAKO_GENERATED_DIR}/slako_git_sha.h
  COMMENT "slako: resolving git commit"
  VERBATIM)

# --- Library --------------------------------------------------------------
# SHARED, not static: matrix sources and kernels self-register through static
# objects. In a static archive the linker drops any translation unit whose
# symbols are never referenced -- the registry ends up empty, with no error and
# no warning. A very confusing failure the first time it happens.
#
# SpmvKernel is the slow one to compile: one generated file per type combination (vectors,
# index, matrix values), so that they build in parallel.
set(SLAKO_SPMV_SOURCES)
foreach(types "double;double" "float;float" "double;float")
  list(GET types 0 SLAKO_S)
  list(GET types 1 SLAKO_V)
  foreach(bits 32 64)
    set(SLAKO_I std::int${bits}_t)
    set(out ${SLAKO_GENERATED_DIR}/SpmvKernel_${SLAKO_S}_${SLAKO_V}_int${bits}.cpp)
    configure_file(src/kernels/SpmvKernelInst.cpp.in ${out} @ONLY)
    list(APPEND SLAKO_SPMV_SOURCES ${out})
  endforeach()
endforeach()

add_library(slako SHARED
  ${SLAKO_SPMV_SOURCES}
  src/core/Types.cpp
  src/core/Provenance.cpp
  src/core/Environment.cpp
  src/core/Bandwidth.cpp
  src/core/TimerOverhead.cpp
  src/engine/Expander.cpp
  src/engine/ThreadSweep.cpp
  src/engine/ExperimentSpec.cpp
  src/io/MatrixBundle.cpp
  src/io/MatrixMarketSource.cpp
  src/io/DgStructuredSource.cpp
  src/io/Delaunay.cpp
  src/io/FemUnstructuredSource.cpp
  src/io/SyntheticSources.cpp
  src/io/Permutation.cpp
  src/format/Operator.cpp
  src/kernels/Kernel.cpp
  src/kernels/SpmvKernel.cpp
  src/kernels/BellSpmvKernel.cpp
  src/kernels/SimdSpmvKernel.cpp
  src/kernels/SimdBsrSpmvKernel.cpp
  src/kernels/CgKernel.cpp
  src/kernels/SellSpmvKernel.cpp
  src/engine/Runner.cpp
  src/engine/Reporter.cpp)

add_dependencies(slako slako_git_sha)
target_include_directories(slako PRIVATE ${SLAKO_GENERATED_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels)
target_include_directories(slako PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

# PUBLIC for Kokkos, PRIVATE for the rest: public headers expose Kokkos::View,
# so any consumer of libslako needs its includes; none ever exposes a YAML node
# or a JSON object.
target_link_libraries(slako
  PUBLIC  Kokkos::kokkos Kokkos::kokkoskernels
  PRIVATE yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json)

# Optimization flags live in the build-type variable, not in CMAKE_CXX_FLAGS.
# They belong in the provenance: -O2 versus -O3 changes a measurement.
string(TOUPPER "${CMAKE_BUILD_TYPE}" SLAKO_BUILD_TYPE_UC)

target_compile_definitions(slako PRIVATE
  SLAKO_VERSION="${PROJECT_VERSION}"
  SLAKO_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
  SLAKO_CXX_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
  SLAKO_CXX_FLAGS="${CMAKE_CXX_FLAGS_${SLAKO_BUILD_TYPE_UC}}"
  SLAKO_KOKKOS_VERSION="${Kokkos_VERSION}"
  SLAKO_KOKKOSKERNELS_VERSION="${KokkosKernels_VERSION}")

# --- Driver ---------------------------------------------------------------
add_executable(slako_engine driver/main.cpp)
target_link_libraries(slako_engine PRIVATE slako)

# --- Testing --------------------------------------------------------------
enable_testing()
add_subdirectory(tests)

# --- Formatting -----------------------------------------------------------
# Named slako-format rather than format: yaml-cpp already defines a target
# called `format`, and FetchContent brings it into this project's target
# namespace. A target rather than a documented command -- a rule that has to be
# remembered is a rule that drifts. clang-format output varies between major
# versions; the pinned one is in CONTRIBUTING.md.
find_program(SLAKO_CLANG_FORMAT clang-format)
if(SLAKO_CLANG_FORMAT)
  file(GLOB_RECURSE SLAKO_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/driver/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp)
  add_custom_target(slako-format COMMAND ${SLAKO_CLANG_FORMAT} -i ${SLAKO_SOURCES})
endif()
