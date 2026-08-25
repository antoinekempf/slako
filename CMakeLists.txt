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

FetchContent_Declare(nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)

set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_MakeAvailable(yaml-cpp)
FetchContent_MakeAvailable(nlohmann_json)
unset(CMAKE_POLICY_VERSION_MINIMUM)




# --- Required Dependencies --------------------------------------------------------
find_package(Kokkos 5.2 REQUIRED)                                           
find_package(KokkosKernels 5.2 REQUIRED)   

# --- Provenance de la source ----------------------------------------------
# Le SHA est figé à la CONFIGURATION, pas au build : après quelques commits il
# est périmé. Acceptable pour l'instant, mais à savoir avant de citer un
# résultat -- d'où le suffixe -dirty, qui évite au moins d'attribuer une mesure
# à un commit qui ne la produit pas.
execute_process(COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  OUTPUT_VARIABLE SLAKO_GIT_SHA
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
execute_process(COMMAND git diff --quiet
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  RESULT_VARIABLE SLAKO_GIT_DIRTY)
if(NOT SLAKO_GIT_DIRTY EQUAL 0)
  set(SLAKO_GIT_SHA "${SLAKO_GIT_SHA}-dirty")
endif()
message(STATUS "slako: git ${SLAKO_GIT_SHA}")

# --- Library -------------------------------------------------------------
add_library(slako SHARED
  src/core/Types.cpp
  src/core/Provenance.cpp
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
  PRIVATE yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json)

string(TOUPPER "${CMAKE_BUILD_TYPE}" SLAKO_BUILD_TYPE_UC)

target_compile_definitions(slako PRIVATE                                    
  SLAKO_VERSION="${PROJECT_VERSION}"
  SLAKO_GIT_SHA="${SLAKO_GIT_SHA}"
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

