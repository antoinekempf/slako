# Run at BUILD time (cmake -P) to write the generated header holding the git
# commit. The header is only rewritten when its content changes, so a build
# with an unchanged commit recompiles nothing.
#
# Inputs: SRC_DIR (repository root), IN (template), OUT (generated header).

find_package(Git QUIET)
set(SLAKO_GIT_SHA "unknown")
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
    WORKING_DIRECTORY ${SRC_DIR}
    OUTPUT_VARIABLE _sha
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _rc
    ERROR_QUIET)
  if(_rc EQUAL 0 AND _sha)
    set(SLAKO_GIT_SHA "${_sha}")
    # Tracked files, staged or not, against HEAD. Untracked files are ignored
    # on purpose: results and local experiments must not mark a build dirty.
    execute_process(COMMAND ${GIT_EXECUTABLE} diff --quiet HEAD
      WORKING_DIRECTORY ${SRC_DIR}
      RESULT_VARIABLE _dirty
      ERROR_QUIET)
    if(NOT _dirty EQUAL 0)
      set(SLAKO_GIT_SHA "${SLAKO_GIT_SHA}-dirty")
    endif()
  endif()
endif()

configure_file(${IN} ${OUT} @ONLY)
