# The driver as a process: `slako_engine run exp.yaml --threads ...` relaunches itself
# once per thread count and every process appends to the same result file.
#   cmake -DENGINE=<path to slako_engine> -DWORKDIR=<scratch dir> -P driver_threads.cmake
file(REMOVE_RECURSE "${WORKDIR}")
file(MAKE_DIRECTORY "${WORKDIR}")

file(WRITE "${WORKDIR}/exp.yaml" "
schema: slako/experiment/v1
name: threads
matrices: [{id: dg, source: dg_structured, params: {nx: 3, ny: 3, nz: 3, p: 1}}]
kernels: [spmv]
axes: {format: [csr]}
measure: {warmup: 1, repetitions: 2, min_time_s: 0.0}
verify: {enabled: true, reference: {format: csr}}
output: {dir: ${WORKDIR}}
")

# Which execution space this build has decides what is allowed.
execute_process(COMMAND "${ENGINE}" env RESULT_VARIABLE rc OUTPUT_VARIABLE env_out ERROR_QUIET)
string(REGEX MATCH "exec_space: ([A-Za-z]+)" _ "${env_out}")
set(SPACE "${CMAKE_MATCH_1}")
message(STATUS "execution space: ${SPACE}")

function(run_engine out_rc out_err)
  execute_process(COMMAND "${ENGINE}" ${ARGN} RESULT_VARIABLE rc ERROR_VARIABLE err OUTPUT_QUIET)
  set(${out_rc} "${rc}" PARENT_SCOPE)
  set(${out_err} "${err}" PARENT_SCOPE)
endfunction()

function(count_records pattern out)
  file(STRINGS "${WORKDIR}/threads.jsonl" lines)
  set(n 0)
  foreach(line IN LISTS lines)
    string(FIND "${line}" "${pattern}" pos)
    if(NOT pos EQUAL -1)
      math(EXPR n "${n} + 1")
    endif()
  endforeach()
  set(${out} "${n}" PARENT_SCOPE)
endfunction()

# Bad options are refused before anything runs.
run_engine(rc err run "${WORKDIR}/exp.yaml" --threads 2,2)
if(rc EQUAL 0 OR NOT err MATCHES "twice")
  message(FATAL_ERROR "a repeated thread count should be refused (rc=${rc}): ${err}")
endif()
run_engine(rc err run "${WORKDIR}/exp.yaml" --thread-rounds 2)
if(rc EQUAL 0 OR NOT err MATCHES "needs --threads")
  message(FATAL_ERROR "--thread-rounds without --threads should be refused (rc=${rc}): ${err}")
endif()
run_engine(rc err validate "${WORKDIR}/exp.yaml" --threads 2)
if(rc EQUAL 0)
  message(FATAL_ERROR "--threads only applies to run")
endif()

if(SPACE STREQUAL "Serial")
  # One thread: 1 is fine, more is refused with the reason.
  run_engine(rc err run "${WORKDIR}/exp.yaml" --threads 1,2)
  if(rc EQUAL 0 OR NOT err MATCHES "Serial")
    message(FATAL_ERROR "Serial build should refuse --threads 1,2 (rc=${rc}): ${err}")
  endif()
  run_engine(rc err run "${WORKDIR}/exp.yaml" --threads 1)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "--threads 1 should work on a Serial build: ${err}")
  endif()
  count_records("\"concurrency\":\"1\"" n1)
  if(NOT n1 EQUAL 1)
    message(FATAL_ERROR "expected one record at concurrency 1, got ${n1}")
  endif()
elseif(NOT SPACE MATCHES "^(OpenMP|Threads|HPX)$")
  # A GPU: the host's thread count is not what is measured, refused with the reason.
  run_engine(rc err run "${WORKDIR}/exp.yaml" --threads 1,2)
  if(rc EQUAL 0 OR NOT err MATCHES "GPU")
    message(FATAL_ERROR "a GPU build should refuse --threads (rc=${rc}): ${err}")
  endif()
else()
  # One process per count, appending to the same file, each with its own concurrency.
  run_engine(rc err run "${WORKDIR}/exp.yaml" --threads 1,2)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "--threads 1,2 failed (rc=${rc}): ${err}")
  endif()
  count_records("\"concurrency\":\"1\"" n1)
  count_records("\"concurrency\":\"2\"" n2)
  count_records("\"omp_num_threads\":\"2\"" t2)
  if(NOT n1 EQUAL 1 OR NOT n2 EQUAL 1 OR NOT t2 EQUAL 1)
    message(FATAL_ERROR "expected one record per thread count, got ${n1} (1) ${n2} (2) ${t2} (OMP_NUM_THREADS=2)")
  endif()

  # Passes: the sweep again, the rounds of the second pass numbered after the first.
  file(REMOVE "${WORKDIR}/threads.jsonl")
  run_engine(rc err run "${WORKDIR}/exp.yaml" --threads 1,2 --thread-rounds 2)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "--thread-rounds 2 failed (rc=${rc}): ${err}")
  endif()
  count_records("\"concurrency\":\"1\"" p1)
  count_records("\"concurrency\":\"2\"" p2)
  count_records("\"round\":0" r0)
  count_records("\"round\":1" r1)
  if(NOT p1 EQUAL 2 OR NOT p2 EQUAL 2 OR NOT r0 EQUAL 2 OR NOT r1 EQUAL 2)
    message(FATAL_ERROR "expected 2 records per count and rounds 0 and 1 twice each, got ${p1} ${p2} (counts) ${r0} ${r1} (rounds)")
  endif()
endif()
message(STATUS "driver_threads: ok")
