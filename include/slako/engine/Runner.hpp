// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <functional>
#include <vector>

#include <slako/core/Bandwidth.hpp>
#include <slako/core/Result.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/kernels/Kernel.hpp>

namespace slako {

// Executes an expanded sweep. Per point:
//
//   1. resolve  kernel from the registry, matrix from the cache
//   2. setup    untimed by contract, measured, reported
//   3. warmup   measure.warmup invocations, discarded
//   4. measure  repeat until BOTH repetitions and min_time_s are satisfied;
//               fence after each invocation; one sample per repetition
//   5. verify   against this matrix's reference point
//   6. emit     one RunRecord, streamed out immediately
//
// Records are streamed rather than accumulated: a sweep killed by a scheduler
// wall clock still leaves every completed point on disk. A point that throws
// is caught, recorded with ok=false and its message, and the sweep continues
// -- one unsupported combination must not lose an hour of queue time.
class Runner {
 public:
  Runner(const ExperimentSpec&, std::function<void(const RunRecord&)> sink);

  void run(const std::vector<RunSpec>&);

  // Added to every record's `round`. Set by the driver when it runs the same
  // sweep at several thread counts in passes (--thread-rounds), so that the passes
  // do not reuse each other's round numbers.
  int round_offset = 0;

  // The ceiling measured at the start of run() (not measured() if the experiment turned
  // it off), for the driver to compare with one taken at the end.
  const BandwidthCeiling& bandwidth() const { return bandwidth_; }

  // Invoked before each point. The default writes one line to stderr so stdout
  // stays machine-readable when the console reporter is piped.
  std::function<void(std::size_t idx, std::size_t total, const RunSpec&)> on_begin;

 private:
  RunRecord execute_one(const RunSpec&, const result_view_t& reference);

  const ExperimentSpec& spec_;
  BandwidthCeiling bandwidth_;
  double timer_overhead_ = 0.0;  // what a timer read and a fence cost, measured at run()
  std::function<void(const RunRecord&)> sink_;
};

// Fails, listing what is available, if the experiment names a kernel or a matrix
// source that is not registered. Kept apart from ExperimentSpec::validate()
// (which only reads the file) so that `validate` in the driver catches the
// mistake before a sweep is queued rather than at its first point.
void check_registered(const ExperimentSpec&);

// Translates a RunSpec (strings) into a RunContext (enums). Kept out of the
// runner so it is testable, and because this is where YAML values become
// types -- with a clear message when a value has no mapping.
RunContext build_context(const ExperimentSpec&, const RunSpec&);

// Relative 2-norm bound a point must meet against the reference: the spec's
// fp64 tolerance, or the looser fp32 one when the point or the reference is fp32.
double verify_tolerance(const ExperimentSpec&, Arith point);

// Releases the cache-flush buffer. Must be called before Kokkos::finalize,
// like clear_matrix_cache: it is a static holding a View, hence destroyed too
// late if left to process-exit cleanup.
void clear_flush_buffer();

// Size of the cache-flush buffer, reported in the provenance: a flush smaller
// than the LLC gives the illusion of having purged. Note that the flush itself
// is disabled by default -- see docs/ARCHITECTURE.md.
std::size_t flush_buffer_bytes();

}  // namespace slako