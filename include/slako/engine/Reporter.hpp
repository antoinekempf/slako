// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <memory>
#include <ostream>

#include <slako/core/Result.hpp>

namespace slako {

// Derived metrics, computed in exactly one place so that every consumer of the
// dataset agrees on what "GB/s" means:
//
//   time_s   = statistic(samples)             median by default
//   gflops   = cost.flops   / time / 1e9      useful flops, comparable across formats
//   gbps_min = cost.bytes_min / time / 1e9    perfect reuse of x
//   gbps_max = cost.bytes_max / time / 1e9    no reuse of x
//   rel_mad  = mad / median                   stability, not an error bar
//   timer_overhead_fraction = timer_overhead / (batch * time): the share of a sample
//                             that is the cost of timing it
//   read_bw_fraction_lo/hi = gbps_min/max / the larger of read_gbps and triad_gbps
//                             (only if the record carries one)
//
// A fraction above 1 means the data came from cache, not from memory: compare
// `working_set_bytes` with `llc_bytes` before reading it as a bandwidth.
//
// Both bandwidth bounds are always emitted. Publishing only one invites
// picking the flattering one after the fact.
struct DerivedMetrics {
  double time_s = 0, gflops = 0, gbps_min = 0, gbps_max = 0, rel_mad = 0;
  double read_bw_fraction_lo = 0, read_bw_fraction_hi = 0;  // 0: no ceiling in the record
  // 95% confidence interval of the median time (order statistics, no assumption on the
  // distribution), its half-width as a fraction of the median, and the coverage it really
  // has (below 0.95 only with fewer than six samples). 0 with fewer than two samples.
  double time_ci95_lo_s = 0, time_ci95_hi_s = 0, ci95_rel_halfwidth = 0,
         ci95_coverage = 0;
  // The cost of a timer read and a fence over the time of the sample it is part of (batch
  // runs): the share of the measurement that is the measuring. Above a few percent the
  // point is too short for its time to be taken at face value. 0 if the record has no
  // overhead.
  double timer_overhead_fraction = 0;
  static DerivedMetrics from(const RunRecord&, const std::string& statistic);
};

class Reporter {
 public:
  virtual ~Reporter() = default;
  virtual void write(const RunRecord&) = 0;
  virtual void finish() {}
};

// Human-readable table. Convenient but lossy; never the archived artifact.
std::unique_ptr<Reporter> make_console_reporter(std::ostream&,
                                                const std::string& statistic = "median");

// JSON Lines is the canonical archived artifact: one self-contained record per
// line, provenance included, append-only, concatenable across machines with
// cat, loadable by pandas in one call.
std::unique_ptr<Reporter> make_jsonl_reporter(const std::string& path,
                                              const std::string& statistic = "median");

}  // namespace slako