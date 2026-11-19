// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace slako {

struct ExperimentSpec {
  struct MatrixEntry {
    std::string id;
    std::string source;
    std::map<std::string, std::string> params;
    std::map<std::string, std::string> tags;
  };

  // `params` is free-form and never validated centrally, same as
  // MatrixEntry::params: a kernel interprets its own keys (see
  // RunContext::options), so a new kernel-specific parameter never requires
  // touching ExperimentSpec or Expander. `kernels: [spmv]` (a bare name) is
  // shorthand for `{name: spmv}` with empty params.
  struct KernelEntry {
    std::string name;
    std::map<std::string, std::string> params;
  };

  // Every key maps to the values it accepts: a scalar in the YAML is the one
  // value, a list is "any of these". `when` applies when every key's value is one
  // of its list; `require` holds when every key's value is one of its list.
  struct Constraint {
    std::map<std::string, std::vector<std::string>> when;
    std::map<std::string, std::vector<std::string>> require;
  };

  struct Measure {
    int warmup = 10;
    int repetitions = 50;
    double min_time_s = 0.0;
    double timeout_s = 120.0;
    std::string statistic = "median";
    // Off by default: no variant could be shown to evict the LLC without
    // external instrumentation, and the one tested perturbed timings in an
    // unexplained direction. See docs/ARCHITECTURE.md before flipping this
    // to true in an experiment YAML.
    bool flush_cache = false;
    // The order the points of a matrix run in. `sequential` is the order of the
    // axes in the file: the last axis varies fastest, so anything that drifts
    // with time (thermal throttling, a battery draining, a neighbour starting a
    // job) lines up with the last axis and looks like an effect of it.
    // `shuffled` (the default) runs them in a seeded random order instead, which
    // spreads such a drift over the points. Matrices stay grouped.
    std::string order = "shuffled";
    std::uint64_t order_seed = 20260825;
    // How many times the whole sweep is run, each time in its own order. Every
    // record carries its round, and a point has one record per round: the
    // spread across rounds is what the machine's drift looks like, and a median
    // across rounds is a number that does not depend on when the point ran.
    int rounds = 1;
    // Measure the machine's memory-bandwidth ceiling at the start of the run (about
    // a second) and record it with the fraction of it each point reaches. Size of
    // each array in MiB; 0 picks it from the cache size.
    bool bandwidth = true;
    // Back-to-back runs timed together, each sample being their time over this count. 1
    // (the default) times every run alone. For a kernel of a few microseconds the timer
    // read and the fence are a visible part of a sample: a larger count amortises them,
    // and 0 (`auto` in the YAML) picks the count, per point, that keeps them under 2%.
    // Cannot be combined with flush_cache, which acts between runs.
    int batch = 1;
    // Keep measuring past `repetitions` until the 95% confidence interval of the median
    // is this tight, as a fraction of the median (0.02: the median is known to +-2%),
    // or until max_repetitions or timeout_s. 0 (the default) measures exactly
    // `repetitions` (and min_time_s), as before. Whatever stops the measurement is
    // recorded as `stop_reason`.
    double target_ci = 0.0;
    int max_repetitions = 1000;
    int bandwidth_array_mib = 0;
  };

  struct VerifySpec {
    bool enabled = true;
    std::map<std::string, std::string> reference;
    double rel_2norm_tol = 1e-12;
    // Used instead when the point or the reference is fp32, which cannot meet
    // an fp64 tolerance. The error to expect is a few times 6e-8 (fp32
    // rounding of the values and of the accumulation); a wrong index or block
    // is far above 1e-4.
    double rel_2norm_tol_fp32 = 1e-4;
  };

  std::string name;
  std::string description;
  std::string schema = "slako/experiment/v1";

  std::vector<MatrixEntry> matrices;
  std::vector<KernelEntry> kernels;

  std::map<std::string, std::vector<std::string>> axes;

  std::vector<Constraint> constraints;
  Measure measure;
  VerifySpec verify;
  std::string output_dir = "results";

  static ExperimentSpec from_file(const std::string& path);
  static ExperimentSpec from_string(const std::string& yaml);

  void validate() const;
};

}  // namespace slako