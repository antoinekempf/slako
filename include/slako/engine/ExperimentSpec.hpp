// SPDX-License-Identifier: BSD-3-Clause
#pragma once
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

  struct Constraint {
    std::map<std::string, std::string> when;
    std::map<std::string, std::string> require;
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
  };

  struct VerifySpec {
    bool enabled = true;
    std::map<std::string, std::string> reference;
    double rel_2norm_tol = 1e-12;
  };

  std::string name;
  std::string description;
  std::string schema = "slako/experiment/v1";

  std::vector<MatrixEntry> matrices;
  std::vector<std::string> kernels;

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