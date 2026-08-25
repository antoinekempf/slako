// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <map>
#include <string>

#include <slako/core/Samples.hpp>

namespace slako {

struct Cost {
  double flops = 0.0;
  double bytes_min = 0.0;
  double bytes_max = 0.0;
};

struct Verification {
  bool   performed = false;
  bool   passed = false;
  double rel_2norm = 0.0;
};

struct RunRecord {
  std::string experiment;
  std::string run_id;     
  std::string matrix_id;
  std::string kernel;

  std::map<std::string, std::string> config;        // format, block_size, algo
  std::map<std::string, double>      matrix_stats;  // rows, nnz, fill_ratio
  std::map<std::string, std::string> notes;         // metadata

  Cost         cost;
  Samples      samples;
  double       setup_time_s = 0.0;
  Verification verification;

  bool        ok = true;
  std::string error;
};



} // namespace slako