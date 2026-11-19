// SPDX-License-Identifier: CeCILL-B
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
  bool performed = false;
  bool passed = false;
  double rel_2norm = 0.0;
};

struct RunRecord {
  std::string experiment;
  std::string run_id;
  std::string matrix_id;
  std::string kernel;

  // Which pass over the sweep this record belongs to (0-based; see
  // measure.rounds), and when it was taken: wall clock (UTC) and seconds since
  // the sweep started. Together they put a record on the timeline of the run, so
  // a drift in the machine can be read against it.
  int round = 0;
  std::string timestamp_utc;
  double sweep_elapsed_s = 0.0;

  std::map<std::string, std::string> config;   // format, block_size, algo
  std::map<std::string, double> matrix_stats;  // rows, nnz, fill_ratio
  std::map<std::string, std::string> notes;    // metadata
  // Power and frequency state over the measurement (see core/Environment.hpp):
  // read before warmup and after the last repetition, "a->b" for a field that
  // changed in between.
  std::map<std::string, std::string> environment;
  // The memory-bandwidth ceiling of the machine at this thread count, measured once
  // at the start of the run (see core/Bandwidth.hpp): the same for every record of the
  // run. Empty if measure.bandwidth was off.
  std::map<std::string, double> bandwidth;
  // What a timer read and a fence cost on this machine (measured once per run), and how
  // many back-to-back runs one sample timed (measure.batch): together they say how much
  // of a short kernel's time is the measuring itself.
  double timer_overhead_s = 0.0;
  int batch = 1;

  Cost cost;
  Samples samples;
  double setup_time_s = 0.0;
  Verification verification;

  bool ok = true;
  std::string error;
};

}  // namespace slako