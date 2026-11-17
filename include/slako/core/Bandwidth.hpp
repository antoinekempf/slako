// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstddef>
#include <map>
#include <string>

namespace slako {

// What the memory system of THIS machine, at THIS thread count, can actually move.
//
// An SpMV is limited by memory, and the GB/s of a record (`gbps_min`, `gbps_max`)
// say nothing on their own: 40 GB/s is excellent on one laptop core and poor on a
// server socket. The ceiling is what turns them into "a fraction of what was
// achievable", which is the figure that can be compared between machines and
// between thread counts.
//
// Two numbers, both for arrays far larger than the last-level cache:
//   read_gbps   a sum over one array: pure reads, the closest to what an SpMV does
//               (it reads the matrix and x and writes only y)
//   triad_gbps  a(i) = b(i) + s*c(i), the STREAM convention: 24 bytes per element
//               (two reads, one write; the write-allocate read some CPUs add is not
//               counted, as in STREAM)
// Each is the best of several repetitions, as STREAM reports it: a transient only
// ever slows a run down.
struct BandwidthCeiling {
  double read_gbps = 0.0;
  double triad_gbps = 0.0;
  double array_bytes = 0.0;  // size of each array
  int concurrency = 0;       // threads, as Kokkos sees them

  bool measured() const { return read_gbps > 0.0; }
  std::map<std::string, double> as_map() const;
};

// Size of each array when none is asked for: at least 128 MiB, and at least four
// times the last-level cache when the machine tells us its size (STREAM's rule).
std::size_t default_bandwidth_array_bytes();

// Measures the ceiling on Kokkos' default execution space. `array_bytes` 0 means the
// default size. The arrays are initialised in parallel so that, on a machine with
// several NUMA nodes, the threads that read them are the ones that placed them.
BandwidthCeiling measure_bandwidth(std::size_t array_bytes = 0, int repeats = 10);

// A line saying the machine moved less data per second at the end of a run than at
// its start (the end ceiling below `min_ratio` of the start one), "" otherwise: what
// the sweep ran on was not what its first records were measured against.
std::string bandwidth_warning(const BandwidthCeiling& start, const BandwidthCeiling& end,
                              double min_ratio = 0.9);

}  // namespace slako
