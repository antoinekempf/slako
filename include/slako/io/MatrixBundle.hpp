// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <map>
#include <string>

#include <KokkosSparse_CrsMatrix.hpp>
#include <Kokkos_Core.hpp>

#include <slako/core/Registry.hpp>
#include <slako/core/Types.hpp>

namespace slako {

// Host-side fp64 CSR ground truth for one test problem, loaded once and reused
// across every configuration of the sweep. Re-reading a large MatrixMarket
// file once per point is the classic way to turn a 3-minute benchmark into a
// 2-hour one, and it also leaks I/O noise into setup timings.
//
// The device transfer does not happen here: it belongs to Operator::build and
// must be counted in setup_time_s.
struct MatrixBundle {
  using host_crs_t =
      KokkosSparse::CrsMatrix<scalar_t, ordinal_t, Kokkos::HostSpace, void, size_type>;

  std::string id;
  std::map<std::string, std::string> tags;  // physics, discretization, origin...

  host_crs_t A;

  ordinal_t rows = 0, cols = 0;
  size_type nnz = 0;

  double nnz_per_row_mean = 0.0;
  ordinal_t nnz_per_row_min = 0, nnz_per_row_max = 0;

  // Max |i - j| over the nonzeros. Characterises locality before any
  // reordering exists, so that when RCM lands the before/after comparison is
  // already available on runs archived today.
  ordinal_t profile_bandwidth = 0;

  // Bytes touched by one full CSR sweep of the operator. Compared against the
  // LLC size: if the working set fits in cache, the reported GB/s describe the
  // cache and not the memory system, and the reader has to be able to see it.
  double working_set_bytes = 0.0;

  void compute_stats();
  std::map<std::string, double> stats_map() const;
};

// Turns a YAML matrix stanza into a MatrixBundle.
class MatrixSource {
 public:
  virtual ~MatrixSource() = default;
  virtual MatrixBundle load(const std::string& id,
                            const std::map<std::string, std::string>& params) = 0;
};

using MatrixSourceRegistry = Registry<MatrixSource>;

// Process-wide cache keyed by source + params. A matrix used by 12 points of a
// sweep is read from disk once.
const MatrixBundle& load_matrix_cached(const std::string& id, const std::string& source,
                                       const std::map<std::string, std::string>& params);

// Must be called before Kokkos::finalize(): the cache holds Kokkos::Views, and
// a View destroyed after finalize aborts the program. A function-local static
// would be destroyed at process exit, which is too late -- hence the explicit
// accessor.
void clear_matrix_cache();

}  // namespace slako