// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <fstream>
#include <iostream>

#include <Kokkos_Core.hpp>
#include <slako/io/MatrixBundle.hpp>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);

  // A 4x4 tridiagonal matrix written on the fly: the test depends on no data
  // file, so it runs on any machine.
  const char* path = "tiny_tridiag.mtx";
  {
    std::ofstream f(path);
    f << "%%MatrixMarket matrix coordinate real general\n4 4 10\n";
    for (int i = 1; i <= 4; ++i) {
      if (i > 1) f << i << ' ' << i - 1 << " -1.0\n";
      f << i << ' ' << i << " 2.0\n";
      if (i < 4) f << i << ' ' << i + 1 << " -1.0\n";
    }
  }

  const auto& b = slako::load_matrix_cached("tiny", "matrix_market", {{"path", path}});
  assert(b.rows == 4 && b.cols == 4 && b.nnz == 10);
  assert(b.nnz_per_row_max == 3 && b.nnz_per_row_min == 2);
  assert(b.profile_bandwidth == 1);  // tridiagonal

  // The cache must return the same instance, not re-read the file.
  const auto& again =
      slako::load_matrix_cached("tiny", "matrix_market", {{"path", path}});
  assert(&b == &again);

  // Before the ScopeGuard finalizes Kokkos: the cache holds Views.
  slako::clear_matrix_cache();

  std::cout << "matrix: ok\n";
  return 0;
}