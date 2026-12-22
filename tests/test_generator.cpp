// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace {

// Shared expectations for a structured DG operator on an nx*ny*nz grid with
// n_basis = (p+1)^3 DOFs per cell and face-only coupling:
//
//   rows              n_cells * n_basis
//   nnz_per_row_min   (1 + 3) * n_basis     corner cell, 3 face neighbours
//   nnz_per_row_max   (1 + 6) * n_basis     interior cell, 6 face neighbours
//   profile bandwidth nx*ny*n_basis + n_basis - 1
//                     furthest neighbour is nx*ny cells away, plus the offset
//                     within the block
//
// Checking these across three polynomial orders is what makes the (p+1)^3
// generalisation trustworthy rather than tuned to one case.
void check(const char* id, int nx, int ny, int nz, int p, const char* basis = "qk") {
  const int nb = std::string(basis) == "pk" ? (p + 1) * (p + 2) * (p + 3) / 6
                                            : (p + 1) * (p + 1) * (p + 1);
  const auto& b = slako::load_matrix_cached(id, "dg_structured",
                                            {{"nx", std::to_string(nx)},
                                             {"ny", std::to_string(ny)},
                                             {"nz", std::to_string(nz)},
                                             {"p", std::to_string(p)},
                                             {"basis", basis}});

  const long n_cells = static_cast<long>(nx) * ny * nz;
  assert(b.rows == n_cells * nb);
  assert(b.cols == b.rows);
  assert(b.nnz_per_row_min == 4 * nb);
  assert(b.nnz_per_row_max == 7 * nb);
  assert(b.profile_bandwidth == nx * ny * nb + nb - 1);

  // Every row holds a whole number of dense blocks.
  assert(b.nnz % nb == 0);
  assert(std::abs(b.nnz_per_row_mean - static_cast<double>(b.nnz) / b.rows) < 1e-9);
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // Q1 on 10x10x10: the exact configuration of the exported small_q1
    // operator. Reproducing its statistics is what licenses replacing the
    // MatrixMarket file with a generated matrix.
    check("gen_q1", 10, 10, 10, 1);
    // Full-degree bases: 4 DOFs per cell for P1, 10 for P2.
    check("gen_pk1", 10, 9, 8, 1, "pk");
    check("gen_pk2", 6, 5, 4, 2, "pk");
    const auto& q1 =
        slako::load_matrix_cached("gen_q1", "dg_structured",
                                  {{"nx", "10"}, {"ny", "10"}, {"nz", "10"}, {"p", "1"}});
    assert(q1.rows == 8000);
    assert(q1.nnz == 409600);
    assert(std::abs(q1.nnz_per_row_mean - 51.2) < 1e-9);
    assert(q1.nnz_per_row_min == 32 && q1.nnz_per_row_max == 56);
    assert(q1.profile_bandwidth == 807);

    // Q2: 27 DOFs per cell. Note 27 is not a multiple of the AVX-512 double
    // width, unlike Q1's 8 -- the reason this order is interesting to measure.
    check("gen_q2", 4, 4, 4, 2);

    // Q3: 64 DOFs per cell. Grid kept small because nnz grows as n_basis^2.
    check("gen_q3", 3, 3, 3, 3);
    const auto& q3 = slako::load_matrix_cached(
        "gen_q3", "dg_structured", {{"nx", "3"}, {"ny", "3"}, {"nz", "3"}, {"p", "3"}});
    assert(q3.rows == 27 * 64);

    // A non-cubic grid: guards the index arithmetic, which a cubic grid would
    // let pass even if nx, ny and nz were swapped.
    // Preconditions: nx, ny, nz >= 3, so that at least one interior cell exists
    // (6 face neighbours) and at least one corner cell (3).
    check("gen_flat", 5, 4, 3, 1);
  }
  slako::clear_matrix_cache();
  std::cout << "generator: ok\n";
  return 0;
}