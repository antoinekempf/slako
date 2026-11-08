// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include <Kokkos_Core.hpp>
#include <slako/io/MatrixBundle.hpp>
#include <slako/io/Permutation.hpp>

namespace {

double entry(const slako::MatrixBundle::host_crs_t& A, int i, int j) {
  for (auto k = A.graph.row_map(i); k < A.graph.row_map(i + 1); ++k)
    if (A.graph.entries(k) == j) return A.values(k);
  return 0.0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    const std::map<std::string, std::string> params = {
        {"n", "2000"}, {"seed", "5"}, {"numbering", "random"}};
    const auto& m = slako::load_matrix_cached("f", "fem_unstructured", params);
    const auto& A = m.A;
    assert(m.rows == 2000 && m.cols == 2000);

    // Connectivity of a real tetrahedral mesh: a spread of node degrees,
    // about 15 neighbours on average (plus the diagonal), nothing like the
    // constant stencil of a structured grid.
    assert(m.nnz_per_row_mean > 10 && m.nnz_per_row_mean < 30);
    assert(m.nnz_per_row_max > m.nnz_per_row_min + 5);

    // Assembly correctness. The stiffness matrix of the Laplacian annihilates
    // constants (the pure-Neumann operator is singular), so every row sums to
    // zero; it is symmetric; its diagonal is positive.
    double worst_rowsum = 0, scale = 0;
    for (int i = 0; i < m.rows; ++i) {
      double sum = 0, diag = 0;
      for (auto k = A.graph.row_map(i); k < A.graph.row_map(i + 1); ++k) {
        sum += A.values(k);
        if (A.graph.entries(k) == i) diag = A.values(k);
        scale = std::max(scale, std::abs(A.values(k)));
      }
      assert(diag > 0);
      worst_rowsum = std::max(worst_rowsum, std::abs(sum));
    }
    assert(worst_rowsum < 1e-9 * scale);
    for (int i = 0; i < m.rows; i += 37)
      for (auto k = A.graph.row_map(i); k < A.graph.row_map(i + 1); ++k)
        assert(std::abs(A.values(k) - entry(A, A.graph.entries(k), i)) < 1e-12 * scale);

    // Deterministic from its parameters.
    const auto& again = slako::load_matrix_cached("f2", "fem_unstructured", params);
    assert(again.nnz == m.nnz && again.profile_bandwidth == m.profile_bandwidth);

    // Numbering is the only difference between the two orderings: same graph,
    // so same size and nnz, but a sweep order has a far smaller bandwidth than
    // the generation order, and RCM does better than either's worst case.
    auto lex_params = params;
    lex_params["numbering"] = "lexicographic";
    const auto& lex = slako::load_matrix_cached("l", "fem_unstructured", lex_params);
    assert(lex.rows == m.rows && lex.nnz == m.nnz);
    assert(lex.profile_bandwidth < m.profile_bandwidth);
    const auto rp = slako::rcm_permutation(m.A);
    assert(slako::profile_bandwidth(slako::permute_symmetric(m.A, rp)) <
           m.profile_bandwidth);

    // Bad parameters fail clearly.
    for (const auto& bad : std::vector<std::map<std::string, std::string>>{
             {{"seed", "1"}},                             // no n
             {{"n", "4"}},                                // too small
             {{"n", "100"}, {"numbering", "spiral"}}}) {  // unknown numbering
      bool threw = false;
      try {
        slako::load_matrix_cached("bad", "fem_unstructured", bad);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      assert(threw);
    }
  }
  slako::clear_matrix_cache();
  std::cout << "fem: ok\n";
  return 0;
}
