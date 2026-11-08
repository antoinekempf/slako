// SPDX-License-Identifier: CeCILL-B
#include <algorithm>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/io/MatrixBundle.hpp>
#include <slako/io/Permutation.hpp>

namespace {

// Path graph 0-1-...-(n-1) as a symmetric matrix with a diagonal, vertices
// renamed by `label`: vertex v of the path is row label[v]. Bandwidth 1 in the
// path order, large under a scrambled labelling.
slako::MatrixBundle::host_crs_t path_matrix(const std::vector<int>& label) {
  const int n = static_cast<int>(label.size());
  std::vector<std::vector<int>> adj(n);
  for (int v = 0; v < n; ++v) {
    adj[label[v]].push_back(label[v]);
    if (v > 0) adj[label[v]].push_back(label[v - 1]);
    if (v + 1 < n) adj[label[v]].push_back(label[v + 1]);
  }
  std::size_t nnz = 0;
  for (auto& r : adj) {
    std::sort(r.begin(), r.end());
    nnz += r.size();
  }
  using crs_t = slako::MatrixBundle::host_crs_t;
  typename crs_t::row_map_type::non_const_type rm("rm", n + 1);
  typename crs_t::index_type::non_const_type en("en", nnz);
  typename crs_t::values_type::non_const_type va("va", nnz);
  std::size_t k = 0;
  for (int i = 0; i < n; ++i) {
    rm(i) = k;
    for (int j : adj[i]) {
      en(k) = j;
      va(k) = 1.0 + 10.0 * i + j;  // distinguishes every entry
      ++k;
    }
  }
  rm(n) = k;
  return crs_t("path", n, n, nnz, va, rm, en);
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // --- permute_symmetric: B(p[i], p[j]) = A(i, j), rows sorted -----------
    std::vector<int> id(6);
    for (int i = 0; i < 6; ++i) id[i] = i;
    const auto A = path_matrix(id);
    slako::perm_t p("p", 6);
    const int rev[6] = {5, 4, 3, 2, 1, 0};
    for (int i = 0; i < 6; ++i) p(i) = rev[i];
    const auto B = slako::permute_symmetric(A, p);
    assert(B.nnz() == A.nnz());
    for (int i = 0; i < 6; ++i)
      for (auto k = A.graph.row_map(i); k < A.graph.row_map(i + 1); ++k) {
        const int ni = p(i), nj = p(A.graph.entries(k));
        bool found = false;
        for (auto l = B.graph.row_map(ni); l < B.graph.row_map(ni + 1); ++l)
          if (B.graph.entries(l) == nj) {
            assert(B.values(l) == A.values(k));
            found = true;
          }
        assert(found);
      }
    for (int r = 0; r < 6; ++r)
      for (auto l = B.graph.row_map(r) + 1; l < B.graph.row_map(r + 1); ++l)
        assert(B.graph.entries(l - 1) < B.graph.entries(l));  // sorted

    // Not a permutation: refused, not silently accepted.
    slako::perm_t bad("bad", 6);
    for (int i = 0; i < 6; ++i) bad(i) = 0;
    bool threw = false;
    try {
      slako::permute_symmetric(A, bad);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);

    // --- RCM recovers the path ordering ------------------------------------
    // A scrambled labelling of a path has a large bandwidth; RCM on it must
    // bring it back to 1, the optimum for a path.
    const std::vector<int> scrambled = {7, 2, 9, 4, 0, 6, 1, 8, 3, 5};
    const auto S = path_matrix(scrambled);
    assert(slako::profile_bandwidth(S) > 3);
    const auto perm = slako::rcm_permutation(S);
    const auto R = slako::permute_symmetric(S, perm);
    assert(slako::profile_bandwidth(R) == 1);

    // --- shuffled_cell_permutation -----------------------------------------
    const auto sp = slako::shuffled_cell_permutation(5, 3, 42);
    assert(sp.extent(0) == 15);
    std::vector<int> hit(15, 0);
    for (int i = 0; i < 15; ++i) hit[sp(i)]++;
    for (int h : hit) assert(h == 1);  // a permutation
    for (int c = 0; c < 5; ++c)        // cells move as blocks
      for (int a = 1; a < 3; ++a) assert(sp(c * 3 + a) == sp(c * 3) + a);
    const auto sp2 = slako::shuffled_cell_permutation(5, 3, 42);
    for (int i = 0; i < 15; ++i) assert(sp(i) == sp2(i));  // same seed, same result

    // --- block-level RCM moves blocks whole -------------------------------
    // dg_shuffled Q1: 8 DOFs per cell. With block_size 8 the permutation must
    // send each aligned group of 8 rows to an aligned group of 8, in order.
    {
      const std::map<std::string, std::string> bparams = {
          {"nx", "5"}, {"ny", "5"}, {"nz", "5"}, {"p", "1"}, {"seed", "9"}};
      const auto& bm = slako::load_matrix_cached("blk", "dg_shuffled", bparams);
      for (int b : {8, 4, 2}) {
        const auto bp = slako::rcm_permutation(bm.A, b);
        assert(bp.extent(0) == static_cast<std::size_t>(bm.rows));
        for (int I = 0; I < bm.rows / b; ++I) {
          assert(bp(I * b) % b == 0);  // lands on a block boundary
          for (int k = 1; k < b; ++k) assert(bp(I * b + k) == bp(I * b) + k);
        }
        // Still a valid permutation (permute_symmetric throws otherwise).
        const auto pm = slako::permute_symmetric(bm.A, bp);
        assert(pm.nnz() == bm.A.nnz());
      }
      bool threw = false;
      try {
        slako::rcm_permutation(bm.A, 7);  // 7 does not divide 1000
      } catch (const std::runtime_error&) {
        threw = true;
      }
      assert(threw);
    }

    // --- dg_shuffled keeps the structure, loses the locality --------------
    const std::map<std::string, std::string> params = {
        {"nx", "6"}, {"ny", "6"}, {"nz", "6"}, {"p", "1"}, {"seed", "7"}};
    const auto& nat = slako::load_matrix_cached("n", "dg_structured", params);
    const auto& shuf = slako::load_matrix_cached("s", "dg_shuffled", params);
    assert(shuf.rows == nat.rows && shuf.nnz == nat.nnz);
    assert(shuf.nnz_per_row_min == nat.nnz_per_row_min);
    assert(shuf.nnz_per_row_max == nat.nnz_per_row_max);
    assert(shuf.profile_bandwidth > nat.profile_bandwidth);

    // RCM must win back most of what the shuffle destroyed.
    const auto rp = slako::rcm_permutation(shuf.A);
    const auto rs = slako::permute_symmetric(shuf.A, rp);
    assert(slako::profile_bandwidth(rs) < shuf.profile_bandwidth);
  }
  slako::clear_matrix_cache();
  std::cout << "permutation: ok\n";
  return 0;
}
