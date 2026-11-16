// SPDX-License-Identifier: CeCILL-B
// The `random` and `degree` orderings: valid permutations of the graph of
// blocks, reproducible, and invisible to the result (y comes back in the
// natural numbering).
#include <cassert>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/io/Permutation.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

slako::result_view_t run_one(const char* kernel, const slako::MatrixBundle& m,
                             slako::Reorder reorder, slako::Format fmt, int bs,
                             std::map<std::string, std::string>* md = nullptr,
                             std::uint64_t seed = 20260825) {
  slako::RunContext ctx;
  ctx.matrix = &m;
  ctx.reorder = reorder;
  ctx.format = fmt;
  ctx.block_size = bs;
  ctx.seed = seed;
  auto k = slako::KernelRegistry::instance().create(kernel);
  k->setup(ctx);
  k->run();
  Kokkos::fence();
  if (md) *md = k->metadata();
  slako::result_view_t out(Kokkos::view_alloc("out", Kokkos::WithoutInitializing),
                           k->result().size());
  Kokkos::deep_copy(out, k->result());
  return out;
}

bool same(const slako::perm_t& a, const slako::perm_t& b) {
  if (a.extent(0) != b.extent(0)) return false;
  for (std::size_t i = 0; i < a.extent(0); ++i)
    if (a(i) != b(i)) return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // Irregular rows (the degree is not constant) and an arbitrary numbering.
    const auto& fem = slako::load_matrix_cached(
        "f", "fem_unstructured", {{"n", "1200"}, {"seed", "5"}, {"numbering", "random"}});
    const auto& A = fem.A;
    const int n = A.numRows();

    // random: a valid permutation (permute_symmetric rejects anything else),
    // the same for the same seed, different for another, and not the identity.
    const auto r1 = slako::random_permutation(A, 1, 7);
    const auto r2 = slako::random_permutation(A, 1, 7);
    const auto r3 = slako::random_permutation(A, 1, 8);
    slako::permute_symmetric(A, r1);
    assert(same(r1, r2));
    assert(!same(r1, r3));
    int moved = 0;
    for (int i = 0; i < n; ++i) moved += r1(i) != i;
    assert(moved > n / 2);
    // Pinned values: the permutation must not depend on the standard library
    // (only the raw output of std::mt19937_64, which the standard specifies,
    // is used). If this fails, `random` is no longer reproducible across
    // machines. 8 rows: the DG-Q1 operator of a single cell.
    {
      const auto& cell = slako::load_matrix_cached(
          "cell", "dg_structured", {{"nx", "1"}, {"ny", "1"}, {"nz", "1"}, {"p", "1"}});
      const int expect_1[] = {4, 6, 3, 5, 1, 7, 2, 0};
      const int expect_default[] = {3, 2, 4, 5, 6, 1, 7, 0};
      const auto p1 = slako::random_permutation(cell.A, 1, 1);
      const auto pd = slako::random_permutation(cell.A, 1, 20260825);
      assert(p1.extent(0) == 8 && pd.extent(0) == 8);
      for (int i = 0; i < 8; ++i) {
        assert(p1(i) == expect_1[i]);
        assert(pd(i) == expect_default[i]);
      }
    }

    // degree: after P A P^T, row lengths never decrease -- for rows, and for
    // block rows of the graph of blocks.
    {
      const auto B = slako::permute_symmetric(A, slako::degree_permutation(A, 1));
      for (int i = 0; i + 1 < n; ++i)
        assert(B.graph.row_map(i + 1) - B.graph.row_map(i) <=
               B.graph.row_map(i + 2) - B.graph.row_map(i + 1));
    }
    // ... and it is stable: on a constant-degree graph nothing moves.
    {
      const auto& dg = slako::load_matrix_cached(
          "dg", "dg_structured", {{"nx", "1"}, {"ny", "1"}, {"nz", "1"}, {"p", "1"}});
      const auto p = slako::degree_permutation(dg.A, 1);
      for (std::size_t i = 0; i < p.extent(0); ++i) assert(p(i) == static_cast<int>(i));
    }

    // A block size that does not divide the row count is refused clearly.
    for (int bad : {7, 0}) {
      bool threw = false;
      try {
        slako::random_permutation(A, bad, 1);
      } catch (...) {
        threw = true;
      }
      assert(threw);
      threw = false;
      try {
        slako::degree_permutation(A, bad);
      } catch (...) {
        threw = true;
      }
      assert(threw);
    }

    // Both orderings, both kernels: same y as natural.
    for (const auto reorder : {slako::Reorder::Random, slako::Reorder::Degree}) {
      for (const char* kernel : {"spmv", "spmv_simd"}) {
        std::map<std::string, std::string> md;
        const auto y_nat =
            run_one(kernel, fem, slako::Reorder::Natural, slako::Format::Csr, 1);
        const auto y = run_one(kernel, fem, reorder, slako::Format::Csr, 1, &md);
        const auto v = slako::compare(y, y_nat);
        assert(v.performed && v.rel_2norm < 1e-12);
        assert(md.count("reorder_time_s") == 1);
        assert(md.count("profile_bandwidth_reordered") == 1);
        // The seed is reported for the one ordering that uses it.
        assert((md.count("reorder_seed") == 1) == (reorder == slako::Reorder::Random));
      }
    }

    // The seed reaches the ordering: the record carries it, and it changes the
    // permutation (a different bandwidth with overwhelming probability).
    {
      std::map<std::string, std::string> a, b;
      run_one("spmv", fem, slako::Reorder::Random, slako::Format::Csr, 1, &a, 1);
      run_one("spmv", fem, slako::Reorder::Random, slako::Format::Csr, 1, &b, 2);
      assert(a.at("reorder_seed") == "1" && b.at("reorder_seed") == "2");
      assert(a.at("profile_bandwidth_reordered") != b.at("profile_bandwidth_reordered"));
    }

    // BSR: blocks move whole, so y is unchanged and so is the fill ratio.
    const auto& dg = slako::load_matrix_cached(
        "dgb", "dg_structured", {{"nx", "5"}, {"ny", "5"}, {"nz", "5"}, {"p", "1"}});
    for (const auto reorder : {slako::Reorder::Random, slako::Reorder::Degree}) {
      for (int bs : {8, 2}) {
        std::map<std::string, std::string> md_nat, md;
        const auto y_nat =
            run_one("spmv", dg, slako::Reorder::Natural, slako::Format::Bsr, bs, &md_nat);
        const auto y = run_one("spmv", dg, reorder, slako::Format::Bsr, bs, &md);
        const auto v = slako::compare(y, y_nat);
        assert(v.performed && v.rel_2norm < 1e-12);
        assert(md.at("fill_ratio") == md_nat.at("fill_ratio"));
        assert(md.at("stored_values") == md_nat.at("stored_values"));
      }
    }
  }
  slako::clear_matrix_cache();
  std::cout << "reorder: ok\n";
  return 0;
}
