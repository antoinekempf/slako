// SPDX-License-Identifier: CeCILL-B
// format=bell: block ELLPACK and its two kernels.
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

using slako::Arith;
using slako::Format;
using slako::IndexType;
using slako::Reorder;

std::unique_ptr<slako::Kernel> run_point(const char* name, const slako::RunContext& ctx) {
  auto k = slako::KernelRegistry::instance().create(name);
  k->setup(ctx);
  k->run();
  Kokkos::fence();
  return k;
}

bool throws(const char* kernel, const slako::RunContext& ctx) {
  auto k = slako::KernelRegistry::instance().create(kernel);
  try {
    k->setup(ctx);
  } catch (...) {
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // Blocks of 4 (P1), 8 (Q1) and 10 (P2) on grids whose boundary cells have fewer
    // neighbours, so there is padding; and blocks at random columns, whose block rows
    // have very different lengths and whose values are all different.
    struct Case {
      const slako::MatrixBundle* m;
      int b;
    };
    const Case cases[] = {
        {&slako::load_matrix_cached(
             "p1", "dg_structured",
             {{"nx", "5"}, {"ny", "4"}, {"nz", "3"}, {"p", "1"}, {"basis", "pk"}}),
         4},
        {&slako::load_matrix_cached("q1", "dg_structured",
                                    {{"nx", "5"}, {"ny", "4"}, {"nz", "3"}, {"p", "1"}}),
         8},
        {&slako::load_matrix_cached(
             "p2", "dg_structured",
             {{"nx", "4"}, {"ny", "3"}, {"nz", "3"}, {"p", "2"}, {"basis", "pk"}}),
         10},
        {&slako::load_matrix_cached("rnd4", "block_random",
                                    {{"nb", "150"}, {"b", "4"}, {"k", "3"}}),
         4},
        {&slako::load_matrix_cached("rnd3", "block_random",
                                    {{"nb", "150"}, {"b", "3"}, {"k", "3"}}),
         3},  // no compile-time instantiation
        // Not aligned with the blocks of the matrix: blocks partly filled.
        {&slako::load_matrix_cached("rnd6", "block_random",
                                    {{"nb", "80"}, {"b", "6"}, {"k", "2"}}),
         4},
    };

    for (const Case& c : cases) {
      slako::RunContext base;
      base.matrix = c.m;
      const auto ref_y = run_point("spmv", base)->result();

      for (const auto arith : {Arith::Fp64, Arith::Fp32, Arith::Mixed})
        for (const auto index : {IndexType::Int32, IndexType::Int64})
          for (const auto reorder : {Reorder::Natural, Reorder::Random})
            for (const int team : {0, 1, 7, 16}) {
              slako::RunContext ctx = base;
              ctx.format = Format::Bell;
              ctx.block_size = c.b;
              ctx.arith = arith;
              ctx.index_type = index;
              ctx.reorder = reorder;
              const char* name = team ? "spmv_bell_team" : "spmv_bell";
              if (team) ctx.options = {{"team_cells", std::to_string(team)}};
              const auto k = run_point(name, ctx);
              const auto v = slako::compare(k->result(), ref_y);
              assert(v.performed);
              assert(v.rel_2norm < (arith == Arith::Fp64 ? 1e-12 : 1e-5));
              const auto meta = k->metadata();
              assert(meta.at("bell_variant") == (team ? "team" : "flat"));
              assert(meta.at("team_cells") == std::to_string(team));
              assert(meta.at("block_unrolled") == (c.b == 3 ? "no" : "yes"));
            }
    }

    // --- storage and cost ---------------------------------------------------
    {
      const auto& m = *cases[0].m;  // 60 cells, 7 blocks at most, b = 4
      const auto op = slako::Operator::build(m, Format::Bell, 4);
      // 3 cells in z: an interior cell exists, so the longest block row has 7 blocks.
      assert(op.bell().width == 7 && op.bell().num_block_rows == 60);
      assert(op.stored_values() == 60.0 * 7 * 16);
      assert(op.fill_ratio() > 1.0);
      const auto cost = op.spmv_cost(m);
      const double expected = op.stored_values() * 8 + 60.0 * 7 * 4 + 2 * 240.0 * 8;
      assert(std::abs(cost.bytes_min - expected) < 1e-9);
      assert(cost.flops == 2.0 * m.nnz);  // useful work, padding not counted
      assert(cost.bytes_max >= cost.bytes_min);
    }

    // --- what is refused ----------------------------------------------------
    {
      slako::RunContext ok;
      ok.matrix = cases[0].m;
      ok.format = Format::Bell;
      ok.block_size = 4;
      assert(!throws("spmv_bell", ok) && !throws("spmv_bell_team", ok));
      assert(throws("spmv", ok));  // KokkosKernels has no such format
      slako::RunContext bad = ok;
      bad.block_size = 7;  // does not divide 240 rows
      assert(throws("spmv_bell", bad));
      bad = ok;
      bad.num_vectors = 2;
      assert(throws("spmv_bell", bad));
      bad = ok;
      bad.format = Format::Bsr;
      assert(throws("spmv_bell", bad));
      bad = ok;
      bad.options = {{"team_cells", "0"}};
      assert(throws("spmv_bell_team", bad));
      assert(throws("spmv_bell", bad));          // not a param of the flat kernel
      bad.options = {{"team_cells", "100000"}};  // more scratch than there is
      assert(throws("spmv_bell_team", bad));
    }
  }
  slako::clear_matrix_cache();
  std::cout << "bell: ok\n";
  return 0;
}
