// SPDX-License-Identifier: CeCILL-B
// SELL-C-sigma (format=sell, kernel spmv_sell): the stored layout, the result
// against the CSR reference for every (C, sigma, arith, index, reorder), the
// cost model, and what is refused.
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Runner.hpp>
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
    // Ragged rows, two of them empty, 10 rows: not a multiple of C = 4, 8 or 16,
    // so the last slice is partial.
    const char* path = "tiny_sell.mtx";
    {
      std::ofstream f(path);
      f.precision(17);
      std::vector<std::string> lines;
      for (int i = 0; i < 10; ++i) {
        if (i == 3 || i == 7) continue;  // empty rows
        for (int j = 0; j < 10; ++j)
          if (std::abs(i - j) <= (i % 4) + 1)
            lines.push_back(std::to_string(i + 1) + " " + std::to_string(j + 1) + " " +
                            std::to_string(1.0 / (1.0 + i + 2.0 * j)));
      }
      f << "%%MatrixMarket matrix coordinate real general\n10 10 " << lines.size()
        << "\n";
      for (const auto& l : lines) f << l << "\n";
    }
    const auto& small =
        slako::load_matrix_cached("ragged", "matrix_market", {{"path", path}});
    // Irregular and larger: 500 rows, node degrees from a few to dozens.
    const auto& fem =
        slako::load_matrix_cached("fem", "fem_unstructured",
                                  {{"n", "500"}, {"seed", "4"}, {"numbering", "random"}});

    // --- layout -------------------------------------------------------------
    {
      // C = 1: one row per slice, each as long as itself: no padding at all.
      const auto op1 = slako::Operator::build(small, Format::Sell, 1, Reorder::Natural, 1,
                                              slako::SellParams{1, 1});
      assert(op1.fill_ratio() == 1.0);
      assert(op1.stored_values() == small.nnz);
      assert(op1.sell().num_slices == 10 && op1.sell().row_of_slot.extent(0) == 0);

      // Larger C pads: never below 1, and the last slice is partial (10 rows,
      // C = 4 -> 3 slices of 4).
      const auto op4 = slako::Operator::build(small, Format::Sell, 1, Reorder::Natural, 1,
                                              slako::SellParams{4, 1});
      assert(op4.sell().num_slices == 3);
      assert(op4.fill_ratio() > 1.0);

      // sigma sorts by length inside windows: it can only reduce the padding,
      // and a window of the whole matrix is the best a sort can do.
      double previous = 1e30;
      for (int sigma : {1, 4, 16, 1000}) {
        const auto op = slako::Operator::build(fem, Format::Sell, 1, Reorder::Natural, 1,
                                               slako::SellParams{8, sigma});
        assert(op.fill_ratio() <= previous + 1e-12);
        previous = op.fill_ratio();
        assert((op.sell().row_of_slot.extent(0) > 0) == (sigma > 1));
      }
      const auto unsorted = slako::Operator::build(fem, Format::Sell, 1, Reorder::Natural,
                                                   1, slako::SellParams{8, 1});
      assert(previous < unsorted.fill_ratio());  // sorting really pays on this matrix
    }

    // --- results ------------------------------------------------------------
    for (const auto* mat : {&small, &fem}) {
      slako::RunContext base;
      base.matrix = mat;
      const auto ref = run_point("spmv", base);
      const auto ref_y = ref->result();

      for (const int c : {1, 2, 4, 8, 16, 64}) {
        for (const int sigma : {1, 4, 16, 1000}) {
          for (const auto arith : {Arith::Fp64, Arith::Fp32}) {
            for (const auto index : {IndexType::Int32, IndexType::Int64}) {
              slako::RunContext ctx = base;
              ctx.format = Format::Sell;
              ctx.sell_c = c;
              ctx.sell_sigma = sigma;
              ctx.arith = arith;
              ctx.index_type = index;
              const auto k = run_point("spmv_sell", ctx);
              const auto v = slako::compare(k->result(), ref_y);
              assert(v.performed);
              assert(v.rel_2norm < (arith == Arith::Fp64 ? 1e-12 : 1e-5));

              const auto meta = k->metadata();
              assert(meta.at("sell_c") == std::to_string(c));
              assert(meta.at("sell_sigma") == std::to_string(sigma));
              assert(std::stod(meta.at("fill_ratio")) >= 1.0);
            }
          }
        }
      }

      // A symmetric reordering composes with the format: SELL is built from the
      // reordered matrix and y still comes back in the natural numbering.
      for (const auto reorder : {Reorder::Rcm, Reorder::Random, Reorder::Degree}) {
        slako::RunContext ctx = base;
        ctx.format = Format::Sell;
        ctx.sell_c = 8;
        ctx.sell_sigma = 16;
        ctx.reorder = reorder;
        const auto v = slako::compare(run_point("spmv_sell", ctx)->result(), ref_y);
        assert(v.performed && v.rel_2norm < 1e-12);
      }
    }

    // --- cost model ---------------------------------------------------------
    for (const int sigma : {1, 16}) {
      slako::RunContext ctx;
      ctx.matrix = &fem;
      ctx.format = Format::Sell;
      ctx.sell_c = 8;
      ctx.sell_sigma = sigma;
      const auto op = slako::Operator::build(fem, Format::Sell, 1, Reorder::Natural, 1,
                                             slako::SellParams{8, sigma});
      const auto c = run_point("spmv_sell", ctx)->cost();
      const double stored = op.stored_values();
      const double slices = op.sell().num_slices;
      const double perm = sigma > 1 ? fem.rows * 4.0 : 0.0;
      const double expected =
          stored * (8 + 4) + (slices + 1) * 4 + perm + (fem.rows + fem.cols) * 8.0;
      assert(std::abs(c.bytes_min - expected) < 1e-9);
      assert(c.flops == 2.0 * fem.nnz);  // useful work, padding not counted
      assert(c.bytes_max >= c.bytes_min);
    }

    // --- what is refused ----------------------------------------------------
    {
      slako::RunContext sell;
      sell.matrix = &small;
      sell.format = Format::Sell;
      // KokkosKernels' spmv cannot run SELL: say so rather than treat it as BSR.
      assert(throws("spmv", sell));
      // spmv_sell runs nothing but SELL, one vector, block size 1.
      slako::RunContext csr = sell;
      csr.format = Format::Csr;
      assert(throws("spmv_sell", csr));
      slako::RunContext bsr = sell;
      bsr.format = Format::Bsr;
      bsr.block_size = 2;
      assert(throws("spmv_sell", bsr));
      slako::RunContext many = sell;
      many.num_vectors = 2;
      assert(throws("spmv_sell", many));
      slako::RunContext blocked = sell;
      blocked.block_size = 2;
      assert(throws("spmv_sell", blocked));
      // Out-of-range parameters.
      for (const auto& [c, sigma] :
           {std::pair{0, 1}, std::pair{65, 1}, std::pair{8, 0}}) {
        slako::RunContext bad = sell;
        bad.sell_c = c;
        bad.sell_sigma = sigma;
        assert(throws("spmv_sell", bad));
      }
    }

    // --- experiment file ----------------------------------------------------
    const std::string yaml = std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                             path + R"(}}]
kernels: [spmv, spmv_sell]
axes:
  format: [csr, sell]
  sell_c: [4, 8]
  sell_sigma: [1, 16]
constraints:
  # What only one kernel can run is pruned for the others, by naming the kernel.
  - when:    {kernel: spmv_sell}
    require: {format: sell}
  - when:    {format: sell}
    require: {kernel: spmv_sell}
  # CSR has no C or sigma: keep one copy of it.
  - when:    {format: csr}
    require: {sell_c: 8, sell_sigma: 1}
verify: {enabled: true, reference: {format: csr, sell_c: 8, sell_sigma: 1}}
)";
    const auto spec = slako::ExperimentSpec::from_string(yaml);
    spec.validate();
    const auto sweep = slako::expand(spec);
    // spmv: csr once; spmv_sell: 2 C x 2 sigma
    assert(sweep.size() == 5);
    int spmv_points = 0, sell_points = 0;
    for (const auto& rs : sweep) {
      const auto ctx = slako::build_context(spec, rs);
      if (rs.kernel == "spmv") {
        ++spmv_points;
        assert(ctx.format == Format::Csr);
      } else {
        ++sell_points;
        assert(ctx.format == Format::Sell);
        assert(ctx.sell_c == 4 || ctx.sell_c == 8);
      }
    }
    assert(spmv_points == 1 && sell_points == 4);

    for (const char* axes : {"{sell_c: [0]}", "{sell_sigma: [0]}", "{sell_c: [wide]}"}) {
      bool threw = false;
      try {
        slako::ExperimentSpec::from_string(std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: x}}]
kernels: [spmv]
axes: )") + axes + R"(
verify: {enabled: false}
)")
            .validate();
      } catch (...) {
        threw = true;
      }
      assert(threw);
    }
  }
  slako::clear_matrix_cache();
  std::cout << "sell: ok\n";
  return 0;
}
