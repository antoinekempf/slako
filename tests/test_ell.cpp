// SPDX-License-Identifier: CeCILL-B
// format=ell: ELLPACK through KokkosKernels' single-slice SellMatrix and its SpMV.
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
    // Ragged rows, two of them empty: the padding (-1 indices, zero values) has to
    // be inert, including on a row that is nothing but padding.
    const char* path = "tiny_ell.mtx";
    int longest = 0;
    {
      std::ofstream f(path);
      f.precision(17);
      std::vector<std::string> lines;
      for (int i = 0; i < 10; ++i) {
        if (i == 3 || i == 7) continue;
        int len = 0;
        for (int j = 0; j < 10; ++j)
          if (std::abs(i - j) <= (i % 4) + 1) {
            lines.push_back(std::to_string(i + 1) + " " + std::to_string(j + 1) + " " +
                            std::to_string(1.0 / (1.0 + i + 2.0 * j)));
            ++len;
          }
        longest = std::max(longest, len);
      }
      f << "%%MatrixMarket matrix coordinate real general\n10 10 " << lines.size()
        << "\n";
      for (const auto& l : lines) f << l << "\n";
    }
    const auto& small =
        slako::load_matrix_cached("ragged", "matrix_market", {{"path", path}});
    const auto& fem =
        slako::load_matrix_cached("fem", "fem_unstructured",
                                  {{"n", "500"}, {"seed", "4"}, {"numbering", "random"}});

    // --- layout -------------------------------------------------------------
    {
      const auto op = slako::Operator::build(small, Format::Ell, 1);
      assert(op.ell_width() == longest);
      assert(op.stored_values() == 10.0 * longest);  // every row padded to the longest
      assert(op.fill_ratio() == 10.0 * longest / small.nnz);
      assert(op.fill_ratio() > 1.0);
      assert(op.ell().num_slices == 1);  // KokkosKernels' SellMatrix: one slice
      assert(op.num_rows() == 10 && op.num_cols() == 10);
    }

    // --- results ------------------------------------------------------------
    for (const auto* mat : {&small, &fem}) {
      slako::RunContext base;
      base.matrix = mat;
      const auto ref_y = run_point("spmv", base)->result();

      for (const auto arith : {Arith::Fp64, Arith::Fp32}) {
        for (const auto index : {IndexType::Int32, IndexType::Int64}) {
          for (const auto reorder :
               {Reorder::Natural, Reorder::Rcm, Reorder::Random, Reorder::Degree}) {
            slako::RunContext ctx = base;
            ctx.format = Format::Ell;
            ctx.arith = arith;
            ctx.index_type = index;
            ctx.reorder = reorder;
            const auto k = run_point("spmv", ctx);
            const auto v = slako::compare(k->result(), ref_y);
            assert(v.performed);
            assert(v.rel_2norm < (arith == Arith::Fp64 ? 1e-12 : 1e-5));
            const auto meta = k->metadata();
            assert(meta.count("ell_width") == 1);
            assert(std::stod(meta.at("fill_ratio")) >= 1.0);
          }
        }
      }
    }

    // --- cost model ---------------------------------------------------------
    {
      slako::RunContext ctx;
      ctx.matrix = &fem;
      ctx.format = Format::Ell;
      const auto op = slako::Operator::build(fem, Format::Ell, 1);
      const auto c = run_point("spmv", ctx)->cost();
      const double stored = op.stored_values();
      const double expected = stored * (8 + 4) + 2 * 4 + (fem.rows + fem.cols) * 8.0;
      assert(std::abs(c.bytes_min - expected) < 1e-9);
      assert(c.flops == 2.0 * fem.nnz);  // useful work, padding not counted
      assert(c.bytes_max >= c.bytes_min);
    }

    // --- what is refused ----------------------------------------------------
    {
      slako::RunContext ell;
      ell.matrix = &small;
      ell.format = Format::Ell;
      assert(!throws("spmv", ell));
      slako::RunContext many = ell;
      many.num_vectors = 2;  // the SellMatrix SpMV is rank-1 only
      assert(throws("spmv", many));
      slako::RunContext algo = ell;
      algo.algo = slako::SpmvAlgo::Native;  // it has no algorithm choice
      assert(throws("spmv", algo));
      slako::RunContext blocked = ell;
      blocked.block_size = 2;
      assert(throws("spmv", blocked));
      // Not the format of the hand-rolled kernels.
      assert(throws("spmv_sell", ell));
      assert(throws("spmv_simd", ell));
    }

    // --- experiment file ----------------------------------------------------
    {
      const std::string yaml = std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                               path + R"(}}]
kernels: [spmv]
axes: {format: [csr, ell]}
verify: {enabled: true, reference: {format: csr}}
)";
      const auto spec = slako::ExperimentSpec::from_string(yaml);
      spec.validate();
      const auto sweep = slako::expand(spec);
      assert(sweep.size() == 2);
      std::vector<slako::RunRecord> recs;
      slako::Runner runner(spec, [&](const slako::RunRecord& r) { recs.push_back(r); });
      runner.on_begin = nullptr;
      runner.run(sweep);
      assert(recs.size() == 2);
      for (const auto& r : recs) assert(r.ok && r.verification.passed);
    }
  }
  slako::clear_matrix_cache();
  std::cout << "ell: ok\n";
  return 0;
}
