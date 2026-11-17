// SPDX-License-Identifier: CeCILL-B
// The `num_vectors` and `vector_layout` axes (SpMM): every point must give, in
// column 0, the result of the single-vector reference, and cost what the model
// says.
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Runner.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

using slako::Arith;
using slako::Format;
using slako::IndexType;
using slako::Reorder;
using slako::VectorLayout;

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
    // Same banded matrix as test_arith_index: partly filled blocks, ragged
    // edges.
    const char* path = "tiny_spmm.mtx";
    int nnz = 0;
    for (int i = 0; i < 16; ++i)
      for (int j = 0; j < 16; ++j)
        if (std::abs(i - j) <= 5) ++nnz;
    {
      std::ofstream f(path);
      f.precision(17);
      f << "%%MatrixMarket matrix coordinate real general\n16 16 " << nnz << "\n";
      for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
          if (std::abs(i - j) <= 5)
            f << i + 1 << ' ' << j + 1 << ' '
              << 1.0 / (1.0 + i + 2.0 * j) + 0.1 * (i == j) << "\n";
    }
    const auto& m = slako::load_matrix_cached("band", "matrix_market", {{"path", path}});

    slako::RunContext base;
    base.matrix = &m;
    const auto ref = run_point("spmv", base);
    const auto ref_y = ref->result();
    const auto ref_cost = ref->cost();

    // The three kernels that do SpMM, each on the formats it knows.
    struct Shape {
      const char* kernel;
      Format format;
      int bs;
      int sell_c;
      int sell_sigma;
    };
    const Shape shapes[] = {
        {"spmv", Format::Csr, 1, 8, 1},       {"spmv", Format::Bsr, 4, 8, 1},
        {"spmv", Format::Bsr, 2, 8, 1},       {"spmv_simd", Format::Csr, 1, 8, 1},
        {"spmv_sell", Format::Sell, 1, 4, 1}, {"spmv_sell", Format::Sell, 1, 8, 16},
    };

    for (const int nv : {1, 2, 3, 5}) {
      for (const auto layout : {VectorLayout::Left, VectorLayout::Right}) {
        for (const auto reorder : {Reorder::Natural, Reorder::Rcm}) {
          for (const Shape& s : shapes) {
            for (const auto arith : {Arith::Fp64, Arith::Fp32}) {
              slako::RunContext ctx = base;
              ctx.num_vectors = nv;
              ctx.vector_layout = layout;
              ctx.reorder = reorder;
              ctx.format = s.format;
              ctx.block_size = s.bs;
              ctx.sell_c = s.sell_c;
              ctx.sell_sigma = s.sell_sigma;
              ctx.arith = arith;
              ctx.index_type =
                  nv % 2 ? IndexType::Int32 : IndexType::Int64;  // both, over the sweep

              // result() also checks every other column against the same
              // kernel's single-vector path and throws on a mismatch: reaching
              // the comparison means the columns are right.
              const auto k = run_point(s.kernel, ctx);
              const auto v = slako::compare(k->result(), ref_y);
              assert(v.performed);
              assert(v.rel_2norm < (arith == Arith::Fp64 ? 1e-12 : 1e-5));

              // The record says what ran.
              const auto meta = k->metadata();
              assert(meta.at("num_vectors") == std::to_string(nv));
              assert(meta.at("vector_layout") == slako::to_string(layout));
            }
          }
        }
      }
    }

    // Cost model: the matrix is read once, x and y once per vector -- for every
    // kernel, since each really does one pass.
    for (const Shape& s : shapes) {
      slako::RunContext one = base;
      one.format = s.format;
      one.block_size = s.bs;
      one.sell_c = s.sell_c;
      one.sell_sigma = s.sell_sigma;
      const auto c1 = run_point(s.kernel, one)->cost();
      slako::RunContext many = one;
      many.num_vectors = 4;
      const auto c4 = run_point(s.kernel, many)->cost();
      assert(c4.flops == 4 * c1.flops);
      const double sv = 8;
      // bytes_min grows by exactly the vector terms of 3 more vectors.
      assert(std::abs((c4.bytes_min - c1.bytes_min) - 3 * (m.rows + m.cols) * sv) < 1e-9);
      assert(c4.bytes_max >= c4.bytes_min);
      // Per vector, SpMM moves less than 4 separate SpMVs: that is its point.
      assert(c4.bytes_min < 4 * c1.bytes_min);
    }
    assert(ref_cost.flops == 2.0 * m.nnz);

    // Bounds of the hand-rolled kernels, refused clearly rather than overrun.
    {
      slako::RunContext ctx = base;
      ctx.num_vectors = slako::kSimdMaxVectors + 1;
      assert(throws("spmv_simd", ctx));
      ctx.num_vectors = slako::kSimdMaxVectors;
      assert(!throws("spmv_simd", ctx));

      slako::RunContext sell = base;
      sell.format = Format::Sell;
      sell.sell_c = 64;
      sell.num_vectors = slako::kSellMaxAccumulators / 64 + 1;  // one too many
      assert(throws("spmv_sell", sell));
      sell.num_vectors = slako::kSellMaxAccumulators / 64;  // exactly the bound
      assert(!throws("spmv_sell", sell));
    }
    for (const char* kernel : {"spmv", "spmv_simd", "spmv_sell"}) {
      slako::RunContext ctx = base;
      ctx.num_vectors = 0;
      if (std::string(kernel) == "spmv_sell") ctx.format = Format::Sell;
      assert(throws(kernel, ctx));
    }

    // YAML: both axes parse, validate and reach the context.
    const std::string yaml = std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                             path + R"(}}]
kernels: [spmv]
axes: {num_vectors: [1, 4], vector_layout: [left, right]}
constraints:
  - when: {num_vectors: "1"}
    require: {vector_layout: left}
verify: {enabled: true, reference: {num_vectors: "1", vector_layout: left}}
)";
    const auto spec = slako::ExperimentSpec::from_string(yaml);
    spec.validate();
    const auto sweep = slako::expand(spec);
    assert(sweep.size() == 3);  // (1,left) (4,left) (4,right): (1,right) pruned
    bool saw = false;
    for (const auto& rs : sweep) {
      const auto ctx = slako::build_context(spec, rs);
      if (ctx.num_vectors == 4 && ctx.vector_layout == VectorLayout::Right) saw = true;
    }
    assert(saw);

    // A bad value is a typo, rejected before anything runs.
    for (const char* axes :
         {"{num_vectors: [0]}", "{num_vectors: [two]}", "{vector_layout: [diagonal]}"}) {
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
  std::cout << "spmm: ok\n";
  return 0;
}
