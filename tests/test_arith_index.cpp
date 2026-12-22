// SPDX-License-Identifier: CeCILL-B
// The `arith` (fp64, fp32) and `index_type` (int32, int64) axes: every
// combination must produce the same operator as the fp64/int32 reference, up
// to the rounding the axis introduces, on every kernel and format.
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Runner.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/KernelUtil.hpp>

namespace {

using slako::Arith;
using slako::Format;
using slako::IndexType;
using slako::Reorder;

struct Point {
  Arith arith;
  IndexType index;
};

const Point kPoints[] = {
    {Arith::Fp64, IndexType::Int32},  {Arith::Fp64, IndexType::Int64},
    {Arith::Fp32, IndexType::Int32},  {Arith::Fp32, IndexType::Int64},
    {Arith::Mixed, IndexType::Int32}, {Arith::Mixed, IndexType::Int64}};

std::unique_ptr<slako::Kernel> run_point(const char* name, slako::RunContext ctx) {
  auto k = slako::KernelRegistry::instance().create(name);
  k->setup(ctx);
  k->run();
  Kokkos::fence();
  return k;
}

// A kernel that predates the axes: it ignores `arith` and `index_type` and says
// nothing about them. The runner must not let it write fp64 numbers under an
// fp32 label.
class IgnoresWidthsKernel final : public slako::Kernel {
 public:
  std::string name() const override { return "ignores_widths"; }
  void setup(const slako::RunContext&) override {}
  void run() override {}
  slako::Cost cost() const override { return {1.0, 1.0, 1.0}; }
};

SLAKO_REGISTER(slako::KernelRegistry, "ignores_widths", "test kernel",
               [] { return std::unique_ptr<slako::Kernel>(new IgnoresWidthsKernel()); })

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // 16x16, banded (|i-j| <= 5) with distinct values: blocks of 2 and 4 are
    // partly filled (fill_ratio > 1) and rows are ragged at the edges, so
    // neither the SIMD tail nor the BSR padding is skipped.
    const char* path = "tiny_arith_index.mtx";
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

    for (const char* kernel : {"spmv", "spmv_simd"}) {
      for (const auto& p : kPoints) {
        for (const auto reorder : {Reorder::Natural, Reorder::Rcm}) {
          struct Shape {
            Format format;
            int bs;
          };
          for (const Shape s :
               {Shape{Format::Csr, 1}, Shape{Format::Bsr, 4}, Shape{Format::Bsr, 2}}) {
            // spmv_simd is CSR only: it must refuse BSR, not mishandle it.
            if (std::string(kernel) == "spmv_simd" && s.format != Format::Csr) continue;
            // KokkosKernels' BSR cannot mix precisions on a GPU (see KernelUtil.hpp).
            if (slako::kOnGpu && p.arith == Arith::Mixed && s.format == Format::Bsr)
              continue;

            slako::RunContext ctx = base;
            ctx.arith = p.arith;
            ctx.index_type = p.index;
            ctx.format = s.format;
            ctx.block_size = s.bs;
            ctx.reorder = reorder;
            const auto k = run_point(kernel, ctx);

            const auto v = slako::compare(k->result(), ref_y);
            assert(v.performed);
            if (p.arith == Arith::Fp64) {
              assert(v.rel_2norm < 1e-12);
            } else {
              // Real fp32 arithmetic happened (not silently fp64) and stayed
              // within the rounding it is supposed to introduce.
              assert(v.rel_2norm > 1e-12);
              assert(v.rel_2norm < 1e-5);
            }

            // The record says what ran, not what was asked.
            const auto meta = k->metadata();
            assert(meta.at("arith") == slako::to_string(p.arith));
            assert(meta.at("index_type") == slako::to_string(p.index));
            if (std::string(kernel) == "spmv_simd") {
              // Which gather the point used: it changes what the timing means.
              // Native gather needs double vectors: fp64 and mixed have them.
              assert(meta.at("simd_gather") ==
                     (p.arith == Arith::Fp32 ? "emulated" : "native"));
              assert(std::stoi(meta.at("simd_width")) >= 1);
            }

            // Useful flops never depend on the widths.
            assert(k->cost().flops == ref_cost.flops);
          }
        }
      }
    }

    // The cost model follows the widths of the operator that actually ran.
    // CSR, exact: values + column indices + row offsets + y + x.
    for (const auto& p : kPoints) {
      slako::RunContext ctx = base;
      ctx.arith = p.arith;
      ctx.index_type = p.index;
      const auto c = run_point("spmv", ctx)->cost();
      // Matrix values and vectors can differ in width (mixed: 4 and 8 bytes).
      const double sa = p.arith == Arith::Fp64 ? 8 : 4;
      const double sv = p.arith == Arith::Fp32 ? 4 : 8;
      const double si = p.index == IndexType::Int64 ? 8 : 4;
      const double expected =
          m.nnz * (sa + si) + (m.rows + 1) * si + m.rows * sv + m.cols * sv;
      assert(std::abs(c.bytes_min - expected) < 1e-9);
      assert(c.bytes_max >= c.bytes_min);
    }
    {
      slako::RunContext a = base, b = base, c = base;
      a.arith = Arith::Fp32;
      b.index_type = IndexType::Int64;
      assert(run_point("spmv", a)->cost().bytes_min < ref_cost.bytes_min);
      // Mixed: less traffic than fp64 (the matrix values), more than fp32 (the vectors).
      slako::RunContext mixed = base;
      mixed.arith = Arith::Mixed;
      const double mixed_bytes = run_point("spmv", mixed)->cost().bytes_min;
      assert(mixed_bytes < ref_cost.bytes_min);
      assert(mixed_bytes > run_point("spmv", a)->cost().bytes_min);
      assert(run_point("spmv", b)->cost().bytes_min > ref_cost.bytes_min);
    }

    // spmv_simd still refuses what it does not support, at every width.
    for (const auto& p : kPoints) {
      slako::RunContext ctx = base;
      ctx.arith = p.arith;
      ctx.index_type = p.index;
      ctx.format = Format::Bsr;
      ctx.block_size = 2;
      auto bad = slako::KernelRegistry::instance().create("spmv_simd");
      bool threw = false;
      try {
        bad->setup(ctx);
      } catch (...) {
        threw = true;
      }
      assert(threw);
    }

    // YAML -> RunContext, and the fp32 tolerance.
    const std::string yaml = std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                             path + R"(}}]
kernels: [spmv]
axes: {arith: [fp64, fp32], index_type: [int32, int64]}
verify: {enabled: true, reference: {arith: fp64, index_type: int32}, rel_2norm_tol_fp32: 1.0e-3}
)";
    const auto spec = slako::ExperimentSpec::from_string(yaml);
    spec.validate();
    const auto sweep = slako::expand(spec);
    assert(sweep.size() == 4);
    bool saw_fp32_int64 = false;
    for (const auto& rs : sweep) {
      const auto ctx = slako::build_context(spec, rs);
      if (ctx.arith == Arith::Fp32 && ctx.index_type == IndexType::Int64)
        saw_fp32_int64 = true;
    }
    assert(saw_fp32_int64);
    assert(slako::verify_tolerance(spec, Arith::Fp64) == spec.verify.rel_2norm_tol);
    assert(slako::verify_tolerance(spec, Arith::Fp32) == 1.0e-3);
    assert(slako::verify_tolerance(spec, Arith::Mixed) ==
           1.0e-3);  // rounded matrix values
    // Never tighter than the fp64 bound, whatever the user wrote.
    auto tight = spec;
    tight.verify.rel_2norm_tol = 1e-2;
    assert(slako::verify_tolerance(tight, Arith::Fp32) == 1e-2);

    {
      auto run_ignoring = [&](const char* axes) {
        const auto sp = slako::ExperimentSpec::from_string(std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                                                           path + R"(}}]
kernels: [ignores_widths]
axes: )" + axes + R"(
verify: {enabled: false}
measure: {warmup: 0, repetitions: 1}
)");
        sp.validate();
        std::vector<slako::RunRecord> out;
        slako::Runner runner(sp, [&](const slako::RunRecord& r) { out.push_back(r); });
        runner.on_begin = nullptr;
        runner.run(slako::expand(sp));
        return out;
      };
      // Asking for fp32, int64 or several vectors from a kernel that cannot say it ran
      // them.
      for (const char* axes :
           {"{arith: [fp32]}", "{index_type: [int64]}", "{num_vectors: [2]}"}) {
        const auto recs = run_ignoring(axes);
        assert(recs.size() == 1 && !recs[0].ok);
        assert(recs[0].error.find("did not report") != std::string::npos);
      }
      // The defaults need no report: such a kernel still runs.
      const auto ok =
          run_ignoring("{arith: [fp64], index_type: [int32], num_vectors: [1]}");
      assert(ok.size() == 1 && ok[0].ok);
      // Every record carries the power and frequency state it was measured in.
      assert(ok[0].environment.size() == 7);
      for (const auto& kv : ok[0].environment) assert(!kv.second.empty());
    }

    // A value outside the axis is a typo, rejected before anything runs.
    bool threw = false;
    try {
      slako::ExperimentSpec::from_string(std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: x}}]
kernels: [spmv]
axes: {index_type: [int16]}
verify: {enabled: false}
)"))
          .validate();
    } catch (...) {
      threw = true;
    }
    assert(threw);
  }
  slako::clear_matrix_cache();
  std::cout << "arith_index: ok\n";
  return 0;
}
