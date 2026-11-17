// SPDX-License-Identifier: CeCILL-B
// spmv_sell_simd: SELL-C-sigma walked with explicit Kokkos::simd. Same format as
// spmv_sell, so the same results; sell_c must be a multiple of the SIMD width.
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/SimdUtil.hpp>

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
    // 10 rows, two empty, ragged: not a multiple of any C, so the last slice is
    // partial, and rows of every length from 0 up.
    const char* path = "tiny_sell_simd.mtx";
    {
      std::ofstream f(path);
      f.precision(17);
      std::vector<std::string> lines;
      for (int i = 0; i < 10; ++i) {
        if (i == 3 || i == 7) continue;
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
    const auto& fem =
        slako::load_matrix_cached("fem", "fem_unstructured",
                                  {{"n", "500"}, {"seed", "4"}, {"numbering", "random"}});

    for (const auto* mat : {&small, &fem}) {
      slako::RunContext base;
      base.matrix = mat;
      const auto ref_y = run_point("spmv", base)->result();

      for (const auto arith : {Arith::Fp64, Arith::Fp32}) {
        // C values that the SIMD width of THIS scalar type divides, whatever the
        // build's architecture gave (1 on a build without a Kokkos arch flag, 2 or 4
        // on NEON, 4 or 8 on AVX2, up to 16 on AVX-512).
        const int width = arith == Arith::Fp64 ? slako::simd_width<double>()
                                               : slako::simd_width<float>();
        for (const int mult : {1, 2, 4, 8}) {
          const int c = width * mult;
          if (c > slako::kSellMaxC) continue;
          for (const int sigma : {1, 16, 1000}) {
            for (const auto index : {IndexType::Int32, IndexType::Int64}) {
              for (const auto reorder : {Reorder::Natural, Reorder::Rcm}) {
                slako::RunContext ctx = base;
                ctx.format = Format::Sell;
                ctx.sell_c = c;
                ctx.sell_sigma = sigma;
                ctx.arith = arith;
                ctx.index_type = index;
                ctx.reorder = reorder;
                const auto k = run_point("spmv_sell_simd", ctx);
                const auto v = slako::compare(k->result(), ref_y);
                assert(v.performed);
                assert(v.rel_2norm < (arith == Arith::Fp64 ? 1e-12 : 1e-5));

                // Same answer as the scalar kernel on the same operator.
                const auto scalar = run_point("spmv_sell", ctx);
                const auto same = slako::compare(k->result(), scalar->result());
                assert(same.performed &&
                       same.rel_2norm < (arith == Arith::Fp64 ? 1e-12 : 1e-5));

                const auto meta = k->metadata();
                assert(std::stoi(meta.at("simd_width")) == width);
                assert(meta.at("simd_gather") ==
                       (arith == Arith::Fp64 ? "native" : "emulated"));
                assert(meta.at("sell_c") == std::to_string(c));
                // The same traffic as the scalar kernel: the format is the same.
                assert(k->cost().bytes_min == scalar->cost().bytes_min);
              }
            }
          }
        }
      }
    }

    // sell_c must be a multiple of the width: refused, not rounded.
    for (const auto arith : {Arith::Fp64, Arith::Fp32}) {
      const int width =
          arith == Arith::Fp64 ? slako::simd_width<double>() : slako::simd_width<float>();
      slako::RunContext ctx;
      ctx.matrix = &small;
      ctx.format = Format::Sell;
      ctx.arith = arith;
      ctx.sell_c = width + 1;  // never a multiple of width (width >= 1; for 1 it is 2)
      if (ctx.sell_c % width == 0) {
        // width 1 divides everything: nothing to refuse on a scalar-ABI build.
        assert(width == 1);
        assert(!throws("spmv_sell_simd", ctx));
      } else {
        assert(throws("spmv_sell_simd", ctx));
      }
    }

    // Other refusals: one vector, the SELL format, block size 1.
    {
      slako::RunContext ctx;
      ctx.matrix = &small;
      ctx.format = Format::Sell;
      ctx.sell_c = slako::simd_width<double>() * 2;
      assert(!throws("spmv_sell_simd", ctx));
      slako::RunContext many = ctx;
      many.num_vectors = 2;
      assert(throws("spmv_sell_simd", many));
      slako::RunContext csr = ctx;
      csr.format = Format::Csr;
      assert(throws("spmv_sell_simd", csr));
      slako::RunContext bad_c = ctx;
      bad_c.sell_c = slako::kSellMaxC * 2;
      assert(throws("spmv_sell_simd", bad_c));
    }
  }
  slako::clear_matrix_cache();
  std::cout << "sell_simd: ok (simd_width double " << slako::simd_width<double>()
            << ", float " << slako::simd_width<float>() << ")\n";
  return 0;
}
