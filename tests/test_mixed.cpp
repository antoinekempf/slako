// SPDX-License-Identifier: CeCILL-B
// Mixed precision (`arith: mixed`): the matrix values in float, x, y and the sums in
// double. The point is that it is NOT fp32: only the matrix entries are rounded, once,
// and everything else keeps double precision.
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/KernelUtil.hpp>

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

void write_band(const char* path, bool float_exact) {
  std::ofstream f(path);
  f.precision(17);
  int nnz = 0;
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j)
      if (std::abs(i - j) <= 5) ++nnz;
  f << "%%MatrixMarket matrix coordinate real general\n16 16 " << nnz << "\n";
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j)
      if (std::abs(i - j) <= 5) {
        // Halves and quarters: exactly representable in float. The other matrix has the
        // entries of the other tests, which float cannot hold.
        const double v =
            float_exact ? (1 + (i + 3 * j) % 7) / 4.0 : 1.0 / (1.0 + i + 2.0 * j);
        f << i + 1 << ' ' << j + 1 << ' ' << v << "\n";
      }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    write_band("mixed_exact.mtx", true);
    write_band("mixed_generic.mtx", false);
    const auto& exact = slako::load_matrix_cached("exact", "matrix_market",
                                                  {{"path", "mixed_exact.mtx"}});
    const auto& generic = slako::load_matrix_cached("generic", "matrix_market",
                                                    {{"path", "mixed_generic.mtx"}});

    // --- the discriminating case --------------------------------------------
    // When every matrix entry is exactly representable in float, mixed storage loses
    // nothing, and x, y and the sums are double: the result is the fp64 one to rounding
    // of the last bit. fp32 on the same matrix is off by ~1e-7, because ITS x and sums
    // are float.
    {
      slako::RunContext base;
      base.matrix = &exact;
      const auto ref_y = run_point("spmv", base)->result();
      slako::RunContext mixed = base, fp32 = base;
      mixed.arith = Arith::Mixed;
      fp32.arith = Arith::Fp32;
      for (const char* kernel : {"spmv"}) {
        const auto vm = slako::compare(run_point(kernel, mixed)->result(), ref_y);
        const auto vf = slako::compare(run_point(kernel, fp32)->result(), ref_y);
        assert(vm.performed && vm.rel_2norm < 1e-13);
        assert(vf.rel_2norm > 1e-9);  // fp32 really is lower precision here
      }
    }

    // --- and the other way: the matrix IS rounded ---------------------------
    // On entries float cannot hold, mixed differs from fp64 by about the rounding of a
    // float (1e-8 to 1e-7): proof that the values really are stored in float, not
    // silently in double.
    {
      slako::RunContext base;
      base.matrix = &generic;
      const auto ref_y = run_point("spmv", base)->result();
      slako::RunContext mixed = base;
      mixed.arith = Arith::Mixed;
      const auto v = slako::compare(run_point("spmv", mixed)->result(), ref_y);
      assert(v.rel_2norm > 1e-10 && v.rel_2norm < 1e-6);
    }

    // --- every kernel and format --------------------------------------------
    struct Case {
      const char* kernel;
      Format format;
      int bs;
    };
    const Case cases[] = {
        {"spmv", Format::Csr, 1},           {"spmv", Format::Bsr, 4},
        {"spmv", Format::Bsr, 2},           {"spmv", Format::Ell, 1},
        {"spmv_simd", Format::Csr, 1},      {"spmv_sell", Format::Sell, 1},
        {"spmv_sell_simd", Format::Sell, 1}};
    for (const auto* mat : {&exact, &generic}) {
      slako::RunContext base;
      base.matrix = mat;
      const auto ref_y = run_point("spmv", base)->result();
      const bool is_exact = mat == &exact;
      for (const Case& c : cases) {
        // KokkosKernels' BSR cannot mix precisions on a GPU: refused, see below.
        if (slako::kOnGpu && c.format == Format::Bsr) continue;
        for (const auto index : {IndexType::Int32, IndexType::Int64}) {
          for (const auto reorder : {Reorder::Natural, Reorder::Rcm}) {
            slako::RunContext ctx = base;
            ctx.arith = Arith::Mixed;
            ctx.index_type = index;
            ctx.format = c.format;
            ctx.block_size = c.bs;
            ctx.reorder = reorder;
            ctx.sell_c = 8;
            const auto k = run_point(c.kernel, ctx);
            const auto v = slako::compare(k->result(), ref_y);
            assert(v.performed);
            // exact entries: the fp64 answer to the last bits; generic: float-rounding
            // sized.
            assert(is_exact ? v.rel_2norm < 1e-13 : (v.rel_2norm < 1e-6));
            assert(k->metadata().at("arith") == "mixed");
          }
        }
      }
    }

    // --- several vectors ----------------------------------------------------
    {
      slako::RunContext base;
      base.matrix = &exact;
      const auto ref_y = run_point("spmv", base)->result();
      for (const char* kernel : {"spmv", "spmv_simd", "spmv_sell"}) {
        slako::RunContext ctx = base;
        ctx.arith = Arith::Mixed;
        ctx.num_vectors = 3;
        ctx.format = std::string(kernel) == "spmv_sell" ? Format::Sell : Format::Csr;
        ctx.sell_c = 8;
        const auto k = run_point(kernel, ctx);
        const auto v = slako::compare(k->result(),
                                      ref_y);  // column 0; the others are checked inside
        assert(v.performed && v.rel_2norm < 1e-13);
      }
      // KokkosKernels' BSR SpMM cannot mix precisions: refused, with the reason.
      slako::RunContext bsr = base;
      bsr.arith = Arith::Mixed;
      bsr.format = Format::Bsr;
      bsr.block_size = 4;
      bsr.num_vectors = 2;
      assert(throws("spmv", bsr));
      // ...but one vector is fine (on the host only), and so is the same SpMM in the
      // other precisions.
      bsr.num_vectors = 1;
      assert(throws("spmv", bsr) == slako::kOnGpu);
      bsr.num_vectors = 2;
      bsr.arith = Arith::Fp64;
      assert(!throws("spmv", bsr));
    }

    // --- the cost model -----------------------------------------------------
    // BSR, SELL and ELL count the narrower values too: values 4 bytes, vectors 8.
    {
      slako::RunContext fp64, mixed;
      fp64.matrix = mixed.matrix = &generic;
      mixed.arith = Arith::Mixed;
      for (const auto& f : {std::pair{Format::Csr, 1}, std::pair{Format::Bsr, 4},
                            std::pair{Format::Ell, 1}}) {
        fp64.format = mixed.format = f.first;
        fp64.block_size = mixed.block_size = f.second;
        const auto op64 = slako::Operator::build(generic, f.first, f.second);
        const slako::OperatorT<double, int, float> opm =
            slako::OperatorT<double, int, float>::build(generic, f.first, f.second);
        const double saved =
            op64.spmv_cost(generic).bytes_min - opm.spmv_cost(generic).bytes_min;
        // exactly 4 bytes less per stored value, and nothing else
        assert(std::abs(saved - 4.0 * op64.stored_values()) < 1e-9);
        assert(opm.spmv_cost(generic).flops == op64.spmv_cost(generic).flops);
      }
    }
  }
  slako::clear_matrix_cache();
  std::cout << "mixed: ok\n";
  return 0;
}
