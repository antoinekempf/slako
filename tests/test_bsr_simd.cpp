// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <iostream>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/kernels/Kernel.hpp>

using slako::Arith;
using slako::Format;
using slako::Schedule;

namespace {

bool setup_throws(const char* kernel, const slako::RunContext& ctx) {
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
    // DG-Q1 on a 3x3x3 grid: 216 rows, 8x8 dense diagonal blocks and their faces.
    const auto& m = slako::load_matrix_cached(
        "dg_q1", "dg_structured", {{"nx", "3"}, {"ny", "3"}, {"nz", "3"}, {"p", "1"}});
    slako::RunContext base;
    base.matrix = &m;
    auto ref = slako::KernelRegistry::instance().create("spmv");
    ref->setup(base);
    ref->run();
    Kokkos::fence();

    int ran = 0, scalar_ran = 0;
    for (const int b : {2, 4, 8}) {
      for (const char* abi : {"native", "scalar"}) {
        for (const auto arith : {Arith::Fp64, Arith::Mixed}) {
          for (const auto sched : {Schedule::Static, Schedule::Balanced}) {
            slako::RunContext ctx = base;
            ctx.format = Format::Bsr;
            ctx.block_size = b;
            ctx.arith = arith;
            ctx.schedule = sched;
            ctx.options = {{"abi", abi}};
            auto k = slako::KernelRegistry::instance().create("spmv_bsr_simd");
            try {
              k->setup(ctx);
            } catch (const std::exception& e) {
              // Only a native SIMD width that does not fit in the block may be refused.
              assert(std::string(abi) == "native");
              assert(std::string(e.what()).find("simd_width") != std::string::npos);
              continue;
            }
            k->run();
            Kokkos::fence();
            const auto v = slako::compare(k->result(), ref->result());
            const double tol = arith == Arith::Fp64 ? 1e-12 : 1e-6;
            assert(v.performed && v.rel_2norm < tol);
            assert(k->cost().flops == ref->cost().flops);
            const auto meta = k->metadata();
            assert(meta.at("block_layout") == "column_major");
            assert(meta.at("simd_abi") == abi);
            assert(std::stoi(meta.at("simd_width")) >= 1);
            if (std::string(abi) == "scalar") assert(meta.at("simd_width") == "1");
            assert(meta.count("repack_time_s"));
            ++ran;
            if (std::string(abi) == "scalar") ++scalar_ran;
          }
        }
      }
    }
    // Every scalar-ABI point runs, whatever the native width. Native points run when the
    // width fits in the block (all of them on 1- and 2-lane builds, 20 of 24 on AVX2).
    assert(scalar_ran == 12);
    assert(ran >= 12 + 4);  // block_size 8 fits any width up to 8 lanes

    // Refusals happen in setup(), with a message, not in run().
    slako::RunContext bad = base;
    bad.format = Format::Bsr;
    bad.block_size = 3;  // divides 216, not a supported block size
    bad.options = {{"abi", "scalar"}};
    assert(setup_throws("spmv_bsr_simd", bad));
    bad.block_size = 8;
    bad.options = {{"abi", "avx"}};
    assert(setup_throws("spmv_bsr_simd", bad));
    assert(setup_throws("spmv_bsr_simd", base));  // CSR
  }
  slako::clear_matrix_cache();
  std::cout << "spmv_bsr_simd: ok\n";
  return 0;
}
