// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <fstream>
#include <iostream>

#include <Kokkos_Core.hpp>
#include <slako/kernels/Kernel.hpp>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // Lower-triangular, row i has i+1 nonzeros (1..6): ragged on purpose, so
    // the width-aligned SIMD loop and the scalar tail both run regardless of
    // whatever width this build's Kokkos::Experimental::simd<double> picked
    // (1 on a build with no Kokkos_ARCH_* flag, up to 8 on AVX-512).
    const char* path = "tiny_ragged_simd.mtx";
    int nnz = 0;
    for (int i = 1; i <= 6; ++i) nnz += i;
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate real general\n6 6 " << nnz << "\n";
      for (int i = 1; i <= 6; ++i)
        for (int j = 1; j <= i; ++j) f << i << ' ' << j << ' ' << (1.0 + 0.1 * j) << "\n";
    }
    const auto& m =
        slako::load_matrix_cached("ragged", "matrix_market", {{"path", path}});

    slako::RunContext ctx;
    ctx.matrix = &m;
    auto ref = slako::KernelRegistry::instance().create("spmv");
    ref->setup(ctx);
    ref->run();
    Kokkos::fence();

    auto simd_kernel = slako::KernelRegistry::instance().create("spmv_simd");
    simd_kernel->setup(ctx);
    simd_kernel->run();
    Kokkos::fence();

    // Same fixed seed (RunContext::seed) on both kernels, so this is a real
    // apples-to-apples check, not two different x vectors happening to agree.
    const auto v = slako::compare(simd_kernel->result(), ref->result());
    assert(v.performed && v.rel_2norm < 1e-12);

    // Useful flops must agree -- same convention as the CSR/BSR check in
    // test_spmv.cpp.
    assert(ref->cost().flops == simd_kernel->cost().flops);

    // The record must be honest about whether this build actually
    // vectorized: simd_width is always present and always >= 1.
    const auto meta = simd_kernel->metadata();
    assert(meta.count("simd_width"));
    assert(std::stoi(meta.at("simd_width")) >= 1);

    // BSR must be refused clearly, not silently mishandled.
    slako::RunContext bsr_ctx = ctx;
    bsr_ctx.format = slako::Format::Bsr;
    bsr_ctx.block_size = 2;
    auto bad = slako::KernelRegistry::instance().create("spmv_simd");
    bool threw = false;
    try {
      bad->setup(bsr_ctx);
    } catch (...) {
      threw = true;
    }
    assert(threw);
  }
  slako::clear_matrix_cache();
  std::cout << "spmv_simd: ok\n";
  return 0;
}
