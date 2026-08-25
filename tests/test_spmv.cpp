// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <fstream>
#include <iostream>

#include <Kokkos_Core.hpp>
#include <slako/kernels/Kernel.hpp>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    const char* path = "tiny_blocks_spmv.mtx";
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate real general\n8 8 32\n";
      for (int blk = 0; blk < 2; ++blk)
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 4; ++j)
            f << blk * 4 + i + 1 << ' ' << blk * 4 + j + 1 << " 1.0\n";
    }
    const auto& m = slako::load_matrix_cached("b", "matrix_market", {{"path", path}});

    slako::RunContext ref_ctx;
    ref_ctx.matrix = &m;
    auto ref = slako::KernelRegistry::instance().create("spmv");
    ref->setup(ref_ctx);
    ref->run();
    Kokkos::fence();

    // BSR avec la même graine doit donner le même y : c'est exactement la
    // propriété sur laquelle repose la vérification de tout le sweep.
    slako::RunContext bsr_ctx = ref_ctx;
    bsr_ctx.format = slako::Format::Bsr;
    bsr_ctx.block_size = 4;
    auto bsr = slako::KernelRegistry::instance().create("spmv");
    bsr->setup(bsr_ctx);
    bsr->run();
    Kokkos::fence();

    const auto v = slako::compare(bsr->result(), ref->result());
    assert(v.performed && v.rel_2norm < 1e-12);

    // Les flops utiles ne dépendent pas du format.
    assert(ref->cost().flops == bsr->cost().flops);
  }
  slako::clear_matrix_cache();
  std::cout << "spmv: ok\n";
  return 0;
}