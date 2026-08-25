// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

#include <Kokkos_Core.hpp>
#include <slako/format/Operator.hpp>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  // Inner scope: the Operators hold Views and must die before the ScopeGuard
  // finalizes Kokkos.
  {
    // An 8x8 block-diagonal matrix: two full 4x4 blocks. Structure chosen so
    // that the fill ratio is exactly 1.0 at block_size=4 and the cost-model
    // check is exact rather than approximate.
    const char* path = "tiny_blocks.mtx";
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate real general\n8 8 32\n";
      for (int blk = 0; blk < 2; ++blk)
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 4; ++j)
            f << blk * 4 + i + 1 << ' ' << blk * 4 + j + 1 << " 1.0\n";
    }

    const auto& m =
        slako::load_matrix_cached("blocks", "matrix_market", {{"path", path}});
    assert(m.rows == 8 && m.nnz == 32);

    const auto csr = slako::Operator::build(m, slako::Format::Csr, 1);
    assert(csr.num_rows() == 8 && csr.fill_ratio() == 1.0);

    const auto bsr = slako::Operator::build(m, slako::Format::Bsr, 4);
    assert(bsr.num_rows() == 8);
    // Two full 4x4 blocks = 32 stored values, no structural zeros. This also
    // guards the fact that BsrMatrix::nnz() counts blocks, not scalars: if
    // Operator::build stops multiplying by b^2, this assertion fires.
    assert(std::abs(bsr.fill_ratio() - 1.0) < 1e-12);

    // Useful flops do not depend on the format: that is what makes GFLOP/s
    // comparable between CSR and BSR.
    assert(csr.spmv_cost(m).flops == bsr.spmv_cost(m).flops);
    // BSR stores less metadata: one index per block, not per nonzero.
    assert(bsr.spmv_cost(m).bytes_min < csr.spmv_cost(m).bytes_min);

    // A block_size that does not divide the row count must fail clearly.
    bool threw = false;
    try {
      slako::Operator::build(m, slako::Format::Bsr, 3);
    } catch (...) {
      threw = true;
    }
    assert(threw);

    // Model invariant: the worst case cannot sit below the best case. If this
    // fires for some block_size, the model is ill-posed -- not the measurement.
    for (int bs : {1, 2, 4}) {
      const auto o = slako::Operator::build(m, slako::Format::Bsr, bs);
      const auto c = o.spmv_cost(m);
      assert(c.bytes_max >= c.bytes_min);
      assert(std::abs(o.fill_ratio() - 1.0) < 1e-12);
    }
  }
  slako::clear_matrix_cache();
  std::cout << "operator: ok\n";
  return 0;
}