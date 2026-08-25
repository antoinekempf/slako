// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>

#include <Kokkos_Core.hpp>
#include <slako/format/Operator.hpp>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // Matrice bloc-diagonale 8x8 : deux blocs 4x4 pleins. Structure choisie
    // pour que le remplissage soit exactement 1.0 en block_size=4 et que la
    // vérification du modèle de coût soit exacte, pas approximative.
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
    // 2 blocs 4x4 pleins = 32 valeurs stockées, aucun zéro structurel.
    assert(std::abs(bsr.fill_ratio() - 1.0) < 1e-12);

    // Les flops utiles ne dépendent pas du format : c'est ce qui rend
    // GFLOP/s comparable entre CSR et BSR.
    assert(csr.spmv_cost(m).flops == bsr.spmv_cost(m).flops);
    // BSR stocke moins de métadonnées : un indice par bloc, pas par non-zéro.
    assert(bsr.spmv_cost(m).bytes_min < csr.spmv_cost(m).bytes_min);

    // block_size ne divisant pas le nombre de lignes : doit échouer clairement.
    bool threw = false;
    try {
      slako::Operator::build(m, slako::Format::Bsr, 3);
    } catch (...) {
      threw = true;
    }
    assert(threw);

    // Invariant du modèle : le pire cas ne peut pas être sous le meilleur cas.
    // Si cette assertion tombe pour un block_size, le modèle est mal posé --
    // pas la mesure.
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