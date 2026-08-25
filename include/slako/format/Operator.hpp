// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <KokkosSparse_BsrMatrix.hpp>
#include <KokkosSparse_CrsMatrix.hpp>
#include <Kokkos_Core.hpp>

#include <slako/core/Result.hpp>
#include <slako/core/Types.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace slako {

class Operator {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using device_t = Kokkos::Device<exec_space, exec_space::memory_space>;

  using crs_t = KokkosSparse::CrsMatrix<scalar_t, ordinal_t, device_t, void, size_type>;
  using bsr_t = KokkosSparse::Experimental::BsrMatrix<scalar_t, ordinal_t, device_t, void,
                                                      size_type>;

  // Construit l'opérateur device à partir de la vérité de référence hôte.
  // Le transfert et la conversion sont chronométrés et exposés par
  // conversion_time_s() : ils appartiennent à la phase de setup, jamais à la
  // mesure du noyau.
  static Operator build(const MatrixBundle&, Format, int block_size);

  Format format() const { return format_; }
  int block_size() const { return block_size_; }

  ordinal_t num_rows() const;
  ordinal_t num_cols() const;

  // Valeurs réellement stockées, zéros structurels des blocs inclus. Le trafic
  // se calcule là-dessus, les flops utiles sur MatrixBundle::nnz.
  double stored_values() const { return stored_values_; }
  double fill_ratio() const { return fill_ratio_; }  // stored / nnz utile ; 1.0 en CSR

  double conversion_time_s() const { return conversion_time_s_; }

  const crs_t& csr() const { return csr_; }
  const bsr_t& bsr() const { return bsr_; }

  // Coût analytique d'un spmv sur cet opérateur. Voir Result.hpp pour la
  // convention flops-utiles / bytes-réels.
  Cost spmv_cost(const MatrixBundle&) const;

 private:
  Format format_ = Format::Csr;
  int block_size_ = 1;
  crs_t csr_;
  bsr_t bsr_;
  double stored_values_ = 0.0;
  double fill_ratio_ = 1.0;
  double conversion_time_s_ = 0.0;
};

}  // namespace slako