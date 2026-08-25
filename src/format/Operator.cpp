// SPDX-License-Identifier: BSD-3-Clause
#include <slako/format/Operator.hpp>

#include <stdexcept>
#include <string>

namespace slako {

ordinal_t Operator::num_rows() const {
  return (format_ == Format::Csr) ? csr_.numRows() : bsr_.numRows() * block_size_;
}

ordinal_t Operator::num_cols() const {
  return (format_ == Format::Csr) ? csr_.numCols() : bsr_.numCols() * block_size_;
}

Operator Operator::build(const MatrixBundle& m, Format f, int block_size) {
  Operator op;
  op.format_ = f;
  op.block_size_ = block_size;

  Kokkos::Timer timer;

  if (f == Format::Csr) {
    if (block_size != 1)
      throw std::runtime_error("slako: CSR exige block_size=1 (reçu " +
                               std::to_string(block_size) + ")");
    // Copie hôte -> device. La CrsMatrix device se construit à partir des vues
    // hôte ; deep_copy explicite pour que le transfert soit dans la zone
    // chronométrée du setup et non caché dans un constructeur.
    typename crs_t::row_map_type::non_const_type rowmap(
        Kokkos::view_alloc("rowmap", Kokkos::WithoutInitializing),
        m.A.graph.row_map.extent(0));
    typename crs_t::index_type::non_const_type entries(
        Kokkos::view_alloc("entries", Kokkos::WithoutInitializing),
        m.A.graph.entries.extent(0));
    typename crs_t::values_type::non_const_type values(
        Kokkos::view_alloc("values", Kokkos::WithoutInitializing), m.A.values.extent(0));

    Kokkos::deep_copy(rowmap, m.A.graph.row_map);
    Kokkos::deep_copy(entries, m.A.graph.entries);
    Kokkos::deep_copy(values, m.A.values);

    op.csr_ = crs_t("slako::A_csr", m.rows, m.cols, m.nnz, values, rowmap, entries);
    op.stored_values_ = static_cast<double>(m.nnz);
    op.fill_ratio_ = 1.0;
  } else {
    // BsrMatrix impose que la dimension de bloc divise le nombre de lignes.
    // Vérifié ici plutôt que laissé échouer au fond de KokkosKernels, où le
    // message ne dirait rien de la configuration fautive.
    if (block_size <= 0 || m.rows % block_size != 0)
      throw std::runtime_error("slako: block_size=" + std::to_string(block_size) +
                               " ne divise pas le nombre de lignes (" +
                               std::to_string(m.rows) + ")");

    // On passe par un CSR device intermédiaire : la conversion BSR de
    // KokkosKernels part d'une CrsMatrix. Le coût de ce détour est compté
    // dans conversion_time_s, donc visible plutôt que dissimulé.
    Operator tmp = build(m, Format::Csr, 1);
    op.bsr_ = bsr_t(tmp.csr_, block_size);

    // Valeurs réellement stockées = blocs * b^2, zéros structurels compris.
    // C'est ce qui traverse le bus, indépendamment du fait que certains
    // éléments soient nuls.
    const double b = static_cast<double>(block_size);
    op.stored_values_ = static_cast<double>(op.bsr_.nnz()) * b * b;
    op.fill_ratio_ = m.nnz ? op.stored_values_ / static_cast<double>(m.nnz) : 1.0;
  }

  Kokkos::fence();
  op.conversion_time_s_ = timer.seconds();
  return op;
}

Cost Operator::spmv_cost(const MatrixBundle& m) const {
  const double nnz_useful = static_cast<double>(m.nnz);
  const double rows = static_cast<double>(m.rows);
  const double cols = static_cast<double>(m.cols);
  const double sv = sizeof(scalar_t);
  const double si = sizeof(ordinal_t);
  const double so = sizeof(size_type);

  Cost c;
  // Travail UTILE, identique pour CSR et BSR sur la même matrice : un run BSR
  // qui remplit ses blocs de zéros structurels est donc pénalisé, jamais
  // crédité d'opérations sur des zéros.
  c.flops = 2.0 * nnz_useful;

  if (format_ == Format::Csr) {
    // Trafic compulsoire : valeurs + indices colonne + rowmap + écriture y
    // + lecture de x une seule fois (réutilisation parfaite).
    c.bytes_min = stored_values_ * (sv + si) + (rows + 1) * so + rows * sv + cols * sv;
    // Pire cas : une lecture de x par non-zéro, aucune réutilisation.
    c.bytes_max = stored_values_ * (sv + si + sv) + (rows + 1) * so + rows * sv;
  } else {
    const double b = static_cast<double>(block_size_);
    const double blocks = stored_values_ / (b * b);
    const double block_rows = rows / b;
    // BSR : un indice colonne et une entrée de rowmap par BLOC, pas par
    // non-zéro. C'est précisément l'économie de métadonnées que le format
    // apporte, et elle doit apparaître dans le modèle sous peine de rendre la
    // comparaison de bande passante inexploitable.
    c.bytes_min =
        stored_values_ * sv + blocks * si + (block_rows + 1) * so + rows * sv + cols * sv;
    // Pire cas : x rechargé par bloc, soit b valeurs par bloc.
    c.bytes_max = stored_values_ * sv + blocks * si + (block_rows + 1) * so + rows * sv +
                  blocks * b * sv;
  }
  return c;
}

}  // namespace slako