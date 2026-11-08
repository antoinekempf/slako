// SPDX-License-Identifier: CeCILL-B
#include <slako/format/Operator.hpp>

#include <stdexcept>
#include <string>

#include <slako/io/Permutation.hpp>

namespace slako {

ordinal_t Operator::num_rows() const {
  return (format_ == Format::Csr) ? csr_.numRows() : bsr_.numRows() * block_size_;
}

ordinal_t Operator::num_cols() const {
  return (format_ == Format::Csr) ? csr_.numCols() : bsr_.numCols() * block_size_;
}

Operator Operator::build(const MatrixBundle& m, Format f, int block_size,
                         Reorder reorder) {
  if (reorder == Reorder::Rcm && f != Format::Csr)
    throw std::runtime_error(
        "slako: reorder=rcm is only implemented for format=csr (a BSR operator "
        "would need a block-level ordering)");

  Operator op;
  op.format_ = f;
  op.block_size_ = block_size;
  op.reorder_ = reorder;

  Kokkos::Timer timer;

  if (f == Format::Csr) {
    if (block_size != 1)
      throw std::runtime_error("slako: CSR requires block_size=1 (got " +
                               std::to_string(block_size) + ")");
    // Natural order: the bundle's matrix as is. Rcm: its symmetric permutation
    // P A P^T, computed on the host (the ordering algorithm is sequential in
    // KokkosKernels) and timed on its own as reorder_time_s.
    MatrixBundle::host_crs_t reordered;
    const MatrixBundle::host_crs_t* src = &m.A;
    if (reorder == Reorder::Rcm) {
      Kokkos::Timer reorder_timer;
      const perm_t perm = rcm_permutation(m.A);
      reordered = permute_symmetric(m.A, perm);
      src = &reordered;
      op.reordered_bandwidth_ = profile_bandwidth(reordered);

      op.new_of_old_ = Kokkos::View<ordinal_t*, exec_space>(
          Kokkos::view_alloc("slako::new_of_old", Kokkos::WithoutInitializing),
          perm.extent(0));
      Kokkos::deep_copy(op.new_of_old_, perm);
      Kokkos::fence();
      op.reorder_time_s_ = reorder_timer.seconds();
    }

    // Host to device copy. The device CrsMatrix is built from the host views;
    // deep_copy is explicit so the transfer sits in the timed setup phase
    // rather than hidden inside a constructor.
    typename crs_t::row_map_type::non_const_type rowmap(
        Kokkos::view_alloc("rowmap", Kokkos::WithoutInitializing),
        src->graph.row_map.extent(0));
    typename crs_t::index_type::non_const_type entries(
        Kokkos::view_alloc("entries", Kokkos::WithoutInitializing),
        src->graph.entries.extent(0));
    typename crs_t::values_type::non_const_type values(
        Kokkos::view_alloc("values", Kokkos::WithoutInitializing), src->values.extent(0));

    Kokkos::deep_copy(rowmap, src->graph.row_map);
    Kokkos::deep_copy(entries, src->graph.entries);
    Kokkos::deep_copy(values, src->values);

    op.csr_ = crs_t("slako::A_csr", m.rows, m.cols, m.nnz, values, rowmap, entries);
    op.stored_values_ = static_cast<double>(m.nnz);
    op.fill_ratio_ = 1.0;
  } else {
    // BsrMatrix requires the block dimension to divide the row count. Checked
    // here rather than left to fail deep inside KokkosKernels, where the
    // message would say nothing about the offending configuration.
    if (block_size <= 0 || m.rows % block_size != 0)
      throw std::runtime_error("slako: block_size=" + std::to_string(block_size) +
                               " does not divide the row count (" +
                               std::to_string(m.rows) + ")");

    // Goes through an intermediate device CSR: the KokkosKernels BSR
    // conversion starts from a CrsMatrix. The cost of that detour is counted
    // in conversion_time_s, so it is visible rather than concealed.
    Operator tmp = build(m, Format::Csr, 1);
    op.bsr_ = bsr_t(tmp.csr_, block_size);

    // BsrMatrix::nnz() counts BLOCKS, not stored scalars. Traffic is computed
    // on scalars -- blocks * b^2, structural zeros included -- since that is
    // what crosses the bus regardless of which entries happen to be zero.
    const double b = static_cast<double>(block_size);
    op.stored_values_ = static_cast<double>(op.bsr_.nnz()) * b * b;
    op.fill_ratio_ = m.nnz ? op.stored_values_ / static_cast<double>(m.nnz) : 1.0;
  }

  Kokkos::fence();
  op.conversion_time_s_ = timer.seconds();
  return op;
}

void Operator::to_permuted(const vec_t& x_nat, const vec_t& x_perm) const {
  const auto p = new_of_old_;
  Kokkos::parallel_for(
      "slako::to_permuted", Kokkos::RangePolicy<exec_space>(0, x_nat.extent(0)),
      KOKKOS_LAMBDA(const ordinal_t i) { x_perm(p(i)) = x_nat(i); });
  Kokkos::fence();
}

void Operator::from_permuted(const vec_t& y_perm, const vec_t& y_nat) const {
  const auto p = new_of_old_;
  Kokkos::parallel_for(
      "slako::from_permuted", Kokkos::RangePolicy<exec_space>(0, y_nat.extent(0)),
      KOKKOS_LAMBDA(const ordinal_t i) { y_nat(i) = y_perm(p(i)); });
  Kokkos::fence();
}

std::map<std::string, std::string> Operator::reorder_metadata() const {
  if (reorder_ == Reorder::Natural) return {};
  return {{"reorder_time_s", std::to_string(reorder_time_s_)},
          {"profile_bandwidth_reordered", std::to_string(reordered_bandwidth_)}};
}

Cost Operator::spmv_cost(const MatrixBundle& m) const {
  const double nnz_useful = static_cast<double>(m.nnz);
  const double rows = static_cast<double>(m.rows);
  const double cols = static_cast<double>(m.cols);
  const double sv = sizeof(scalar_t);
  const double si = sizeof(ordinal_t);
  const double so = sizeof(size_type);

  Cost c;
  // USEFUL work, identical for CSR and BSR on the same matrix: a BSR run that
  // pads its blocks with structural zeros is therefore penalised, never
  // credited for arithmetic on zeros.
  c.flops = 2.0 * nnz_useful;

  if (format_ == Format::Csr) {
    // Compulsory traffic: values + column indices + rowmap + writing y + one
    // full read of x (perfect reuse).
    c.bytes_min = stored_values_ * (sv + si) + (rows + 1) * so + rows * sv + cols * sv;
    // Worst case: one read of x per nonzero, no reuse at all.
    c.bytes_max = stored_values_ * (sv + si + sv) + (rows + 1) * so + rows * sv;
  } else {
    const double b = static_cast<double>(block_size_);
    const double blocks = stored_values_ / (b * b);
    const double block_rows = rows / b;
    // BSR: one column index and one rowmap entry per BLOCK, not per nonzero.
    // That is precisely the metadata saving the format brings, and it must
    // appear in the model or the bandwidth comparison becomes meaningless.
    c.bytes_min =
        stored_values_ * sv + blocks * si + (block_rows + 1) * so + rows * sv + cols * sv;
    // Worst case: x reloaded per block, i.e. b values per block. Note that
    // this bound converges toward bytes_min as b grows, because a wide block
    // mechanically reuses x -- that is the expected behaviour, not a bug.
    c.bytes_max = stored_values_ * sv + blocks * si + (block_rows + 1) * so + rows * sv +
                  blocks * b * sv;
  }
  return c;
}

}  // namespace slako