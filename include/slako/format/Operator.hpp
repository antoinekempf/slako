// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>
#include <map>
#include <string>

#include <KokkosSparse_BsrMatrix.hpp>
#include <KokkosSparse_CrsMatrix.hpp>
#include <KokkosSparse_SellMatrix.hpp>
#include <Kokkos_Core.hpp>

#include <slako/core/Result.hpp>
#include <slako/core/Types.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace slako {

// Device-resident operator in one concrete storage format, with values of type
// `Scalar` and indices (column indices and row offsets alike) of type `Index`.
//
// Scalar and Index are COMPILE-TIME parameters because KokkosKernels' matrix
// and handle types carry them. The host ground truth (MatrixBundle) stays fp64
// with 32-bit indices; build() converts values and indices to the target
// widths, and that conversion is part of the timed setup. The four
// combinations the `arith` and `index_type` axes can name are instantiated
// explicitly in Operator.cpp; `Operator` is the fp64/int32 one.
//
// Design note: the block size is a RUNTIME value, not a template parameter.
// BsrMatrix carries its block dimension at runtime, so templating on it would
// multiply instantiations (and build time) for no benefit. This is a direct
// consequence of leaning on KokkosKernels rather than hand-rolling containers,
// and it is why V0 needs no compile-time dispatch machinery at all.
//
// The format tag is likewise runtime: the branch is taken once per run() call,
// around a full spmv, so it is unmeasurable.
//
// `Value` is the type the matrix values are stored in, `Scalar` that of the vectors (and
// so of the accumulation). They are the same except for mixed precision: values in float,
// vectors in double.
template <class Scalar, class Index, class Value = Scalar>
class OperatorT {
 public:
  using scalar_type = Scalar;
  using value_type = Value;
  using index_type = Index;
  using exec_space = Kokkos::DefaultExecutionSpace;
  using device_t = Kokkos::Device<exec_space, exec_space::memory_space>;
  using vec_t = Kokkos::View<Scalar*, exec_space>;

  using crs_t = KokkosSparse::CrsMatrix<Value, Index, device_t, void, Index>;
  // Experimental namespace as of KokkosKernels 5.2.2: the BSR API is not yet
  // stabilised upstream. The alias is confined here, so a namespace move in a
  // later version touches one line of the project.
  using bsr_t =
      KokkosSparse::Experimental::BsrMatrix<Value, Index, device_t, void, Index>;

  // ELLPACK as KokkosKernels stores it: a SellMatrix of one slice, column by
  // column (entry j of row i at i + j * rows), every row padded to the longest row
  // with an index of -1 and a value of 0.
  using ell_t =
      KokkosSparse::Experimental::SellMatrix<Value, Index, device_t, void, Index>;

  // SELL-C-sigma storage. Slice s holds the C rows s*C .. s*C+C-1 (after the
  // sigma-sort), column by column: entry j of row r of the slice is at
  // slice_offsets(s) + j*C + r, so the C rows of one column are contiguous.
  // Every slice is padded to the length of its longest row with explicit zeros
  // (column = the row's last real column, so a padded entry reads nothing new
  // from x); the last slice is padded to C rows. row_of_slot maps a sorted
  // position to its original row and is empty when sigma == 1.
  struct sell_t {
    Index num_rows = 0;
    Index c = 0;
    Index sigma = 1;
    Index num_slices = 0;
    Index sell_nnz = 0;  // stored entries, padding included
    Kokkos::View<Index*, exec_space> slice_offsets;
    Kokkos::View<Index*, exec_space> entries;
    Kokkos::View<Value*, exec_space> values;
    Kokkos::View<Index*, exec_space> row_of_slot;
  };

  // Block ELLPACK storage: block rows of `block` rows, each padded to `width` blocks.
  // Entry (r, k*block + j) -- row r, k-th block, j-th column of the block -- is at
  // r + (k*block + j) * num_rows, so the rows of one column of entries are contiguous:
  // on a GPU with one thread per row, neighbouring threads read neighbouring values.
  // One column index per block, block row I's k-th at I + k * num_block_rows. A padding
  // block repeats the row's last block column, with zero values: it reads nothing new.
  struct bell_t {
    Index num_rows = 0;
    Index num_block_rows = 0;
    Index block = 1;
    Index width = 0;
    Kokkos::View<Index*, exec_space> entries;
    Kokkos::View<Value*, exec_space> values;
  };

  // Builds the device operator from the host ground truth. Transfer and
  // conversion are timed and exposed through conversion_time_s(): they belong
  // to the setup phase, never to the kernel measurement.
  //
  // With a Reorder other than Natural the operator is B = P A P^T for a
  // permutation P of the graph of BLOCKS (reverse Cuthill-McKee, random or by
  // degree) (block_size rows per vertex; for CSR,
  // block_size is 1 and that is the ordinary row graph). Each block moves
  // whole, so a BSR operator keeps its dense blocks and its fill_ratio. The
  // ordering cost is part of setup: it is in conversion_time_s() and,
  // separately, in reorder_time_s().
  //
  // Reorder::Random is seeded with `reorder_seed` (kernels pass
  // RunContext::seed), so the same sweep point is the same permutation on every
  // run and machine. The other orderings ignore it.
  static OperatorT build(const MatrixBundle&, Format, int block_size,
                         Reorder reorder = Reorder::Natural,
                         std::uint64_t reorder_seed = 20260825, SellParams sell = {});

  Format format() const { return format_; }
  int block_size() const { return block_size_; }
  Reorder reorder() const { return reorder_; }

  // A reordered operator works on permuted vectors. Kernels keep x and y in the
  // matrix's natural numbering (so a result can be compared to any other point
  // of the sweep) and convert at the edges, outside the timed region:
  //   to_permuted:   x_perm(perm(i)) = x_nat(i)   before run(), in setup()
  //   from_permuted: y_nat(i) = y_perm(perm(i))   in result()
  // Kernels call them only when reorder() != Natural.
  void to_permuted(const vec_t& x_nat, const vec_t& x_perm) const;
  void from_permuted(const vec_t& y_perm, const vec_t& y_nat) const;

  // The same for multi-vectors, row by row: column j of x_nat goes to column j
  // of x_perm. Any rank-2 views, whatever their layout.
  template <class MV>
  void to_permuted(const MV& x_nat, const MV& x_perm) const {
    const auto p = new_of_old_;
    const auto n = x_nat.extent(1);
    Kokkos::parallel_for(
        "slako::to_permuted_mv", Kokkos::RangePolicy<exec_space>(0, x_nat.extent(0)),
        KOKKOS_LAMBDA(const ordinal_t i) {
          for (std::size_t j = 0; j < n; ++j) x_perm(p(i), j) = x_nat(i, j);
        });
    Kokkos::fence();
  }
  template <class MV>
  void from_permuted(const MV& y_perm, const MV& y_nat) const {
    const auto p = new_of_old_;
    const auto n = y_nat.extent(1);
    Kokkos::parallel_for(
        "slako::from_permuted_mv", Kokkos::RangePolicy<exec_space>(0, y_nat.extent(0)),
        KOKKOS_LAMBDA(const ordinal_t i) {
          for (std::size_t j = 0; j < n; ++j) y_nat(i, j) = y_perm(p(i), j);
        });
    Kokkos::fence();
  }

  // Empty for Natural; otherwise reorder_time_s and the bandwidth after
  // reordering, for kernels to merge into their record.
  std::map<std::string, std::string> reorder_metadata() const;

  Index num_rows() const;
  Index num_cols() const;

  // Values actually stored, structural block zeros and SELL padding included. Traffic is
  // computed from this, useful flops from MatrixBundle::nnz.
  double stored_values() const { return stored_values_; }
  double fill_ratio() const { return fill_ratio_; }  // stored / useful nnz; 1.0 for CSR

  double conversion_time_s() const { return conversion_time_s_; }

  const crs_t& csr() const { return csr_; }
  const bsr_t& bsr() const { return bsr_; }
  const sell_t& sell() const { return sell_; }
  const ell_t& ell() const { return ell_; }
  const bell_t& bell() const { return bell_; }
  // Entries per row of the ELLPACK operator (the longest row); 0 for other formats.
  Index ell_width() const { return ell_width_; }

  // Analytic cost of one spmv over this operator. See Result.hpp for the
  // useful-flops / real-bytes convention.
  // With num_vectors right-hand sides (SpMM) the matrix is read once and x and
  // y are read and written num_vectors times: flops and the vector terms of
  // the traffic scale with it, the matrix terms do not.
  Cost spmv_cost(const MatrixBundle&, int num_vectors = 1) const;

 private:
  Format format_ = Format::Csr;
  std::int64_t num_cols_ = 0;  // SELL and BELL only; the others keep it in their matrix
  Reorder reorder_ = Reorder::Natural;
  std::uint64_t reorder_seed_ = 0;
  // The permutation is a host-computed int32 artefact used only outside the
  // timed region; it does not follow `Index`.
  Kokkos::View<ordinal_t*, exec_space> new_of_old_;  // empty for Natural
  double reorder_time_s_ = 0.0;
  ordinal_t reordered_bandwidth_ = 0;  // of the host matrix, always int32
  int block_size_ = 1;
  crs_t csr_;
  bsr_t bsr_;
  sell_t sell_;
  ell_t ell_;
  bell_t bell_;
  Index ell_width_ = 0;
  double stored_values_ = 0.0;
  double fill_ratio_ = 1.0;
  double conversion_time_s_ = 0.0;
};

extern template class OperatorT<double, std::int32_t>;
extern template class OperatorT<float, std::int32_t>;
extern template class OperatorT<double, std::int64_t>;
extern template class OperatorT<float, std::int64_t>;
// Mixed precision: float matrix values, double vectors.
extern template class OperatorT<double, std::int32_t, float>;
extern template class OperatorT<double, std::int64_t, float>;

using Operator = OperatorT<scalar_t, ordinal_t>;

}  // namespace slako