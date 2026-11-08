// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <map>
#include <string>

#include <KokkosSparse_BsrMatrix.hpp>
#include <KokkosSparse_CrsMatrix.hpp>
#include <Kokkos_Core.hpp>

#include <slako/core/Result.hpp>
#include <slako/core/Types.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace slako {

// Device-resident operator in one concrete storage format.
//
// Design note: the block size is a RUNTIME value, not a template parameter.
// BsrMatrix carries its block dimension at runtime, so templating on it would
// multiply instantiations (and build time) for no benefit. This is a direct
// consequence of leaning on KokkosKernels rather than hand-rolling containers,
// and it is why V0 needs no compile-time dispatch machinery at all.
//
// The format tag is likewise runtime: the branch is taken once per run() call,
// around a full spmv, so it is unmeasurable.
class Operator {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using device_t = Kokkos::Device<exec_space, exec_space::memory_space>;
  using vec_t = Kokkos::View<scalar_t*, exec_space>;

  using crs_t = KokkosSparse::CrsMatrix<scalar_t, ordinal_t, device_t, void, size_type>;
  // Experimental namespace as of KokkosKernels 5.2.2: the BSR API is not yet
  // stabilised upstream. The alias is confined here, so a namespace move in a
  // later version touches one line of the project.
  using bsr_t = KokkosSparse::Experimental::BsrMatrix<scalar_t, ordinal_t, device_t, void,
                                                      size_type>;

  // Builds the device operator from the host ground truth. Transfer and
  // conversion are timed and exposed through conversion_time_s(): they belong
  // to the setup phase, never to the kernel measurement.
  //
  // With Reorder::Rcm the operator is B = P A P^T for a reverse Cuthill-McKee
  // permutation P of the graph of BLOCKS (block_size rows per vertex; for CSR,
  // block_size is 1 and that is the ordinary row graph). Each block moves
  // whole, so a BSR operator keeps its dense blocks and its fill_ratio. The
  // ordering cost is part of setup: it is in conversion_time_s() and,
  // separately, in reorder_time_s().
  static Operator build(const MatrixBundle&, Format, int block_size,
                        Reorder reorder = Reorder::Natural);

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

  // Empty for Natural; otherwise reorder_time_s and the bandwidth after
  // reordering, for kernels to merge into their record.
  std::map<std::string, std::string> reorder_metadata() const;

  ordinal_t num_rows() const;
  ordinal_t num_cols() const;

  // Values actually stored, structural block zeros included. Traffic is
  // computed from this, useful flops from MatrixBundle::nnz.
  double stored_values() const { return stored_values_; }
  double fill_ratio() const { return fill_ratio_; }  // stored / useful nnz; 1.0 for CSR

  double conversion_time_s() const { return conversion_time_s_; }

  const crs_t& csr() const { return csr_; }
  const bsr_t& bsr() const { return bsr_; }

  // Analytic cost of one spmv over this operator. See Result.hpp for the
  // useful-flops / real-bytes convention.
  Cost spmv_cost(const MatrixBundle&) const;

 private:
  Format format_ = Format::Csr;
  Reorder reorder_ = Reorder::Natural;
  Kokkos::View<ordinal_t*, exec_space> new_of_old_;  // empty for Natural
  double reorder_time_s_ = 0.0;
  ordinal_t reordered_bandwidth_ = 0;
  int block_size_ = 1;
  crs_t csr_;
  bsr_t bsr_;
  double stored_values_ = 0.0;
  double fill_ratio_ = 1.0;
  double conversion_time_s_ = 0.0;
};

}  // namespace slako