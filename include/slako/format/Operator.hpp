// SPDX-License-Identifier: BSD-3-Clause
#pragma once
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

  using crs_t = KokkosSparse::CrsMatrix<scalar_t, ordinal_t, device_t, void, size_type>;
  // Experimental namespace as of KokkosKernels 5.2.1: the BSR API is not yet
  // stabilised upstream. The alias is confined here, so a namespace move in a
  // later version touches one line of the project.
  using bsr_t = KokkosSparse::Experimental::BsrMatrix<scalar_t, ordinal_t, device_t, void,
                                                      size_type>;

  // Builds the device operator from the host ground truth. Transfer and
  // conversion are timed and exposed through conversion_time_s(): they belong
  // to the setup phase, never to the kernel measurement.
  static Operator build(const MatrixBundle&, Format, int block_size);

  Format format() const { return format_; }
  int block_size() const { return block_size_; }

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
  int block_size_ = 1;
  crs_t csr_;
  bsr_t bsr_;
  double stored_values_ = 0.0;
  double fill_ratio_ = 1.0;
  double conversion_time_s_ = 0.0;
};

}  // namespace slako