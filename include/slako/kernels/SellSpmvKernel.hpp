// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <memory>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/MultiVector.hpp>
#include <slako/kernels/VectorBuffers.hpp>
#include <slako/kernels/WorkSchedule.hpp>

namespace slako {

// y <- A*x on SELL-C-sigma, hand-rolled: KokkosKernels 5.2.2 has no multi-slice
// SELL SpMV (its SellMatrix is a single-slice ELLPACK), so there is nothing to
// compare against inside KokkosKernels and this kernel is SLAKO's own.
//
// One Kokkos thread per slice. A slice is C rows stored column by column, so for
// each column j the C values are contiguous (a plain vector load) and the C
// entries of x are a gather; the C partial sums live in a small local array the
// compiler is free to keep in vector registers. Padding is explicit zeros and is
// multiplied like any entry: it costs bandwidth and arithmetic, which is what
// the format trades against its regularity. With sigma > 1 rows were sorted by
// length inside windows of sigma rows before slicing, so the kernel writes
// y(row_of_slot(slot)): the indirect write is part of the timed kernel, as it
// is in any SELL-C-sigma SpMV that returns y in the matrix's numbering.
//
// Format::Sell, block_size 1. With num_vectors > 1 this is SpMM: the matrix is
// still read once, each slice keeps one partial sum per (row, vector) -- so
// sell_c * num_vectors must not exceed kSellMaxAccumulators -- and X and Y are
// laid out as `vector_layout` says (`right`, row-major, puts the vectors of one
// row side by side, which is what a column-by-column slice wants). Host and
// device execution spaces alike (plain Kokkos, no SIMD types), but only the host
// ones have been run.
// Templated on Scalar and Index like SpmvKernel; see TypeDispatch.hpp.
//
// With `Simd` this is `spmv_sell_simd`: the same format and the same loop shape, but
// each column of a slice is walked with explicit Kokkos::Experimental::simd instead
// of a scalar loop left to the compiler. The C values of a column are contiguous, so
// they are plain SIMD loads (C / lanes of them), and the matching x entries are
// gathers, exactly as in spmv_simd. It needs sell_c to be a multiple of the SIMD
// width (see `simd_width` in the record: 1 means a build without a Kokkos
// architecture flag, and then it is a scalar loop in disguise) and takes one vector.
template <class Scalar, class Index, class Value = Scalar, bool Simd = false>
class SellSpmvKernelT final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index, Value>;
  using vec_t = typename op_t::vec_t;

  std::string name() const override { return Simd ? "spmv_sell_simd" : "spmv_sell"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  op_t op_;
  VectorBuffers<Scalar, Index, Value> buf_;  // x and y, and their permuted copies
  WorkSchedule<Index> sched_;                // how slices are shared between threads
  std::unique_ptr<MultiVectorPath> mv_;      // set iff num_vectors > 1
  Cost cost_;
};

// The two kernels as two-parameter templates, which is what TypeDispatch wants.
template <class Scalar, class Index, class Value = Scalar>
using SellSpmvKernel = SellSpmvKernelT<Scalar, Index, Value, false>;
template <class Scalar, class Index, class Value = Scalar>
using SellSimdSpmvKernel = SellSpmvKernelT<Scalar, Index, Value, true>;

}  // namespace slako
