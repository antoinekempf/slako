// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <memory>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>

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
// Format::Sell, block_size 1, one vector only. Host and device execution spaces
// alike (plain Kokkos, no SIMD types), but only the host ones have been run.
// Templated on Scalar and Index like SpmvKernel; see TypeDispatch.hpp.
template <class Scalar, class Index>
class SellSpmvKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index>;
  using vec_t = typename op_t::vec_t;

  std::string name() const override { return "spmv_sell"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  op_t op_;
  // x_/y_ in the matrix's natural numbering; xp_/yp_ when the operator is also
  // symmetrically reordered (the `reorder` axis), as in the other kernels.
  vec_t x_, y_;
  vec_t xp_, yp_;
  mutable result_view_t y64_;
  Cost cost_;
};

}  // namespace slako
