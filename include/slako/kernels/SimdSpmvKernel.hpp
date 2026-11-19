// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <memory>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/MultiVector.hpp>
#include <slako/kernels/VectorBuffers.hpp>
#include <slako/kernels/WorkSchedule.hpp>

namespace slako {

// y <- A*x on CSR, hand-rolled with Kokkos::Experimental::simd instead of
// KokkosSparse::spmv. KokkosKernels' native SpMV kernels are scalar loops
// (relying on the compiler to auto-vectorize) or a TPL call, so this kernel
// exists to give that comparison a second, independent data point on the same
// matrix, with the same verification and provenance as `spmv`. As far as we
// know KokkosKernels has no SIMD-explicit SpMV; check upstream before quoting
// that.
//
// One Kokkos thread per row. Within a row, walks the nonzeros
// Kokkos::Experimental::simd<scalar_t>::size() at a time: the row's `values`
// are contiguous (a plain load), the corresponding `x` entries are not
// (column indices aren't contiguous -- a gather). A scalar tail handles a
// row whose nnz isn't a multiple of the width. See metadata()'s
// `simd_width`: the width Kokkos actually picked for THIS build is reported
// on every record, because it can silently be 1: a Kokkos built without a
// `Kokkos_ARCH_*` flag (e.g. `-DKokkos_ARCH_NATIVE=ON`) degrades this kernel to
// a correct but non-vectorized scalar loop, which makes any comparison against
// `spmv` meaningless unless the reader knows. Check `simd_width` before
// quoting a number.
//
// With num_vectors > 1 this is SpMM, in one pass over the matrix: a row's
// nonzeros are walked once and each SIMD block of them updates one accumulator
// per vector (at most kSimdMaxVectors of them), the gather for vector q reading
// x(col, q) from X laid out as `vector_layout` says.
//
// CSR, block_size=1 only. A block-SIMD (BSR) variant is a separate,
// larger exercise (SIMD across dense b×b blocks rather than across ragged
// row nonzeros) -- left for later rather than folded in here.
//
// Templated on Scalar and Index like SpmvKernel (the registered kernel is a
// TypeDispatchedKernel). The SIMD width is per scalar type: `simd_width` in the
// record is the one this point ran with, so an fp32 point reports twice the
// lanes of an fp64 one where the hardware allows.
//
// Host execution spaces only (Serial, OpenMP): Kokkos::Experimental::reduce
// and gather are used inside the parallel loop, and this kernel has not been
// built or run against a device backend (CUDA, HIP, SYCL). See README's
// Scope section.
template <class Scalar, class Index, class Value = Scalar>
class SimdSpmvKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index, Value>;
  using vec_t = typename op_t::vec_t;

  std::string name() const override { return "spmv_simd"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  op_t op_;
  VectorBuffers<Scalar, Index, Value> buf_;  // x and y, and their permuted copies
  WorkSchedule<Index> sched_;                // how rows are shared between threads
  std::unique_ptr<MultiVectorPath> mv_;      // set iff num_vectors > 1
  Cost cost_;
};

}  // namespace slako
