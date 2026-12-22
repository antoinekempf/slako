// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>
#include <memory>

#include <KokkosSparse_spmv.hpp>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/MultiVector.hpp>
#include <slako/kernels/VectorBuffers.hpp>

namespace slako {

// y <- A*x, the reference implementation of the Kernel contract, for values of
// type Scalar and indices of type Index (the `arith` and `index_type` axes).
// The registered kernel is a TypeDispatchedKernel that creates the right
// instantiation in setup(); see TypeDispatch.hpp.
//
// With ctx.num_vectors > 1 this is SpMM: Y = A*X, X and Y being matrices of
// num_vectors columns, handed to KokkosSparse::spmv as rank-2 views. A single
// vector keeps the rank-1 path it always had, so earlier results stay
// comparable. The multi-vector path lives behind MultiVectorPath (below),
// since its layout is a runtime choice (`vector_layout`) over a compile-time
// view type.
//
// format=ell is KokkosKernels' SellMatrix, a single-slice ELLPACK. Its SpMV takes
// no handle and no algorithm and is rank-1 only, so that format refuses
// `num_vectors` > 1 and any `spmv_algorithm` but `default` rather than ignore them.
//
// Note how little code there is here: KokkosSparse::spmv dispatches on the
// matrix type, so the CSR and BSR paths share a single body. The framework's
// job is the measurement protocol around the call, not the call itself.
template <class Scalar, class Index, class Value = Scalar>
class SpmvKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index, Value>;
  using vec_t = typename op_t::vec_t;

  std::string name() const override { return "spmv"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  op_t op_;
  VectorBuffers<Scalar, Index, Value> buf_;  // x and y, and their permuted copies
  std::unique_ptr<MultiVectorPath> mv_;      // set iff num_vectors > 1
  Cost cost_;

  // Handles cache the TPL setup and carry the algorithm choice. They are built
  // in setup(): creating one in run() would put handle construction inside the
  // timed region -- a classic and very misleading benchmark bug. One handle
  // per matrix type, since their template parameters differ.
  std::unique_ptr<
      KokkosSparse::SPMVHandle<exec_space, typename op_t::crs_t, vec_t, vec_t>>
      h_csr_;
  std::unique_ptr<
      KokkosSparse::SPMVHandle<exec_space, typename op_t::bsr_t, vec_t, vec_t>>
      h_bsr_;
};

// Instantiated in one source file each: see src/kernels/SpmvKernelImpl.hpp.
extern template class SpmvKernel<double, std::int32_t>;
extern template class SpmvKernel<double, std::int64_t>;
extern template class SpmvKernel<float, std::int32_t>;
extern template class SpmvKernel<float, std::int64_t>;
extern template class SpmvKernel<double, std::int32_t, float>;
extern template class SpmvKernel<double, std::int64_t, float>;

}  // namespace slako