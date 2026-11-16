// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <memory>

#include <KokkosSparse_spmv.hpp>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>

namespace slako {

// The multi-vector (SpMM) side of SpmvKernel, for one view layout. Created in
// setup() when num_vectors > 1.
class SpmvMultiVector {
 public:
  virtual ~SpmvMultiVector() = default;
  virtual void run() = 0;
  // Column 0 of Y, in the matrix's natural numbering and in fp64: the vector the
  // sweep's single-vector reference is compared with. Before returning it,
  // checks every other column against a single-vector SpMV of the same operator
  // and throws if one differs: the columns of X are independent, so an error
  // that only touches some of them would otherwise go unseen.
  virtual result_view_t result() = 0;
};

// y <- A*x, the reference implementation of the Kernel contract, for values of
// type Scalar and indices of type Index (the `arith` and `index_type` axes).
// The registered kernel is a TypeDispatchedKernel that creates the right
// instantiation in setup(); see TypeDispatch.hpp.
//
// With ctx.num_vectors > 1 this is SpMM: Y = A*X, X and Y being matrices of
// num_vectors columns, handed to KokkosSparse::spmv as rank-2 views. A single
// vector keeps the rank-1 path it always had, so earlier results stay
// comparable. The multi-vector path lives behind SpmvMultiVector (below),
// since its layout is a runtime choice (`vector_layout`) over a compile-time
// view type.
//
// Note how little code there is here: KokkosSparse::spmv dispatches on the
// matrix type, so the CSR and BSR paths share a single body. The framework's
// job is the measurement protocol around the call, not the call itself.
template <class Scalar, class Index>
class SpmvKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index>;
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
  // x_ and y_ are always in the matrix's natural numbering. For a reordered
  // operator, run() works on xp_/yp_ (permuted, filled in setup()) and result()
  // maps yp_ back into y_, outside the timed region.
  vec_t x_, y_;
  vec_t xp_, yp_;
  mutable result_view_t y64_;            // fp64 copy of y_, only used when Scalar != fp64
  std::unique_ptr<SpmvMultiVector> mv_;  // set iff num_vectors > 1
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

}  // namespace slako