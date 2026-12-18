// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <map>
#include <string>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/VectorBuffers.hpp>

namespace slako {

// Unpreconditioned CG on A x = b, a fixed number of iterations, x0 = 0.
//
// One class for every variant: SpmvPolicy supplies the A*p product (and the
// format it needs), and nothing else differs, so the variants are compared on
// the SpMV alone. The BLAS-1 operations are the shared ones of CgBlas.hpp.
//
// A SpmvPolicy provides:
//   static constexpr const char* kName;   registered kernel name
//   static constexpr Format kFormat;      format the policy applies to
//   void setup(const op_t&, const RunContext&);   built outside the timed region
//   void apply(const op_t&, const vec_t& p, const vec_t& ap);   ap = A p
//
// The right-hand side b is the random vector of VectorBuffers (same seed rule
// as every other kernel). The matrix is the synthetic DG-shaped one: SPD, with
// a small condition number, so about 20 iterations reach rounding level. Only
// the time per iteration is meaningful; the iteration count is not.
//
// run() restarts from x = 0 on every call (the engine repeats it).
template <class Scalar, class Index, class Value,
          template <class, class, class> class SpmvPolicy>
class CgKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index, Value>;
  using vec_t = typename op_t::vec_t;

  std::string name() const override { return SpmvPolicy<Scalar, Index, Value>::kName; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  op_t op_;
  VectorBuffers<Scalar, Index, Value> buf_;  // x() is the right-hand side b
  SpmvPolicy<Scalar, Index, Value> spmv_;
  vec_t sol_, r_, p_, ap_;                   // x, r, p, A p
  int iters_ = 20;
  double rel_residual_ = 0.0;                // ||r|| / ||b|| after the last run()
  mutable result_view_t sol64_;              // fp64 copy of sol_, if Scalar != fp64
  Cost cost_;
};

}  // namespace slako
