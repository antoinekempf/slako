// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <memory>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/VectorBuffers.hpp>
#include <slako/kernels/WorkSchedule.hpp>

namespace slako {

// y <- A*x on BSR with dense b x b blocks, hand-rolled with
// Kokkos::Experimental::simd. SIMD runs ACROSS THE ROWS of a block: setup()
// repacks every block column-major, so one block column is a contiguous
// vector of b values, multiplied by the broadcast x entry of that column.
// One accumulator per block column keeps the FMA chains independent; they are
// summed once per block row. No gather, no horizontal reduction per block.
//
// The repack is part of the optimization, not of the matrix: it is timed in
// setup() and reported as `repack_time_s`, never inside run().
//
// Host execution spaces only (same scope as spmv_simd).
template <class Scalar, class Index, class Value = Scalar>
class SimdBsrSpmvKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index, Value>;
  using vec_t = typename op_t::vec_t;
  using vals_t = Kokkos::View<Value*, exec_space>;
  bool scalar_abi_ = false;                  // params {abi: scalar}: one lane instead of the native width

  std::string name() const override { return "spmv_bsr_simd"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  op_t op_;
  VectorBuffers<Scalar, Index, Value> buf_;  // x and y
  WorkSchedule<Index> sched_;                // block rows shared between threads
  vals_t vals_cm_;                           // nnzb * b * b, column-major blocks
  double repack_time_s_ = 0.0;
  Cost cost_;
};

}  // namespace slako
