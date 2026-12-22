// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <map>
#include <string>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/VectorBuffers.hpp>

namespace slako {

// y <- A*x on block ELLPACK (format=bell, see OperatorT::bell_t), hand-rolled: one
// column index per block like BSR, the regular column-by-column access of ELLPACK.
// Written for GPUs; it runs, and is tested, on every execution space.
//
// Two kernels:
//   spmv_bell       flat: one thread per row, nothing else.
//   spmv_bell_team  teams of `params: {team_cells: N}` block rows (default 64): the team
//                   first copies the x entries its rows need to scratch memory, once per
//                   block row, then each of its threads takes one row. The rows of a
//                   block row read the same x.
//
// The loop over a block's columns is unrolled at compile time for the block sizes of
// with_bell_block() and runs on a runtime bound for any other; `block_unrolled` in the
// record says which. One vector only.
template <class Scalar, class Index, class Value, bool Team>
class BellSpmvKernel final : public Kernel {
 public:
  using op_t = OperatorT<Scalar, Index, Value>;

  std::string name() const override { return Team ? "spmv_bell_team" : "spmv_bell"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  op_t op_;
  VectorBuffers<Scalar, Index, Value> buf_;  // x and y
  int team_cells_ = 0;                       // 0: flat
  Cost cost_;
};

}  // namespace slako
