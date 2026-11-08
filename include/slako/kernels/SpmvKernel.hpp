// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <memory>

#include <KokkosSparse_spmv.hpp>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>

namespace slako {

// y <- A*x, the reference implementation of the Kernel contract.
//
// Note how little code there is here: KokkosSparse::spmv dispatches on the
// matrix type, so the CSR and BSR paths share a single body. The framework's
// job is the measurement protocol around the call, not the call itself.
class SpmvKernel final : public Kernel {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using vec_t = Kokkos::View<scalar_t*, exec_space>;

  std::string name() const override { return "spmv"; }

  void setup(const RunContext&) override;
  void run() override;
  Cost cost() const override { return cost_; }
  result_view_t result() const override;
  std::map<std::string, std::string> metadata() const override;

 private:
  RunContext ctx_;
  Operator op_;
  // x_ and y_ are always in the matrix's natural numbering. For a reordered
  // operator, run() works on xp_/yp_ (permuted, filled in setup()) and result()
  // maps yp_ back into y_, outside the timed region.
  vec_t x_, y_;
  vec_t xp_, yp_;
  Cost cost_;

  // Handles cache the TPL setup and carry the algorithm choice. They are built
  // in setup(): creating one in run() would put handle construction inside the
  // timed region -- a classic and very misleading benchmark bug. One handle
  // per matrix type, since their template parameters differ.
  std::unique_ptr<KokkosSparse::SPMVHandle<exec_space, Operator::crs_t, vec_t, vec_t>>
      h_csr_;
  std::unique_ptr<KokkosSparse::SPMVHandle<exec_space, Operator::bsr_t, vec_t, vec_t>>
      h_bsr_;
};

}  // namespace slako