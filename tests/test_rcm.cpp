// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

// y of a kernel at a given reorder, from the same matrix and seed.
slako::result_view_t run_one(const char* kernel, const slako::MatrixBundle& m,
                             slako::Reorder reorder,
                             std::map<std::string, std::string>* md,
                             slako::Format fmt = slako::Format::Csr, int bs = 1) {
  slako::RunContext ctx;
  ctx.matrix = &m;
  ctx.reorder = reorder;
  ctx.format = fmt;
  ctx.block_size = bs;
  auto k = slako::KernelRegistry::instance().create(kernel);
  k->setup(ctx);
  k->run();
  Kokkos::fence();
  if (md) *md = k->metadata();
  // result() may be a view the kernel owns; copy so it outlives the kernel.
  slako::result_view_t out(Kokkos::view_alloc("out", Kokkos::WithoutInitializing),
                           k->result().size());
  Kokkos::deep_copy(out, k->result());
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // An unstructured FEM operator with an arbitrary numbering: a large
    // bandwidth for RCM to bring down.
    const auto& m = slako::load_matrix_cached(
        "f", "fem_unstructured", {{"n", "1500"}, {"seed", "3"}, {"numbering", "random"}});

    // The whole point of the axis: y comes back in the natural numbering, so a
    // reordered point verifies against the natural one with no special case.
    for (const char* kernel : {"spmv", "spmv_simd"}) {
      std::map<std::string, std::string> md_nat, md_rcm;
      const auto y_nat = run_one(kernel, m, slako::Reorder::Natural, &md_nat);
      const auto y_rcm = run_one(kernel, m, slako::Reorder::Rcm, &md_rcm);
      const auto v = slako::compare(y_rcm, y_nat);
      assert(v.performed && v.rel_2norm < 1e-12);

      // The record says the order was changed, and by how much.
      assert(md_nat.count("reorder_time_s") == 0);
      assert(md_rcm.count("reorder_time_s") == 1);
      assert(std::stoi(md_rcm.at("profile_bandwidth_reordered")) < m.profile_bandwidth);
    }

    // BSR: the ordering is done on the graph of blocks, so blocks move whole.
    // Same y as natural, and the SAME fill ratio -- a per-row ordering would
    // have cut the dense blocks and raised it. Block sizes 8 (one block per
    // cell) and 2 (several blocks per cell) both divide the 8 DOFs per cell of
    // a DG-Q1 operator, whose blocks are dense.
    const auto& dg = slako::load_matrix_cached(
        "dg", "dg_structured", {{"nx", "5"}, {"ny", "5"}, {"nz", "5"}, {"p", "1"}});
    for (int bs : {8, 2}) {
      std::map<std::string, std::string> md_nat, md_rcm;
      const auto y_nat =
          run_one("spmv", dg, slako::Reorder::Natural, &md_nat, slako::Format::Bsr, bs);
      const auto y_rcm =
          run_one("spmv", dg, slako::Reorder::Rcm, &md_rcm, slako::Format::Bsr, bs);
      const auto v = slako::compare(y_rcm, y_nat);
      assert(v.performed && v.rel_2norm < 1e-12);
      assert(md_rcm.at("fill_ratio") == md_nat.at("fill_ratio"));
      assert(md_rcm.at("stored_values") == md_nat.at("stored_values"));
    }
  }
  slako::clear_matrix_cache();
  std::cout << "rcm: ok\n";
  return 0;
}
