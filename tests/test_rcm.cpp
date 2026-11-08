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
    const auto& m = slako::load_matrix_cached(
        "s", "dg_shuffled",
        {{"nx", "5"}, {"ny", "5"}, {"nz", "5"}, {"p", "1"}, {"seed", "3"}});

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

    // BSR + rcm is refused with a clear message, not silently run unordered.
    bool threw = false;
    try {
      run_one("spmv", m, slako::Reorder::Rcm, nullptr, slako::Format::Bsr, 8);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("csr") != std::string::npos;
    }
    assert(threw);
  }
  slako::clear_matrix_cache();
  std::cout << "rcm: ok\n";
  return 0;
}
