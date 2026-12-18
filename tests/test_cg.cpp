// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <iostream>
#include <memory>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/kernels/Kernel.hpp>

using slako::Format;
using slako::Schedule;

namespace {

std::unique_ptr<slako::Kernel> run_point(const char* kernel,
                                         const slako::RunContext& ctx) {
  auto k = slako::KernelRegistry::instance().create(kernel);
  k->setup(ctx);
  k->run();
  Kokkos::fence();
  return k;
}

bool setup_throws(const char* kernel, const slako::RunContext& ctx) {
  auto k = slako::KernelRegistry::instance().create(kernel);
  try {
    k->setup(ctx);
  } catch (...) {
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    const auto& m = slako::load_matrix_cached(
        "dg_q1", "dg_structured", {{"nx", "3"}, {"ny", "3"}, {"nz", "3"}, {"p", "1"}});
    slako::RunContext csr;
    csr.matrix = &m;
    slako::RunContext bsr = csr;
    bsr.format = Format::Bsr;
    bsr.block_size = 8;

    const auto ref = run_point("cg_csr", csr);
    const auto ref_meta = ref->metadata();
    assert(ref_meta.at("cg_iters") == "20");
    // The residual must have gone down: CG ran, on an operator it converges on.
    assert(std::stod(ref_meta.at("cg_rel_residual")) < 1e-3);

    // Running twice gives the same answer: run() restarts from x = 0.
    {
      auto again = slako::KernelRegistry::instance().create("cg_csr");
      again->setup(csr);
      again->run();
      again->run();
      Kokkos::fence();
      const auto v = slako::compare(again->result(), ref->result());
      assert(v.performed && v.rel_2norm == 0.0);
    }

    // Every SpMV policy solves the same system: same iterate up to rounding.
    for (const char* name : {"cg_bsr", "cg_bsr_simd", "cg_bsr_scalar"}) {
      slako::RunContext ctx = bsr;
      if (std::string(name) == "cg_bsr_simd") {
        // A native width wider than the block is refused; the scalar ABI always runs.
        try {
          run_point(name, ctx);
        } catch (const std::exception& e) {
          assert(std::string(e.what()).find("simd_width") != std::string::npos);
          continue;
        }
      }
      const auto k = run_point(name, ctx);
      const auto v = slako::compare(k->result(), ref->result());
      assert(v.performed && v.rel_2norm < 1e-10);
      const auto meta = k->metadata();
      if (std::string(name) != "cg_bsr") {
        assert(meta.at("block_layout") == "column_major");
        assert(std::stoi(meta.at("simd_width")) >= 1);
        assert(meta.at("schedule") == "static");
      }
      if (std::string(name) == "cg_bsr_scalar") assert(meta.at("simd_width") == "1");
    }

    // The hand-rolled SpMV honours the schedule axis.
    {
      slako::RunContext ctx = bsr;
      ctx.schedule = Schedule::Balanced;
      const auto k = run_point("cg_bsr_scalar", ctx);
      const auto v = slako::compare(k->result(), ref->result());
      assert(v.performed && v.rel_2norm < 1e-10);
      assert(k->metadata().at("schedule") == "balanced");
    }

    // The iteration count is a kernel parameter.
    {
      slako::RunContext ctx = csr;
      ctx.options = {{"iters", "5"}};
      const auto k = run_point("cg_csr", ctx);
      assert(k->metadata().at("cg_iters") == "5");
      assert(k->cost().flops < ref->cost().flops);
    }

    // Refusals, in setup().
    assert(setup_throws("cg_csr", bsr));  // wrong format
    assert(setup_throws("cg_bsr", csr));
    {
      slako::RunContext ctx = csr;  // KokkosKernels picks its own schedule
      ctx.schedule = Schedule::Dynamic;
      assert(setup_throws("cg_csr", ctx));
      ctx = bsr;
      ctx.schedule = Schedule::Dynamic;
      assert(setup_throws("cg_bsr", ctx));
    }
    {
      slako::RunContext ctx = csr;
      ctx.num_vectors = 2;
      assert(setup_throws("cg_csr", ctx));
      ctx = csr;
      ctx.options = {{"iters", "0"}};
      assert(setup_throws("cg_csr", ctx));
    }
  }
  slako::clear_matrix_cache();
  std::cout << "cg: ok\n";
  return 0;
}
