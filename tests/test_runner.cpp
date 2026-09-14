// SPDX-License-Identifier: BSD-3-Clause
// build_context() is kept out of Runner specifically so it is testable
// without running a kernel (see engine/Runner.hpp) -- this is that test.
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Runner.hpp>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    const char* path = "tiny_runner.mtx";
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate real general\n4 4 4\n";
      for (int i = 1; i <= 4; ++i) f << i << ' ' << i << " 1.0\n";
    }

    const std::string yaml = std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                             path + R"(}}]
kernels: [{name: spmv, params: {tile: "8"}}]
axes: {format: [csr], block_size: [1]}
verify: {enabled: true, reference: {format: csr, block_size: 1}}
)";
    const auto spec = slako::ExperimentSpec::from_string(yaml);
    spec.validate();
    const auto sweep = slako::expand(spec);
    assert(sweep.size() == 1);

    // A kernel-specific param makes it all the way from YAML to RunContext,
    // untouched and uninterpreted by anything between the two.
    const auto ctx = slako::build_context(spec, sweep[0]);
    assert(ctx.options.at("tile") == "8");
    assert(ctx.matrix != nullptr && ctx.matrix->rows == 4);

    // Short form (`kernels: [spmv]`) must still build a context, with an
    // empty options map rather than a missing kernel error.
    const auto short_form = slako::ExperimentSpec::from_string(std::string(R"(
schema: slako/experiment/v1
name: t2
matrices: [{id: m, source: matrix_market, params: {path: )") + path +
                                                               R"(}}]
kernels: [spmv]
axes: {format: [csr], block_size: [1]}
verify: {enabled: true, reference: {format: csr, block_size: 1}}
)");
    short_form.validate();
    const auto sweep2 = slako::expand(short_form);
    const auto ctx2 = slako::build_context(short_form, sweep2[0]);
    assert(ctx2.options.empty());

    // An unregistered kernel name reaching build_context (can't happen via
    // validate() + expand(), but build_context() is a public entry point on
    // its own) must fail clearly rather than dereference a null entry.
    auto bad_spec = spec;
    auto bad_sweep = sweep;
    bad_sweep[0].kernel = "nope";
    bool threw = false;
    try {
      slako::build_context(bad_spec, bad_sweep[0]);
    } catch (...) {
      threw = true;
    }
    assert(threw);
  }
  slako::clear_matrix_cache();
  std::cout << "runner: ok\n";
  return 0;
}
