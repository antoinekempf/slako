// SPDX-License-Identifier: CeCILL-B
// What verification is allowed to say. A record must never read as verified when
// nothing was compared: a result of the wrong size fails the point, a kernel with
// no output is "not performed" and not "passed", and a reference can name the
// kernel it is taken from.
#include <cassert>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Runner.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

// Does no work and returns a result of a chosen size (0: no output at all).
template <int N>
class FixedResultKernel final : public slako::Kernel {
 public:
  std::string name() const override { return "fixed_result"; }
  void setup(const slako::RunContext&) override {
    if constexpr (N > 0) {
      y_ = slako::result_view_t("y", N);
      Kokkos::deep_copy(y_, 1.0);
    }
  }
  void run() override {}
  slako::Cost cost() const override { return {1.0, 1.0, 1.0}; }
  slako::result_view_t result() const override { return y_; }

 private:
  slako::result_view_t y_;
};

SLAKO_REGISTER(slako::KernelRegistry, "result_wrong_size", "test kernel",
               [] { return std::unique_ptr<slako::Kernel>(new FixedResultKernel<3>()); })
SLAKO_REGISTER(slako::KernelRegistry, "result_none", "test kernel",
               [] { return std::unique_ptr<slako::Kernel>(new FixedResultKernel<0>()); })

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // compare() itself.
    slako::result_view_t a("a", 10), b("b", 10), c("c", 7), none;
    Kokkos::deep_copy(a, 2.0);
    Kokkos::deep_copy(b, 2.0);
    const auto same = slako::compare(a, b);
    assert(same.performed && same.rel_2norm == 0.0);
    assert(!slako::compare(none, b).performed);  // no output: nothing compared
    bool threw = false;
    try {
      slako::compare(c, b);  // wrong size: not a comparison to skip
    } catch (const std::exception& e) {
      threw = std::string(e.what()).find("7 entries") != std::string::npos;
    }
    assert(threw);

    // Through the runner: spmv is the reference; the other two kernels cannot
    // quietly pass.
    const char* path = "tiny_verification.mtx";
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate real general\n16 16 16\n";
      for (int i = 1; i <= 16; ++i) f << i << ' ' << i << " 1.0\n";
    }
    const std::string yaml = std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                             path + R"(}}]
kernels: [result_wrong_size, result_none, spmv]
axes: {format: [csr]}
measure: {warmup: 0, repetitions: 1}
verify: {enabled: true, reference: {kernel: spmv, format: csr}}
)";
    const auto spec = slako::ExperimentSpec::from_string(yaml);
    spec.validate();

    // The reference is spmv although it is listed last.
    const auto sweep = slako::expand(spec);
    assert(sweep.size() == 3);
    assert(sweep[slako::reference_indices(spec, sweep).at("m")].kernel == "spmv");

    std::vector<slako::RunRecord> recs;
    slako::Runner runner(spec, [&](const slako::RunRecord& r) { recs.push_back(r); });
    runner.on_begin = nullptr;
    runner.run(sweep);
    assert(recs.size() == 3);
    for (const auto& r : recs) {
      if (r.kernel == "result_wrong_size") {
        assert(!r.ok);  // the point fails, with the reason
        assert(r.error.find("3 entries") != std::string::npos);
        assert(!r.verification.passed);
      } else if (r.kernel == "result_none") {
        assert(r.ok);
        assert(!r.verification.performed && !r.verification.passed);
      } else {
        assert(r.ok && r.verification.performed && r.verification.passed);
      }
    }

    // Naming a kernel that is not in the sweep is caught by validate().
    threw = false;
    try {
      slako::ExperimentSpec::from_string(std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
                                         path + R"(}}]
kernels: [spmv]
axes: {format: [csr]}
verify: {enabled: true, reference: {kernel: nope, format: csr}}
)")
          .validate();
    } catch (...) {
      threw = true;
    }
    assert(threw);
  }
  slako::clear_matrix_cache();
  std::cout << "verification: ok\n";
  return 0;
}
