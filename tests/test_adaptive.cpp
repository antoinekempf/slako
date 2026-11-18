// SPDX-License-Identifier: CeCILL-B
// The confidence interval of the median, and measuring until it is tight enough.
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Samples.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Reporter.hpp>
#include <slako/engine/Runner.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

// A kernel that takes between 60 and 140 microseconds, in a fixed pseudo-random pattern.
// The jitter is deliberate: with a constant duration the timer's resolution makes many
// samples identical, the interval has width zero, and any target is then (rightly) met.
class SpinKernel final : public slako::Kernel {
 public:
  std::string name() const override { return "spin"; }
  void setup(const slako::RunContext&) override {}
  void run() override {
    const auto micros = 60 + static_cast<int>((calls_++ * 7919u) % 80u);
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(micros);
    while (std::chrono::steady_clock::now() < end) {
    }
  }
  slako::Cost cost() const override { return {1.0, 1.0, 1.0}; }

 private:
  unsigned calls_ = 0;
};

SLAKO_REGISTER(slako::KernelRegistry, "spin", "test kernel",
               [] { return std::unique_ptr<slako::Kernel>(new SpinKernel()); })

slako::Samples from(const std::vector<double>& v) {
  slako::Samples s;
  for (double x : v) s.add(x);
  return s;
}

std::vector<double> ramp(int n) {
  std::vector<double> v;
  for (int i = 1; i <= n; ++i) v.push_back(i);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // --- the interval, exactly ----------------------------------------------
    // n = 10: P(Bin(10, 1/2) <= 1) = 11/1024 <= 2.5% but P(<= 2) = 56/1024 is not, so
    // the interval is x(2) .. x(9), with coverage 1 - 2 * 11/1024.
    auto ci = from(ramp(10)).median_interval();
    assert(ci.lo == 2.0 && ci.hi == 9.0);
    assert(std::abs(ci.coverage - (1.0 - 2.0 * 11.0 / 1024.0)) < 1e-12);
    // n = 100: the classic ranks 40 and 61.
    ci = from(ramp(100)).median_interval();
    assert(ci.lo == 40.0 && ci.hi == 61.0);
    assert(ci.coverage > 0.9647 && ci.coverage < 0.9649);
    // Too few samples for 95%: [min, max], with the coverage it really has.
    ci = from(ramp(5)).median_interval();
    assert(ci.lo == 1.0 && ci.hi == 5.0);
    assert(std::abs(ci.coverage - 0.9375) < 1e-12);
    ci = from(ramp(2)).median_interval();
    assert(ci.lo == 1.0 && ci.hi == 2.0 && std::abs(ci.coverage - 0.5) < 1e-12);
    assert(from(ramp(1)).median_interval().coverage == 0.0);  // says nothing
    assert(slako::Samples{}.median_interval().coverage == 0.0);
    // From six samples on, 95% is reached; the order of the input does not matter.
    for (int n : {6, 7, 20, 51, 300})
      assert(from(ramp(n)).median_interval().coverage >= 0.95);
    auto shuffled = ramp(31);
    std::mt19937_64 mix(3);
    for (std::size_t i = shuffled.size(); i > 1; --i)
      std::swap(shuffled[i - 1], shuffled[mix() % i]);
    assert(from(shuffled).median_interval().lo == from(ramp(31)).median_interval().lo);
    // The confidence is a parameter.
    const auto wide = from(ramp(100)).median_interval(0.99);
    const auto narrow = from(ramp(100)).median_interval(0.80);
    assert(wide.hi - wide.lo > narrow.hi - narrow.lo);
    // Large n does not overflow or underflow the binomial terms.
    ci = from(ramp(100000)).median_interval();
    assert(ci.lo > 49000 && ci.hi < 51000 && ci.coverage >= 0.95);

    // --- ...and it really covers the median ---------------------------------
    // Times are skewed. Exponential(1), whose median is ln 2: over many samples of 30
    // the interval must contain it in at least 95% of them (it is a guarantee, not an
    // approximation, so a little above in practice). Deterministic, from the raw
    // output of mt19937_64.
    std::mt19937_64 rng(20260825);
    int covered = 0;
    const int trials = 4000;
    for (int t = 0; t < trials; ++t) {
      slako::Samples s;
      for (int i = 0; i < 30; ++i) {
        const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
        s.add(-std::log(1.0 - u));
      }
      const auto c = s.median_interval();
      if (c.lo <= std::log(2.0) && std::log(2.0) <= c.hi) ++covered;
    }
    assert(covered >= static_cast<int>(0.94 * trials));

    // --- in the record and the table ----------------------------------------
    slako::RunRecord rec;
    rec.ok = true;
    rec.cost = {1e6, 2e7, 4e7};
    for (int i = 1; i <= 21; ++i)
      rec.samples.add(1e-3 * (1.0 + 0.01 * (i - 11)));  // 1 ms +-10%
    const auto d = slako::DerivedMetrics::from(rec, "median");
    assert(d.ci95_coverage >= 0.95 && d.time_ci95_lo_s < d.time_s &&
           d.time_s < d.time_ci95_hi_s);
    assert(std::abs(d.ci95_rel_halfwidth -
                    (d.time_ci95_hi_s - d.time_ci95_lo_s) / 2 / d.time_s) < 1e-12);
    {
      const char* path = "adaptive_records.jsonl";
      std::remove(path);
      {
        auto rep = slako::make_jsonl_reporter(path);
        rep->write(rec);
        rep->finish();
      }
      std::ifstream in(path);
      std::string line;
      std::getline(in, line);
      assert(line.find("\"time_ci95_lo_s\"") != std::string::npos);
      assert(line.find("\"ci95_rel_halfwidth\"") != std::string::npos);
      assert(line.find("\"ci95_coverage\"") != std::string::npos);

      slako::RunRecord few = rec;
      few.samples = from({1e-3, 1.1e-3, 0.9e-3, 1.05e-3, 0.95e-3});  // 5: 93.75%
      slako::RunRecord one = rec;
      one.samples = from({1e-3});
      std::ostringstream table;
      {
        auto con = slako::make_console_reporter(table);
        con->write(rec);
        con->write(few);
        con->write(one);
        con->finish();
      }
      const std::string t = table.str();
      assert(t.find("ci95%") != std::string::npos);
      assert(t.find("*") !=
             std::string::npos);  // the 5-sample row says its interval is short of 95%
    }

    // --- the experiment file ------------------------------------------------
    const char* path = "tiny_adaptive.mtx";
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate real general\n4 4 4\n";
      for (int i = 1; i <= 4; ++i) f << i << ' ' << i << " 1.0\n";
    }
    auto yaml = [&](const std::string& measure) {
      return std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
             path + R"(}}]
kernels: [spin]
axes: {format: [csr]}
measure: {warmup: 0, bandwidth: false, )" +
             measure + R"(}
verify: {enabled: false}
)";
    };
    auto rejects = [&](const std::string& measure) {
      try {
        slako::ExperimentSpec::from_string(yaml(measure)).validate();
      } catch (...) {
        return true;
      }
      return false;
    };
    assert(slako::ExperimentSpec::from_string(yaml("repetitions: 5")).measure.target_ci ==
           0.0);
    assert(!rejects("repetitions: 5, target_ci: 0.02, max_repetitions: 200"));
    assert(rejects("target_ci: -0.1"));
    assert(rejects("target_ci: 1.0"));
    assert(
        rejects("repetitions: 50, target_ci: 0.02, max_repetitions: 10"));  // max below
                                                                            // the minimum
    assert(!rejects(
        "repetitions: 50, max_repetitions: 10"));  // only matters when target_ci is set

    // --- measuring until it is tight enough ---------------------------------
    auto measure = [&](const std::string& m) {
      const auto spec = slako::ExperimentSpec::from_string(yaml(m));
      spec.validate();
      std::vector<slako::RunRecord> out;
      slako::Runner runner(spec, [&](const slako::RunRecord& r) { out.push_back(r); });
      runner.on_begin = nullptr;
      runner.run(slako::expand(spec));
      assert(out.size() == 1 && out[0].ok);
      return out[0];
    };

    // Off: exactly `repetitions`, as before.
    auto r = measure("repetitions: 7");
    assert(r.samples.n() == 7 && r.notes.at("stop_reason") == "repetitions");

    // A target that is easy (the jitter is +-40%, the target 50%): it stops as soon as
    // 95% is possible and the check runs, well short of the maximum.
    r = measure("repetitions: 5, target_ci: 0.5, max_repetitions: 200");
    assert(r.notes.at("stop_reason") == "target_ci");
    assert(r.samples.n() >= 6 && r.samples.n() <= 40);
    assert(r.samples.median_interval().coverage >= 0.95);

    // A target no jittery timing can meet: it stops at the maximum, and says so.
    r = measure("repetitions: 5, target_ci: 1.0e-12, max_repetitions: 30");
    assert(r.samples.n() == 30 && r.notes.at("stop_reason") == "max_repetitions");

    // min_time_s still counts: the measurement does not stop before it.
    r = measure(
        "repetitions: 5, min_time_s: 0.02, target_ci: 0.5, max_repetitions: 100000");
    assert(r.samples.n() > 50 &&
           r.notes.at("stop_reason") == "target_ci");  // ~0.02 s / 100 us

    // The timeout wins over everything, and is recorded as before.
    r = measure(
        "repetitions: 5, timeout_s: 1.0e-9, target_ci: 1.0e-12, max_repetitions: 100000");
    assert(r.notes.at("stop_reason") == "timeout" && r.notes.count("truncated") == 1);
    assert(r.samples.n() == 1);
  }
  slako::clear_matrix_cache();
  std::cout << "adaptive: ok\n";
  return 0;
}
