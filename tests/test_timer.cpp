// SPDX-License-Identifier: CeCILL-B
// The cost of timing a run, and measure.batch to amortise it.
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/TimerOverhead.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Reporter.hpp>
#include <slako/engine/Runner.hpp>
#include <slako/kernels/Kernel.hpp>

namespace {

int g_runs = 0;

// A kernel of about half a microsecond that counts how many times it is run: short enough
// that the timer and the fence are a large part of any sample.
class TinyKernel final : public slako::Kernel {
 public:
  std::string name() const override { return "tiny"; }
  void setup(const slako::RunContext&) override { g_runs = 0; }
  void run() override {
    ++g_runs;
    const auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(500);
    while (std::chrono::steady_clock::now() < end) {
    }
  }
  slako::Cost cost() const override { return {1.0, 1.0, 1.0}; }
};

SLAKO_REGISTER(slako::KernelRegistry, "tiny", "test kernel",
               [] { return std::unique_ptr<slako::Kernel>(new TinyKernel()); })

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // --- the overhead -------------------------------------------------------
    const double o = slako::measure_timer_overhead();
    assert(o > 0.0 && o < 1e-3);  // a timer read and a fence: far below a millisecond
    assert(slako::measure_timer_overhead(0) > 0.0);  // samples clamped to 1

    // --- the batch ----------------------------------------------------------
    // overhead 1 us, kernel 1 us, at most 2% overhead: 50 runs per sample.
    assert(slako::choose_batch(1e-6, 1e-6) == 50);
    assert(slako::choose_batch(1e-3, 1e-6) == 1);        // already long: one run
    assert(slako::choose_batch(1e-6, 1e-6, 0.1) == 10);  // the target is a parameter
    assert(slako::choose_batch(1e-9, 1e-6) == 1000);     // clamped
    assert(slako::choose_batch(1e-9, 1e-6, 0.02, 64) == 64);
    assert(slako::choose_batch(2e-6, 1e-6) == 25);
    for (double bad : {0.0, -1.0}) {
      assert(slako::choose_batch(bad, 1e-6) == 1);  // unusable figures: do not guess
      assert(slako::choose_batch(1e-6, bad) == 1);
    }

    // --- the experiment file ------------------------------------------------
    const char* path = "tiny_timer.mtx";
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
kernels: [tiny]
axes: {format: [csr]}
measure: {warmup: 2, repetitions: 7, bandwidth: false, )" +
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
    assert(slako::ExperimentSpec::from_string(yaml("min_time_s: 0")).measure.batch == 1);
    assert(slako::ExperimentSpec::from_string(yaml("batch: 25")).measure.batch == 25);
    assert(slako::ExperimentSpec::from_string(yaml("batch: auto")).measure.batch == 0);
    assert(rejects("batch: two"));
    assert(rejects("batch: -3"));
    assert(rejects("batch: 5, flush_cache: true"));  // flush acts between runs
    assert(!rejects("batch: 1, flush_cache: true"));

    // --- the runner ---------------------------------------------------------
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

    // A fixed batch: warmup 2 + 7 samples of 10 runs, the sample being the time of ONE
    // run.
    auto r = measure("batch: 10");
    assert(g_runs == 2 + 7 * 10);
    assert(r.samples.n() == 7 && r.batch == 10 && r.notes.at("batch") == "10");
    assert(r.timer_overhead_s > 0.0);
    // ~0.5 us per run: a sample that forgot to divide by the batch would be ~5 us
    assert(r.samples.median() > 0.0 && r.samples.median() < 3e-6);

    // Alone, a run this short is mostly the cost of timing it, and the record says so.
    r = measure("batch: 1");
    assert(r.batch == 1 && g_runs == 2 + 7);
    assert(r.notes.count("short_kernel") == 1);
    assert(slako::DerivedMetrics::from(r, "median").timer_overhead_fraction > 0.05);

    // auto: the count is chosen from a short timing of the kernel, and the overhead falls
    // under the threshold (it was over it with one run per sample).
    r = measure("batch: auto");
    assert(r.batch > 1);
    assert(g_runs == 2 + 3 + 7 * r.batch);  // warmup, 3 probe runs, then the samples
    assert(r.notes.count("short_kernel") == 0);
    assert(slako::DerivedMetrics::from(r, "median").timer_overhead_fraction < 0.05);

    // --- the record and the table -------------------------------------------
    {
      slako::RunRecord rec;
      rec.ok = true;
      rec.cost = {1e6, 2e7, 4e7};
      for (int i = 0; i < 9; ++i) rec.samples.add(1e-3);
      rec.batch = 4;
      rec.timer_overhead_s = 5e-7;
      const auto d = slako::DerivedMetrics::from(rec, "median");
      assert(std::abs(d.timer_overhead_fraction - 5e-7 / (4 * 1e-3)) < 1e-12);

      const char* out_path = "timer_records.jsonl";
      std::remove(out_path);
      {
        auto rep = slako::make_jsonl_reporter(out_path);
        rep->write(rec);
        rep->finish();
      }
      std::ifstream in(out_path);
      std::string line;
      std::getline(in, line);
      assert(line.find("\"batch\":4") != std::string::npos);
      assert(line.find("\"timer_overhead_s\"") != std::string::npos);

      // The table marks a point whose timing is a visible part of it.
      slako::RunRecord shortr = rec;
      shortr.samples = {};
      for (int i = 0; i < 9; ++i) shortr.samples.add(1e-6);
      shortr.batch = 1;
      shortr.timer_overhead_s = 5e-7;  // half of every sample
      std::ostringstream table;
      {
        auto con = slako::make_console_reporter(table);
        con->write(rec);
        con->write(shortr);
        con->finish();
      }
      const std::string t = table.str();
      assert(t.find("0.001!") != std::string::npos);  // the short one: 1e-6 s = 0.001 ms
      assert(t.find("1.000!") == std::string::npos);  // the long one is not marked
      assert(t.find("1.000 ") != std::string::npos);
    }
  }
  slako::clear_matrix_cache();
  std::cout << "timer: ok\n";
  return 0;
}
