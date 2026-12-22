// SPDX-License-Identifier: CeCILL-B
// The memory-bandwidth ceiling: measured, recorded, and turned into a fraction.
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Bandwidth.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Reporter.hpp>
#include <slako/engine/Runner.hpp>
#include <slako/kernels/KernelUtil.hpp>

namespace {

slako::RunRecord record_at(double seconds, double bytes_min, double bytes_max,
                           double read_gbps) {
  slako::RunRecord r;
  r.ok = true;
  r.samples.add(seconds);
  r.cost = {1e6, bytes_min, bytes_max};
  if (read_gbps > 0) r.bandwidth = {{"read_gbps", read_gbps}};
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // --- the measurement ----------------------------------------------------
    const auto bw = slako::measure_bandwidth(std::size_t(8) << 20, 3);
    assert(bw.measured() && bw.read_gbps > 0.01 && bw.triad_gbps > 0.01);
    assert(bw.read_gbps < 1e5 && bw.triad_gbps < 1e5);  // GB/s, not nonsense
    // Pure reads are at least in the same league as the triad, which moves three
    // arrays. A reduction made of one chain of dependent additions is latency-bound and
    // lands far below it (a tenth, on one core): that is not a bandwidth measurement.
    // On a GPU, launching a reduction and fetching its result costs as much as reading
    // tens of MiB: arrays large enough for that not to count.
    const auto big =
        slako::measure_bandwidth(std::size_t(slako::kOnGpu ? 1024 : 32) << 20, 3);
    assert(big.read_gbps > 0.3 * big.triad_gbps);
    assert(bw.array_bytes == double(std::size_t(8) << 20));
    assert(bw.concurrency ==
           static_cast<int>(Kokkos::DefaultExecutionSpace().concurrency()));
    assert(slako::measure_bandwidth(std::size_t(1) << 20, 0)
               .measured());  // repeats clamped to 1
    assert(slako::default_bandwidth_array_bytes() >= (std::size_t(128) << 20));
    const auto m = bw.as_map();
    assert(m.count("read_gbps") && m.count("triad_gbps") && m.count("array_bytes") &&
           m.count("concurrency"));
    assert(!slako::BandwidthCeiling{}.measured());

    // --- the end-of-run comparison ------------------------------------------
    slako::BandwidthCeiling a, b;
    a.read_gbps = 50.0;
    b.read_gbps = 48.0;
    assert(slako::bandwidth_warning(a, b).empty());  // within 10%
    b.read_gbps = 40.0;
    const auto w = slako::bandwidth_warning(a, b);
    assert(w.find("50.0") != std::string::npos && w.find("40.0") != std::string::npos);
    assert(slako::bandwidth_warning(a, b, 0.7).empty());  // the ratio is a parameter
    assert(
        slako::bandwidth_warning(slako::BandwidthCeiling{}, b).empty());  // not measured
    assert(slako::bandwidth_warning(a, slako::BandwidthCeiling{}).empty());

    // --- the fractions ------------------------------------------------------
    // 1 ms, 20 MB and 40 MB moved: 20 and 40 GB/s, against 80 GB/s of ceiling.
    const auto with =
        slako::DerivedMetrics::from(record_at(1e-3, 2e7, 4e7, 80.0), "median");
    assert(with.gbps_min > 19.99 && with.gbps_min < 20.01);
    assert(with.read_bw_fraction_lo > 0.2499 && with.read_bw_fraction_lo < 0.2501);
    assert(with.read_bw_fraction_hi > 0.4999 && with.read_bw_fraction_hi < 0.5001);
    const auto without =
        slako::DerivedMetrics::from(record_at(1e-3, 2e7, 4e7, 0.0), "median");
    assert(without.read_bw_fraction_lo == 0.0 && without.read_bw_fraction_hi == 0.0);
    // Above 1: the data came from cache (a cache-resident matrix); said as it is.
    assert(slako::DerivedMetrics::from(record_at(1e-3, 2e7, 4e7, 10.0), "median")
               .read_bw_fraction_hi > 1.0);

    // --- the record and the table -------------------------------------------
    {
      const char* path = "bandwidth_records.jsonl";
      std::remove(path);
      {
        auto rep = slako::make_jsonl_reporter(path);
        rep->write(record_at(1e-3, 2e7, 4e7, 80.0));
        rep->write(record_at(1e-3, 2e7, 4e7, 0.0));
        rep->finish();
      }
      std::ifstream in(path);
      std::string with_line, without_line;
      std::getline(in, with_line);
      std::getline(in, without_line);
      assert(with_line.find("\"bandwidth\":{") != std::string::npos);
      assert(with_line.find("\"read_gbps\":80.0") != std::string::npos);
      assert(with_line.find("read_bw_fraction_lo") != std::string::npos);
      assert(without_line.find("\"bandwidth\"") ==
             std::string::npos);  // absent, not zero
      assert(without_line.find("read_bw_fraction") == std::string::npos);

      std::ostringstream table;
      {
        auto con = slako::make_console_reporter(table);
        con->write(record_at(1e-3, 2e7, 4e7, 80.0));
        con->write(record_at(1e-3, 2e7, 4e7, 0.0));
        con->finish();
      }
      const std::string t = table.str();
      assert(t.find("bw%") != std::string::npos);
      assert(t.find("25-50") != std::string::npos);  // lo-hi, in percent
    }

    // --- the run ------------------------------------------------------------
    const char* path = "tiny_bandwidth.mtx";
    {
      std::ofstream f(path);
      f << "%%MatrixMarket matrix coordinate real general\n16 16 16\n";
      for (int i = 1; i <= 16; ++i) f << i << ' ' << i << " 1.0\n";
    }
    auto yaml = [&](const std::string& measure) {
      return std::string(R"(
schema: slako/experiment/v1
name: t
matrices: [{id: m, source: matrix_market, params: {path: )") +
             path + R"(}}]
kernels: [spmv]
axes: {format: [csr]}
measure: {warmup: 0, repetitions: 1, )" +
             measure + R"(}
verify: {enabled: true, reference: {format: csr}}
)";
    };
    auto run = [&](const std::string& measure, slako::BandwidthCeiling* ceiling) {
      const auto spec = slako::ExperimentSpec::from_string(yaml(measure));
      spec.validate();
      std::vector<slako::RunRecord> out;
      slako::Runner runner(spec, [&](const slako::RunRecord& r) { out.push_back(r); });
      runner.on_begin = nullptr;
      runner.run(slako::expand(spec));
      if (ceiling) *ceiling = runner.bandwidth();
      return out;
    };

    slako::BandwidthCeiling c;
    const auto on = run("bandwidth: true, bandwidth_array_mib: 4", &c);
    assert(c.measured() && c.array_bytes == double(std::size_t(4) << 20));
    assert(on.size() == 1 && on[0].ok);
    assert(on[0].bandwidth.at("read_gbps") ==
           c.read_gbps);  // the run's ceiling, in every record
    assert(on[0].bandwidth.at("array_bytes") == double(std::size_t(4) << 20));

    slako::BandwidthCeiling none;
    const auto off = run("bandwidth: false", &none);
    assert(!none.measured() && off[0].bandwidth.empty());

    // Default: on.
    assert(slako::ExperimentSpec::from_string(yaml("warmup: 0")).measure.bandwidth);

    bool threw = false;
    try {
      slako::ExperimentSpec::from_string(yaml("bandwidth_array_mib: -1")).validate();
    } catch (...) {
      threw = true;
    }
    assert(threw);
  }
  slako::clear_matrix_cache();
  std::cout << "bandwidth: ok\n";
  return 0;
}
