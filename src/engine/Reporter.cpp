// SPDX-License-Identifier: CeCILL-B
#include <algorithm>
#include <slako/core/Provenance.hpp>
#include <slako/engine/Reporter.hpp>

#include <fstream>
#include <iomanip>
#include <nlohmann/json.hpp>
#include <sstream>

namespace slako {

DerivedMetrics DerivedMetrics::from(const RunRecord& r, const std::string& statistic) {
  DerivedMetrics d;
  if (r.samples.empty()) return d;

  d.time_s = (statistic == "min") ? r.samples.min() : r.samples.median();
  if (d.time_s <= 0.0) return d;

  d.gflops = r.cost.flops / d.time_s / 1e9;
  d.gbps_min = r.cost.bytes_min / d.time_s / 1e9;
  d.gbps_max = r.cost.bytes_max / d.time_s / 1e9;
  d.rel_mad = r.samples.mad() / r.samples.median();
  if (r.timer_overhead_s > 0.0)
    d.timer_overhead_fraction =
        r.timer_overhead_s / (static_cast<double>(r.batch) * d.time_s);
  const auto ci = r.samples.median_interval(0.95);
  if (ci.coverage > 0.0) {
    d.time_ci95_lo_s = ci.lo;
    d.time_ci95_hi_s = ci.hi;
    d.ci95_coverage = ci.coverage;
    d.ci95_rel_halfwidth = (ci.hi - ci.lo) / 2.0 / r.samples.median();
  }
  // The best the machine was seen to do, reading or in the triad: on a GPU a reduction
  // does not reach the speed of the memory (905 GB/s for a triad at 1289 on an MI250X).
  double ceiling = 0.0;
  for (const char* key : {"read_gbps", "triad_gbps"})
    if (const auto it = r.bandwidth.find(key); it != r.bandwidth.end())
      ceiling = std::max(ceiling, it->second);
  if (ceiling > 0.0) {
    d.read_bw_fraction_lo = d.gbps_min / ceiling;
    d.read_bw_fraction_hi = d.gbps_max / ceiling;
  }
  return d;
}

namespace {

class ConsoleReporter final : public Reporter {
 public:
  ConsoleReporter(std::ostream& os, std::string statistic)
      : os_(os), statistic_(std::move(statistic)) {}

  void write(const RunRecord& r) override {
    // One column per thing that tells two rows of a sweep apart: a table where
    // `natural` and `rcm`, or `spmv` and `spmv_simd`, print as identical lines
    // is a table that cannot be read.
    if (!header_) {
      os_ << std::left << std::setw(kMatrixW) << "matrix" << std::setw(kKernelW)
          << "kernel" << std::setw(5) << "fmt" << std::setw(4) << "bs" << std::setw(9)
          << "reorder" << std::setw(6) << "arith" << std::setw(7) << "index"
          << std::setw(4) << "nv" << std::setw(7) << "layout" << std::setw(11) << "sell"
          << std::setw(18) << "algo" << std::right << std::setw(11) << "time[ms]"
          << std::setw(10) << "GFLOP/s" << std::setw(10) << "GB/s_lo" << std::setw(10)
          << "GB/s_hi" << std::setw(9) << "bw%" << std::setw(8) << "ci95%" << std::setw(9)
          << "relMAD" << std::setw(8) << "verif" << '\n';
      header_ = true;
    }
    auto cfg = [&](const char* k) {
      auto it = r.config.find(k);
      return it == r.config.end() ? std::string("-") : it->second;
    };
    // C/sigma of a SELL point, "-" otherwise.
    const std::string sell =
        cfg("format") == "sell" ? cfg("sell_c") + "/" + cfg("sell_sigma") : "-";
    os_ << std::left << std::setw(kMatrixW) << r.matrix_id << std::setw(kKernelW)
        << r.kernel << std::setw(5) << cfg("format") << std::setw(4) << cfg("block_size")
        << std::setw(9) << cfg("reorder") << std::setw(6) << cfg("arith") << std::setw(7)
        << cfg("index_type") << std::setw(4) << cfg("num_vectors") << std::setw(7)
        << cfg("vector_layout") << std::setw(11) << sell;
    if (!r.ok) {
      os_ << "FAIL: " << r.error << '\n';
      return;
    }
    const auto d = DerivedMetrics::from(r, statistic_);
    // Share of the machine's measured read bandwidth, between the two traffic
    // models ("-" if the run did not measure one).
    std::string bw = "-";
    if (d.read_bw_fraction_hi > 0.0) {
      std::ostringstream os;
      os << std::fixed << std::setprecision(0) << d.read_bw_fraction_lo * 100 << "-"
         << d.read_bw_fraction_hi * 100;
      bw = os.str();
    }
    // Half-width of the 95% confidence interval of the median, in percent of it; a
    // trailing `*` when there were too few samples for the interval to reach 95%.
    std::string ci = "-";
    if (d.ci95_coverage > 0.0) {
      std::ostringstream os;
      os << std::fixed << std::setprecision(1) << d.ci95_rel_halfwidth * 100
         << (d.ci95_coverage < 0.95 ? "*" : "");
      ci = os.str();
    }
    // A trailing `!` when the timing itself is a visible part of the sample (over 5%):
    // the point is too short for its time to be taken at face value.
    std::string time_text;
    {
      std::ostringstream os;
      os << std::fixed << std::setprecision(3) << d.time_s * 1e3
         << (d.timer_overhead_fraction > 0.05 ? "!" : "");
      time_text = os.str();
    }
    os_ << std::setw(18) << cfg("spmv_algorithm") << std::right << std::fixed
        << std::setprecision(3) << std::setw(11) << time_text << std::setprecision(2)
        << std::setw(10) << d.gflops << std::setw(10) << d.gbps_min << std::setw(10)
        << d.gbps_max << std::setw(9) << bw << std::setw(8) << ci << std::setprecision(1)
        << std::setw(8) << d.rel_mad * 100 << "%" << std::setw(8)
        << (!r.verification.performed ? "n/a" : (r.verification.passed ? "ok" : "FAIL"))
        << '\n';
  }

 private:
  // Wide enough for the longest ids shipped in experiments/ with a gap after.
  static constexpr int kMatrixW = 26;
  static constexpr int kKernelW = 16;
  std::ostream& os_;
  std::string statistic_;
  bool header_ = false;
};

}  // namespace

namespace {

nlohmann::json to_json(const RunRecord& r, const std::string& statistic) {
  const auto d = DerivedMetrics::from(r, statistic);
  nlohmann::json j;
  j["schema"] = "slako/result/v1";
  j["experiment"] = r.experiment;
  j["run_id"] = r.run_id;
  j["matrix_id"] = r.matrix_id;
  j["kernel"] = r.kernel;
  j["config"] = r.config;
  j["matrix_stats"] = r.matrix_stats;
  j["round"] = r.round;
  j["timestamp_utc"] = r.timestamp_utc;
  j["sweep_elapsed_s"] = r.sweep_elapsed_s;
  j["notes"] = r.notes;
  j["environment"] = r.environment;
  j["ok"] = r.ok;
  if (!r.ok) j["error"] = r.error;

  j["cost"] = {{"flops", r.cost.flops},
               {"bytes_min", r.cost.bytes_min},
               {"bytes_max", r.cost.bytes_max}};

  j["timing"] = {{"statistic", statistic},
                 {"repetitions", r.samples.n()},
                 {"setup_time_s", r.setup_time_s},
                 {"batch", r.batch},
                 {"timer_overhead_s", r.timer_overhead_s},
                 {"samples_s", r.samples.t}};

  j["derived"] = {{"time_s", d.time_s},
                  {"gflops", d.gflops},
                  {"gbps_min", d.gbps_min},
                  {"gbps_max", d.gbps_max},
                  {"rel_mad", d.rel_mad}};
  if (d.ci95_coverage > 0.0) {
    j["derived"]["time_ci95_lo_s"] = d.time_ci95_lo_s;
    j["derived"]["time_ci95_hi_s"] = d.time_ci95_hi_s;
    j["derived"]["ci95_rel_halfwidth"] = d.ci95_rel_halfwidth;
    j["derived"]["ci95_coverage"] = d.ci95_coverage;
  }
  if (!r.bandwidth.empty()) {
    j["derived"]["read_bw_fraction_lo"] = d.read_bw_fraction_lo;
    j["derived"]["read_bw_fraction_hi"] = d.read_bw_fraction_hi;
    j["bandwidth"] = r.bandwidth;
  }

  j["verification"] = {{"performed", r.verification.performed},
                       {"passed", r.verification.passed},
                       {"rel_2norm", r.verification.rel_2norm}};

  j["provenance"] = Provenance::capture().as_map();
  return j;
}

class JsonlReporter final : public Reporter {
 public:
  JsonlReporter(const std::string& path, std::string statistic)
      : out_(path, std::ios::app), statistic_(std::move(statistic)) {
    if (!out_) throw std::runtime_error("slako: cannot open " + path);
  }
  void write(const RunRecord& r) override {
    out_ << to_json(r, statistic_).dump() << '\n';
    out_.flush();
  }

 private:
  std::ofstream out_;
  std::string statistic_;
};

}  // namespace

std::unique_ptr<Reporter> make_jsonl_reporter(const std::string& p,
                                              const std::string& statistic) {
  return std::make_unique<JsonlReporter>(p, statistic);
}

std::unique_ptr<Reporter> make_console_reporter(std::ostream& os,
                                                const std::string& statistic) {
  return std::make_unique<ConsoleReporter>(os, statistic);
}

}  // namespace slako