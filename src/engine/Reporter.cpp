// SPDX-License-Identifier: BSD-3-Clause
#include <slako/engine/Reporter.hpp>

#include <iomanip>

namespace slako {

DerivedMetrics DerivedMetrics::from(const RunRecord& r, const std::string& statistic) {
  DerivedMetrics d;
  if (r.samples.empty()) return d;

  d.time_s = (statistic == "min") ? r.samples.min() : r.samples.median();
  if (d.time_s <= 0.0) return d;

  d.gflops   = r.cost.flops     / d.time_s / 1e9;
  d.gbps_min = r.cost.bytes_min / d.time_s / 1e9;
  d.gbps_max = r.cost.bytes_max / d.time_s / 1e9;
  d.rel_mad  = r.samples.mad() / r.samples.median();
  return d;
}

namespace {

class ConsoleReporter final : public Reporter {
 public:
  explicit ConsoleReporter(std::ostream& os) : os_(os) {}

  void write(const RunRecord& r) override {
    if (!header_) {
      os_ << std::left << std::setw(12) << "matrix" << std::setw(6) << "fmt"
          << std::setw(4) << "bs" << std::setw(20) << "algo" << std::right
          << std::setw(11) << "time[ms]" << std::setw(10) << "GFLOP/s"
          << std::setw(10) << "GB/s_lo" << std::setw(10) << "GB/s_hi"
          << std::setw(9) << "relMAD" << std::setw(8) << "verif" << '\n';
      header_ = true;
    }
    auto cfg = [&](const char* k) {
      auto it = r.config.find(k);
      return it == r.config.end() ? std::string("-") : it->second;
    };
    if (!r.ok) {
      os_ << std::left << std::setw(12) << r.matrix_id << std::setw(6) << cfg("format")
          << std::setw(4) << cfg("block_size") << "  ECHEC: " << r.error << '\n';
      return;
    }
    const auto d = DerivedMetrics::from(r, "median");
    os_ << std::left << std::setw(12) << r.matrix_id << std::setw(6) << cfg("format")
        << std::setw(4) << cfg("block_size") << std::setw(20) << cfg("spmv_algorithm")
        << std::right << std::fixed << std::setprecision(3) << std::setw(11)
        << d.time_s * 1e3 << std::setprecision(2) << std::setw(10) << d.gflops
        << std::setw(10) << d.gbps_min << std::setw(10) << d.gbps_max
        << std::setprecision(1) << std::setw(8) << d.rel_mad * 100 << "%"
        << std::setw(8)
        << (!r.verification.performed ? "n/a" : (r.verification.passed ? "ok" : "ECHEC"))
        << '\n';
  }

 private:
  std::ostream& os_;
  bool header_ = false;
};

}  // namespace

std::unique_ptr<Reporter> make_console_reporter(std::ostream& os) {
  return std::make_unique<ConsoleReporter>(os);
}

}  // namespace slako