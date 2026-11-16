// SPDX-License-Identifier: CeCILL-B
#include <slako/core/Environment.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>

#ifdef __linux__
#include <filesystem>
#endif

namespace slako {
namespace {

#ifdef __APPLE__
// Output of a shell command, "" if it could not run.
std::string run_capture(const char* command) {
  std::string out;
  if (FILE* p = popen(command, "r")) {
    char chunk[512];
    while (fgets(chunk, sizeof(chunk), p)) out += chunk;
    pclose(p);
  }
  return out;
}
#endif

#ifdef __linux__
// First line of a file, trailing whitespace stripped; "" if unreadable.
std::string read_first_line(const std::string& path) {
  std::ifstream f(path);
  std::string line;
  if (f && std::getline(f, line)) {
    const auto end = line.find_last_not_of(" \t\r\n");
    return end == std::string::npos ? "" : line.substr(0, end + 1);
  }
  return "";
}
#endif

}  // namespace

std::string parse_power_source(const std::string& pmset_batt) {
  if (pmset_batt.find("'AC Power'") != std::string::npos) return "ac";
  if (pmset_batt.find("'Battery Power'") != std::string::npos) return "battery";
  if (pmset_batt.find("'UPS Power'") != std::string::npos) return "ups";
  return "unknown";
}

std::string parse_low_power_mode(const std::string& pmset_settings) {
  std::istringstream in(pmset_settings);
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream words(line);
    std::string key, value;
    if ((words >> key >> value) && key == "lowpowermode")
      return value == "1" ? "on" : (value == "0" ? "off" : "unknown");
  }
  return "unknown";
}

std::string parse_cpu_speed_limit(const std::string& pmset_therm) {
  const auto pos = pmset_therm.find("CPU_Speed_Limit");
  if (pos == std::string::npos) return "unknown";
  const auto eq = pmset_therm.find('=', pos);
  if (eq == std::string::npos) return "unknown";
  std::istringstream in(pmset_therm.substr(eq + 1));
  int percent = 0;
  if (!(in >> percent)) return "unknown";
  return std::to_string(percent);
}

double clock_probe() {
  // A chain where each step needs the previous result: its rate is set by the
  // core's clock, not by memory or by how many units the core has. The empty asm
  // keeps the compiler from folding the loop into a closed form.
  constexpr std::uint64_t kIterations = 1ull << 22;
  constexpr int kRepeats = 5;
  double best_seconds = 1e300;
  std::uint64_t x = 1;
  for (int r = 0; r < kRepeats; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint64_t i = 0; i < kIterations; ++i) {
      x = x * 3 + 1;
#if defined(__GNUC__) || defined(__clang__)
      __asm__ volatile("" : "+r"(x));
#endif
    }
    const auto t1 = std::chrono::steady_clock::now();
    best_seconds = std::min(best_seconds, std::chrono::duration<double>(t1 - t0).count());
  }
  // Consume the result so the whole loop is observable.
#if defined(__GNUC__) || defined(__clang__)
  __asm__ volatile("" ::"r"(x));
#else
  static volatile std::uint64_t sink;
  sink = x;
  (void)sink;
#endif
  return best_seconds > 0 ? static_cast<double>(kIterations) / best_seconds * 1e-9 : 0.0;
}

std::map<std::string, std::string> Environment::as_map() const {
  return {{"power_source", power_source},
          {"low_power_mode", low_power_mode},
          {"cpu_governor", cpu_governor},
          {"cpu_speed_limit", cpu_speed_limit}};
}

Environment sample_environment() {
  Environment e;
  e.clock_probe_giter_s = clock_probe();
#ifdef __APPLE__
  e.power_source = parse_power_source(run_capture("pmset -g batt 2>/dev/null"));
  e.low_power_mode = parse_low_power_mode(run_capture("pmset -g 2>/dev/null"));
  e.cpu_speed_limit = parse_cpu_speed_limit(run_capture("pmset -g therm 2>/dev/null"));
#elif defined(__linux__)
  namespace fs = std::filesystem;
  std::error_code ec;
  bool mains_online = false, discharging = false;
  for (const auto& entry : fs::directory_iterator("/sys/class/power_supply", ec)) {
    const std::string type = read_first_line((entry.path() / "type").string());
    if (type == "Mains" || type == "USB")
      mains_online =
          mains_online || read_first_line((entry.path() / "online").string()) == "1";
    else if (type == "Battery")
      discharging = discharging ||
                    read_first_line((entry.path() / "status").string()) == "Discharging";
  }
  if (mains_online)
    e.power_source = "ac";
  else if (discharging)
    e.power_source = "battery";

  const std::string profile = read_first_line("/sys/firmware/acpi/platform_profile");
  if (!profile.empty()) e.low_power_mode = profile == "low-power" ? "on" : "off";

  const std::string governor =
      read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
  e.cpu_governor = governor.empty() ? "unknown" : governor;
  e.cpu_speed_limit = "n/a";
#endif
  return e;
}

std::map<std::string, std::string> environment_during(const Environment& before,
                                                      const Environment& after) {
  std::map<std::string, std::string> out;
  const auto b = before.as_map();
  const auto a = after.as_map();
  for (const auto& kv : b) {
    const std::string& end = a.at(kv.first);
    out[kv.first] = kv.second == end ? kv.second : kv.second + "->" + end;
  }

  auto fixed = [](double v, const char* fmt) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), fmt, v);
    return std::string(buf);
  };
  const bool measured = before.clock_probe_giter_s > 0 && after.clock_probe_giter_s > 0;
  out["clock_probe_before"] =
      before.clock_probe_giter_s > 0 ? fixed(before.clock_probe_giter_s, "%.4f") : "n/a";
  out["clock_probe_after"] =
      after.clock_probe_giter_s > 0 ? fixed(after.clock_probe_giter_s, "%.4f") : "n/a";
  out["clock_probe_drift_pct"] =
      measured ? fixed(100.0 * (after.clock_probe_giter_s - before.clock_probe_giter_s) /
                           before.clock_probe_giter_s,
                       "%.1f")
               : "n/a";
  return out;
}

std::vector<std::string> environment_warnings(const Environment& e) {
  std::vector<std::string> w;
  // Worded as what the OS reports, not as a verdict: whether the clock really
  // dropped is what the probe measures.
  std::string saving;
  if (e.power_source == "battery") saving += "on battery";
  if (e.low_power_mode == "on")
    saving += std::string(saving.empty() ? "" : ", ") + "low-power mode";
  if (!saving.empty())
    w.push_back("the OS reports a power-saving state (" + saving +
                "): the CPU clock may vary during the run");
  if (e.cpu_governor == "powersave")
    w.push_back(
        "the cpufreq governor is 'powersave'; 'performance' keeps the clock fixed");
  if (e.cpu_speed_limit != "unknown" && e.cpu_speed_limit != "n/a" &&
      e.cpu_speed_limit != "100")
    w.push_back("the OS reports a CPU speed limit of " + e.cpu_speed_limit + "%");
  return w;
}

std::string steadiness_warning(const std::vector<double>& rates, double min_ratio) {
  std::vector<double> valid;
  for (double r : rates)
    if (r > 0) valid.push_back(r);
  if (valid.size() < 2) return "";
  const auto [lo, hi] = std::minmax_element(valid.begin(), valid.end());
  if (*lo >= min_ratio * *hi) return "";
  std::ostringstream os;
  os.setf(std::ios::fixed);
  os.precision(2);
  os << "the CPU was not running at a steady speed: the clock probe ranged from " << *lo
     << " to " << *hi << " (the slowest was ";
  os.precision(0);
  os << 100.0 * (1.0 - *lo / *hi)
     << "% below the fastest) across the sweep; timings of the slow points are not "
        "comparable with the others";
  return os.str();
}

}  // namespace slako
