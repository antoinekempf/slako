// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <map>
#include <string>
#include <vector>

namespace slako {

// How fast the CPU is actually running, which decides how comparable two timings
// are. Unlike Provenance (captured once per process) it is read again around
// every measured point: the clock can drop halfway through a sweep -- thermal
// throttling, a power-saving state, frequency scaling, a competing load -- and
// that must show up on the points it affected.
//
// The general detector is MEASURED, not inferred from a setting: a fixed,
// dependent, single-threaded piece of work (clock_probe_giter_s) timed around
// the point. Its rate follows the core's effective clock whatever the cause of
// a change, on every platform. It is a relative figure, not a frequency, and it
// sees a change DURING the sweep; a core held down for the whole run shows no
// drift at all, which is why the state the OS reports is kept beside it.
//
// The OS-reported fields are "unknown" when they could not be determined and
// "n/a" when the platform has no such notion, so a record never silently lacks
// one.
struct Environment {
  // Rate of the clock probe, in 1e9 iterations per second; 0 if not measured.
  double clock_probe_giter_s = 0.0;

  // "ac", "battery", "ups" or "unknown".
  std::string power_source = "unknown";
  // The OS's low-power / power-saver mode: "on", "off" or "unknown". macOS: Low
  // Power Mode. Linux: the ACPI platform profile.
  std::string low_power_mode = "unknown";
  // Linux cpufreq governor of CPU 0 ("performance", "powersave", ...); "n/a"
  // elsewhere.
  std::string cpu_governor = "n/a";
  // macOS thermal CPU speed limit in percent when the OS reports one;
  // "unknown" otherwise. 100 means unthrottled.
  std::string cpu_speed_limit = "unknown";

  std::map<std::string, std::string> as_map() const;
};

// Runs the clock probe: a fixed chain of dependent operations on the calling
// thread, best of several runs (a transient only ever slows a run down), about
// 5 ms. 1e9 iterations per second.
double clock_probe();

// Reads the state now: the clock probe, plus the OS's own report. Shells out to
// `pmset` on macOS (about 10 ms each), reads /sys on Linux; never throws.
Environment sample_environment();

// The state over a measurement given its value before and after. The OS fields:
// the same at both ends keeps its value, one that changed is "before->after".
// The probe: `clock_probe_before`, `clock_probe_after` and `clock_probe_drift_pct`
// (after relative to before; "n/a" when either was not measured).
std::map<std::string, std::string> environment_during(const Environment& before,
                                                      const Environment& after);

// What the OS reports that would make timings taken now unreliable, as
// human-readable lines: empty when nothing stands out. Meant for a warning
// before a sweep, not as a gate. A reduced clock that the OS does not report is
// not seen here: see steadiness_warning().
std::vector<std::string> environment_warnings(const Environment&);

// Over a whole sweep: given the clock probe rates read around its points, a
// line saying the machine's speed was not steady if they spread too far (the
// slowest below `min_ratio` of the fastest), "" otherwise. `min_ratio` defaults
// to 0.9. Fewer than two rates say nothing.
std::string steadiness_warning(const std::vector<double>& probe_rates,
                               double min_ratio = 0.9);

// Parsers, kept apart from the commands that feed them so they are testable.
//   pmset -g batt   -> "Now drawing from 'Battery Power'"
std::string parse_power_source(const std::string& pmset_batt);
//   pmset -g        -> a line " lowpowermode         1"
std::string parse_low_power_mode(const std::string& pmset_settings);
//   pmset -g therm  -> a line "CPU_Speed_Limit  	= 100"
std::string parse_cpu_speed_limit(const std::string& pmset_therm);

}  // namespace slako
