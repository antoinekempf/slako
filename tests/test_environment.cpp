// SPDX-License-Identifier: CeCILL-B
// Power and frequency state: the parsers (on real `pmset` output), how a state
// that changed during a measurement is reported, the warnings, and that
// sampling the machine it runs on always yields every field.
#include <cassert>
#include <iostream>
#include <string>

#include <slako/core/Environment.hpp>

int main() {
  using namespace slako;

  // `pmset -g batt`, as printed by macOS.
  assert(parse_power_source("Now drawing from 'Battery Power'\n -InternalBattery-0\t45%; "
                            "discharging; 5:50 remaining present: true\n") == "battery");
  assert(parse_power_source("Now drawing from 'AC Power'\n -InternalBattery-0\t100%; "
                            "charged; 0:00 remaining present: true\n") == "ac");
  assert(parse_power_source("Now drawing from 'UPS Power'\n") == "ups");
  assert(parse_power_source("") == "unknown");
  assert(parse_power_source("something else") == "unknown");

  // `pmset -g`: only the exact key counts, not a longer one that contains it.
  const std::string settings =
      "System-wide power settings:\n"
      "Currently in use:\n"
      " standby              1\n"
      " sleep                15 (sleep prevented by powerd)\n"
      " lowpowermode         1\n"
      " displaysleep         15\n";
  assert(parse_low_power_mode(settings) == "on");
  assert(parse_low_power_mode(" lowpowermode         0\n") == "off");
  assert(parse_low_power_mode(" powermode 1\n") == "unknown");
  assert(parse_low_power_mode(" lowpowermode  maybe\n") == "unknown");
  assert(parse_low_power_mode("") == "unknown");

  // `pmset -g therm`: nothing recorded means nothing claimed.
  assert(parse_cpu_speed_limit("Note: No thermal warning level has been recorded\n"
                               "Note: No CPU power status has been recorded\n") ==
         "unknown");
  assert(parse_cpu_speed_limit("CPU Power notify\n\tCPU_Speed_Limit \t= 70\n") == "70");
  assert(parse_cpu_speed_limit("CPU_Speed_Limit = 100") == "100");
  assert(parse_cpu_speed_limit("CPU_Speed_Limit = fast") == "unknown");

  // A state that held keeps its value; one that changed says so.
  Environment a, b;
  a.power_source = "ac";
  a.low_power_mode = "off";
  b = a;
  auto same = environment_during(a, b);
  assert(same.at("power_source") == "ac" && same.at("low_power_mode") == "off");
  b.power_source = "battery";
  b.low_power_mode = "on";
  auto changed = environment_during(a, b);
  assert(changed.at("power_source") == "ac->battery");
  assert(changed.at("low_power_mode") == "off->on");
  assert(changed.at("cpu_governor") == "n/a");  // untouched fields are carried over
  // The probe was not measured in this state: said so, not zero.
  assert(changed.at("clock_probe_before") == "n/a");
  assert(changed.at("clock_probe_drift_pct") == "n/a");
  assert(changed.size() == 7);

  // The probe: both ends and the drift of the second relative to the first.
  Environment fast, slow;
  fast.clock_probe_giter_s = 3.0;
  slow.clock_probe_giter_s = 1.5;
  auto drift = environment_during(fast, slow);
  assert(drift.at("clock_probe_before") == "3.0000");
  assert(drift.at("clock_probe_after") == "1.5000");
  assert(drift.at("clock_probe_drift_pct") == "-50.0");
  assert(environment_during(fast, fast).at("clock_probe_drift_pct") == "0.0");
  assert(environment_during(slow, fast).at("clock_probe_drift_pct") == "100.0");

  // The probe measures something real: positive, and a fixed amount of work
  // does not take wildly different times back to back (loose bounds: this runs
  // on shared CI machines).
  const double p1 = clock_probe();
  const double p2 = clock_probe();
  assert(p1 > 0.01 && p2 > 0.01);
  assert(p1 < p2 * 5 && p2 < p1 * 5);

  // Over a sweep: steady rates say nothing, a spread beyond the ratio does,
  // and an unmeasured or lone value cannot.
  assert(steadiness_warning({3.0, 2.9, 3.05, 2.95}).empty());
  assert(steadiness_warning({3.0}).empty());
  assert(steadiness_warning({}).empty());
  assert(steadiness_warning({0.0, 0.0, 3.0}).empty());  // zeros are "not measured"
  const std::string unsteady = steadiness_warning({3.0, 3.0, 1.8, 3.0});
  assert(!unsteady.empty());
  assert(unsteady.find("1.80") != std::string::npos);
  assert(unsteady.find("40%") != std::string::npos);  // 1.8 is 40% below 3.0
  // The threshold is a parameter.
  assert(steadiness_warning({3.0, 2.7}, 0.95).size() > 0);
  assert(steadiness_warning({3.0, 2.7}, 0.85).empty());

  // Warnings: nothing for a good state, one line per problem otherwise.
  Environment good;
  good.power_source = "ac";
  good.low_power_mode = "off";
  good.cpu_governor = "performance";
  good.cpu_speed_limit = "100";
  assert(environment_warnings(good).empty());
  assert(environment_warnings(Environment{}).empty());  // unknown is not a warning

  Environment bad = good;
  bad.power_source = "battery";
  bad.low_power_mode = "on";
  bad.cpu_governor = "powersave";
  bad.cpu_speed_limit = "70";
  // Battery and low-power mode are one line (they are one finding), then the
  // governor, then the speed limit.
  assert(environment_warnings(bad).size() == 3);
  assert(environment_warnings(bad)[0].find("on battery, low-power mode") !=
         std::string::npos);

  // The machine running the test: every field present and non-empty, whatever
  // the platform (a field it cannot read is "unknown" or "n/a", never absent).
  const auto now = sample_environment().as_map();
  assert(now.size() == 4);
  for (const auto& kv : now) assert(!kv.second.empty());

  std::cout << "environment: ok\n";
  return 0;
}
