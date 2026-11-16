// SPDX-License-Identifier: CeCILL-B
//
// slako_engine -- experiment driver.
//
//   slako_engine env                                 environment provenance
//   slako_engine validate experiments/v0_spmv.yaml   check the file
//   slako_engine expand   experiments/v0_spmv.yaml   print the sweep, allocate nothing
//   slako_engine run      experiments/v0_spmv.yaml   measure, write the JSONL
//
// `expand` exists so a sweep can be inspected before it is queued on a shared
// machine: it prints exactly the points that will run, in order.

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include <slako/core/Environment.hpp>
#include <slako/core/Provenance.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Reporter.hpp>
#include <slako/engine/Runner.hpp>

namespace {
int usage() {
  std::cerr << "usage: slako_engine <env|validate|expand|run> [experiment.yaml]\n";
  return 2;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  const std::string cmd = argv[1];

  Kokkos::ScopeGuard guard(argc, argv);
  int rc = 2;

  try {
    // env reads no YAML: it is how you check the execution environment before
    // submitting a sweep, and how you paste the provenance into an issue
    // without running a measurement. Handled before any parsing.
    if (cmd == "env") {
      slako::print_provenance(std::cout, slako::Provenance::capture());
      // Power and frequency state, as it is now (it changes: see
      // core/Environment.hpp).
      const auto now = slako::sample_environment();
      for (const auto& kv : now.as_map())
        std::cout << kv.first << ": " << kv.second << '\n';
      std::cout << "clock_probe_giter_s: " << now.clock_probe_giter_s << '\n';
      rc = 0;
    } else if (argc < 3) {
      rc = usage();
    } else {
      const auto spec = slako::ExperimentSpec::from_file(argv[2]);
      spec.validate();
      slako::check_registered(spec);
      const auto sweep = slako::expand(spec);

      if (cmd == "validate") {
        std::cout << spec.name << ": ok, " << sweep.size() << " points\n";
        rc = 0;
      } else if (cmd == "expand") {
        for (const auto& rs : sweep)
          std::cout << rs.run_id(spec.name) << "  " << rs.describe() << '\n';
        rc = 0;
      } else if (cmd == "run") {
        std::filesystem::create_directories(spec.output_dir);
        const std::string out = spec.output_dir + "/" + spec.name + ".jsonl";
        std::cerr << "[slako] " << spec.name << ": " << sweep.size() << " points -> "
                  << out << '\n';

        // A warning, not a gate: the point is that nobody reads these numbers
        // without knowing, and every record carries the state it ran under.
        for (const auto& w : slako::environment_warnings(slako::sample_environment()))
          std::cerr << "[slako] warning: " << w << '\n';

        auto jsonl = slako::make_jsonl_reporter(out, spec.measure.statistic);
        auto console = slako::make_console_reporter(std::cout, spec.measure.statistic);
        // The clock probe rates read around every point, for the verdict on how
        // steady the machine's speed was over the whole sweep.
        std::vector<double> probe_rates;
        slako::Runner runner(spec, [&](const slako::RunRecord& r) {
          jsonl->write(r);
          console->write(r);
          for (const char* key : {"clock_probe_before", "clock_probe_after"}) {
            const auto it = r.environment.find(key);
            if (it == r.environment.end()) continue;
            try {
              probe_rates.push_back(std::stod(it->second));
            } catch (...) {  // "n/a": not measured
            }
          }
        });
        runner.run(sweep);
        jsonl->finish();
        console->finish();
        const std::string steady = slako::steadiness_warning(probe_rates);
        if (!steady.empty()) std::cerr << "[slako] warning: " << steady << '\n';
        rc = 0;
      } else {
        std::cerr << "unknown command: " << cmd << '\n';
        rc = usage();
      }
    }
  } catch (const std::exception& e) {
    // Our own messages already start with "slako:"; others (yaml-cpp, Kokkos)
    // do not.
    const std::string msg = e.what();
    std::cerr << (msg.rfind("slako:", 0) == 0 ? "" : "slako: error: ") << msg << '\n';
    rc = 1;
  }

  // A single exit point: everything holding a View must die before the
  // ScopeGuard finalizes Kokkos, including on the exception path. An early
  // `return` in one branch would bypass this cleanup.
  slako::clear_matrix_cache();
  slako::clear_flush_buffer();
  return rc;
}