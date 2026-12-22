// SPDX-License-Identifier: CeCILL-B
//
// slako_engine -- experiment driver.
//
//   slako_engine env                                 environment provenance
//   slako_engine validate experiments/v0_spmv.yaml   check the file
//   slako_engine expand   experiments/v0_spmv.yaml   print the sweep, allocate nothing
//   slako_engine run      experiments/v0_spmv.yaml   measure, write the JSONL
//   slako_engine bandwidth                           the memory-bandwidth ceiling, now
//   slako_engine run      experiments/v0_spmv.yaml --threads 1,2,4,8
//                                                    the same, once per thread count
//
// `expand` exists so a sweep can be inspected before it is queued on a shared
// machine: it prints exactly the points that will run, in order.

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
extern char** environ;

#include <Kokkos_Core.hpp>

#include <slako/core/Bandwidth.hpp>
#include <slako/core/Environment.hpp>
#include <slako/core/Provenance.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Reporter.hpp>
#include <slako/engine/Runner.hpp>
#include <slako/engine/ThreadSweep.hpp>

namespace {
int usage() {
  std::cerr
      << "usage: slako_engine <env|bandwidth|validate|expand|run> [experiment.yaml]\n"
         "       slako_engine run experiment.yaml --threads 1,2,4,8 "
         "[--thread-rounds N]\n";
  return 2;
}

// What follows the command and the experiment file.
struct Options {
  std::string cmd;
  std::string yaml;
  std::string threads;    // --threads, "" when absent
  int thread_rounds = 1;  // --thread-rounds
  int round_offset = 0;   // --round-offset: set by the driver on its own children
  bool thread_rounds_given = false;
};

// Our options are taken out before Kokkos sees argv, and the rest (--kokkos-*) is left
// for it. Returns false, after saying why, on anything we do not understand.
bool parse_options(int argc, char** argv, Options& o) {
  if (argc < 2) return false;
  o.cmd = argv[1];
  int i = 2;
  if (i < argc && std::string(argv[i]).rfind("--", 0) != 0) o.yaml = argv[i++];
  for (; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "slako: " << flag << " needs a value\n";
        return nullptr;
      }
      return argv[++i];
    };
    if (a == "--threads") {
      const char* v = value("--threads");
      if (!v) return false;
      o.threads = v;
    } else if (a == "--thread-rounds") {
      const char* v = value("--thread-rounds");
      if (!v) return false;
      o.thread_rounds = std::atoi(v);
      o.thread_rounds_given = true;
    } else if (a == "--round-offset") {
      const char* v = value("--round-offset");
      if (!v) return false;
      o.round_offset = std::atoi(v);
    } else if (a.rfind("--kokkos", 0) == 0) {
      // Kokkos' own flags: not ours.
    } else {
      std::cerr << "slako: unknown option " << a << "\n";
      return false;
    }
  }
  if ((!o.threads.empty() || o.thread_rounds_given) && o.cmd != "run") {
    std::cerr << "slako: --threads and --thread-rounds only apply to `run`\n";
    return false;
  }
  if (o.thread_rounds_given && o.threads.empty()) {
    std::cerr << "slako: --thread-rounds needs --threads\n";
    return false;
  }
  return true;
}

// The path of this executable, to relaunch it.
std::string self_path(const char* argv0) {
#ifdef __APPLE__
  char buf[4096];
  uint32_t size = sizeof(buf);
  if (_NSGetExecutablePath(buf, &size) == 0)
    return std::filesystem::weakly_canonical(buf).string();
#elif defined(__linux__)
  std::error_code ec;
  const auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec) return p.string();
#endif
  return std::filesystem::absolute(argv0).string();
}

// Runs the experiment once per thread count, each in a process of its own (Kokkos
// takes its thread count at start-up), all appending to the same result file. Done
// before Kokkos starts in this process: the parent measures nothing.
int run_thread_sweep(const char* argv0, const Options& o) {
  if (o.yaml.empty()) return usage();
  const auto counts = slako::parse_thread_list(o.threads);

  // The experiment is read here only to refuse a bad one before launching anything,
  // and to know how many rounds a pass holds (the children number theirs after it).
  const auto spec = slako::ExperimentSpec::from_file(o.yaml);
  spec.validate();
  slako::check_registered(spec);

  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Serial>) {
    if (counts.size() != 1 || counts[0] != 1) {
      std::cerr
          << "slako: this build runs the Serial execution space, which has one "
             "thread: --threads can only be 1 (build Kokkos with OpenMP for more)\n";
      return 1;
    }
  }
  if constexpr (!std::is_same_v<Kokkos::DefaultExecutionSpace,
                                Kokkos::DefaultHostExecutionSpace>) {
    std::cerr << "slako: this build measures on the GPU ("
              << Kokkos::DefaultExecutionSpace::name()
              << "): the host's thread count changes nothing, so --threads is refused\n";
    return 1;
  }
  const unsigned hw = std::thread::hardware_concurrency();
  for (int n : counts)
    if (hw && static_cast<unsigned>(n) > hw)
      std::cerr
          << "[slako] warning: " << n << " threads on a machine with " << hw
          << " hardware threads: the run is oversubscribed and its timings say little\n";

  const std::string exe = self_path(argv0);
  const auto passes = slako::thread_passes(counts, o.thread_rounds);
  int failures = 0;
  for (std::size_t p = 0; p < passes.size(); ++p) {
    for (int n : passes[p]) {
      std::cerr << "[slako] threads=" << n << " (pass " << (p + 1) << "/" << passes.size()
                << ")\n";

      // The environment of the child: ours, with the thread count and, unless the
      // user chose, the placement Kokkos recommends.
      const auto overrides = slako::thread_env(n, [](const std::string& k) {
        const char* v = std::getenv(k.c_str());
        return std::string(v ? v : "");
      });
      std::vector<std::string> env;
      for (char** e = environ; e && *e; ++e) {
        const std::string kv = *e;
        bool replaced = false;
        for (const auto& ov : overrides)
          if (kv.rfind(ov.first + "=", 0) == 0) replaced = true;
        if (!replaced) env.push_back(kv);
      }
      for (const auto& ov : overrides) env.push_back(ov.first + "=" + ov.second);
      std::vector<char*> envp;
      for (auto& s : env) envp.push_back(s.data());
      envp.push_back(nullptr);

      const std::string offset =
          std::to_string(static_cast<int>(p) * spec.measure.rounds);
      std::vector<std::string> args = {exe, "run", o.yaml, "--round-offset", offset};
      std::vector<char*> argvp;
      for (auto& s : args) argvp.push_back(s.data());
      argvp.push_back(nullptr);

      pid_t pid = 0;
      if (posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argvp.data(), envp.data()) !=
          0) {
        std::cerr << "slako: could not launch " << exe << "\n";
        return 1;
      }
      int status = 0;
      waitpid(pid, &status, 0);
      if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::cerr << "slako: the run with " << n
                  << " threads failed; going on with the others\n";
        ++failures;
      }
    }
  }
  return failures ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  Options opts;
  if (!parse_options(argc, argv, opts)) return usage();
  const std::string cmd = opts.cmd;

  // Several thread counts: the parent only launches processes, before Kokkos starts.
  if (!opts.threads.empty()) {
    try {
      return run_thread_sweep(argv[0], opts);
    } catch (const std::exception& e) {
      const std::string msg = e.what();
      std::cerr << (msg.rfind("slako:", 0) == 0 ? "" : "slako: error: ") << msg << '\n';
      return 1;
    }
  }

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
    } else if (cmd == "bandwidth") {
      // What this machine moves per second at this thread count: the ceiling the
      // GB/s of a record are read against.
      const auto bw = slako::measure_bandwidth();
      std::cout << "concurrency: " << bw.concurrency << '\n'
                << "array_mib: " << bw.array_bytes / (1 << 20) << '\n'
                << "read_gbps: " << bw.read_gbps << '\n'
                << "triad_gbps: " << bw.triad_gbps << '\n';
      rc = 0;
    } else if (opts.yaml.empty()) {
      rc = usage();
    } else {
      const auto spec = slako::ExperimentSpec::from_file(opts.yaml);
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
        int short_points = 0;  // points whose time is mostly the cost of timing them
        slako::Runner runner(spec, [&](const slako::RunRecord& r) {
          jsonl->write(r);
          console->write(r);
          if (r.notes.count("short_kernel")) ++short_points;
          for (const char* key : {"clock_probe_before", "clock_probe_after"}) {
            const auto it = r.environment.find(key);
            if (it == r.environment.end()) continue;
            try {
              probe_rates.push_back(std::stod(it->second));
            } catch (...) {  // "n/a": not measured
            }
          }
        });
        runner.round_offset = opts.round_offset;
        runner.run(sweep);
        // The ceiling again: the first one is what every record was measured against.
        if (runner.bandwidth().measured()) {
          const auto after = slako::measure_bandwidth(
              static_cast<std::size_t>(runner.bandwidth().array_bytes));
          const std::string moved = slako::bandwidth_warning(runner.bandwidth(), after);
          if (!moved.empty()) std::cerr << "[slako] warning: " << moved << '\n';
        }
        jsonl->finish();
        console->finish();
        if (short_points > 0)
          std::cerr
              << "[slako] warning: " << short_points
              << " point(s) ran so briefly that timing them is a visible part of "
                 "their time (marked `!` in the table; `short_kernel` in the record): "
                 "use a larger matrix or measure.batch: auto\n";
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