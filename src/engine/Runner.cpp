// SPDX-License-Identifier: CeCILL-B
#include <slako/engine/Runner.hpp>

#include <unistd.h>
#include <algorithm>
#include <ctime>
#include <iostream>
#include <map>
#include <stdexcept>

#include <Kokkos_Core.hpp>

#include <slako/core/Environment.hpp>
#include <slako/core/TimerOverhead.hpp>

namespace slako {

// Flush buffer size: 4x the detected LLC. A hard-coded constant would do on
// this machine but not on very large-cache parts, and a flush smaller than the
// LLC gives the illusion of having purged.
std::size_t flush_buffer_bytes() {
#ifdef _SC_LEVEL3_CACHE_SIZE
  // glibc-specific: not declared on non-Linux libcs (e.g. macOS), which fall
  // through to the same fixed-size default as an undetectable LLC.
  const long llc = sysconf(_SC_LEVEL3_CACHE_SIZE);
#else
  const long llc = -1;
#endif
  return (llc > 0) ? static_cast<std::size_t>(llc) * 4 : (256u << 20);
}

namespace {

// Evicts the last level cache between repetitions. Disabled by default: on a
// Xeon Gold 6226R this left SpMV time *lower* than without it, and no variant
// could be shown to evict anything without external instrumentation. See
// docs/ARCHITECTURE.md -- do not re-enable without a perf stat validation
// showing an actual change in LLC miss rate.
//
// The buffer is a function-local static, so it must be released before
// Kokkos::finalize -- hence clear_flush_buffer(), called by the driver.
Kokkos::View<char*, Kokkos::DefaultExecutionSpace>& flush_buffer() {
  static Kokkos::View<char*, Kokkos::DefaultExecutionSpace> buf("slako::flush",
                                                                flush_buffer_bytes());
  return buf;
}

// Reads and reduces rather than writing: on x86, writes into a buffer that is
// never read back can be compiled to non-temporal stores, which bypass the
// cache without evicting it. A reduction whose result is consumed cannot be
// eliminated.
void flush_cache() {
  auto& buf = flush_buffer();
  double sink = 0;
  Kokkos::parallel_reduce(
      "slako::flush_cache",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, buf.extent(0)),
      KOKKOS_LAMBDA(const int i, double& acc) { acc += static_cast<double>(buf(i)); },
      sink);
  Kokkos::fence();
  static volatile double keep;
  keep = sink;
  (void)keep;
}

// A record carries the axis values it was asked for, so a kernel that ignored
// `arith`, `index_type` or `num_vectors` would write fp64 single-vector numbers
// under an fp32 or multi-vector label. A
// kernel must either honour the axis and say so in metadata(), or refuse it in
// setup(). The defaults are exempt: a kernel written before these axes existed
// does what the default means.
void check_widths_reported(const std::string& kernel, const RunSpec& rs,
                           const std::map<std::string, std::string>& reported) {
  // vector_layout is not checked: it only matters when num_vectors > 1, and a
  // kernel that ignores num_vectors already fails on that.
  const std::pair<const char*, const char*> defaults[] = {{"arith", "fp64"},
                                                          {"index_type", "int32"},
                                                          {"num_vectors", "1"},
                                                          {"schedule", "static"}};
  for (const auto& [axis, fallback] : defaults) {
    const auto asked = rs.config.find(axis);
    if (asked == rs.config.end() || asked->second == fallback) continue;
    const auto got = reported.find(axis);
    if (got == reported.end() || got->second != asked->second)
      throw std::runtime_error("slako: kernel '" + kernel + "' did not report " + axis +
                               "=" + asked->second +
                               " (it must honour the axis and say so in metadata(), "
                               "or refuse it in setup())");
  }
}

// UTC wall clock, to the second.
std::string utc_now_iso() {
  const std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
  return buf;
}

template <class E>
E parse_axis(const std::map<std::string, std::string>& cfg, const char* key, E fallback) {
  auto it = cfg.find(key);
  if (it == cfg.end()) return fallback;
  E out;
  if (!from_string(it->second, out))
    throw std::runtime_error(std::string("slako: unexpected value for '") + key +
                             "': " + it->second);
  return out;
}

}  // namespace

// fp32 cannot meet an fp64 tolerance, and the comparison is against a
// reference that may itself be fp32: either one being fp32 selects the looser
// bound. A bug (wrong index, wrong block) shows up orders of magnitude above
// either bound, so the verification stays meaningful.
double verify_tolerance(const ExperimentSpec& spec, Arith point) {
  const auto ref = spec.verify.reference.find("arith");
  const bool fp32 = point != Arith::Fp64 ||
                    (ref != spec.verify.reference.end() && ref->second == "fp32");
  return fp32 ? std::max(spec.verify.rel_2norm_tol, spec.verify.rel_2norm_tol_fp32)
              : spec.verify.rel_2norm_tol;
}

void clear_flush_buffer() { flush_buffer() = {}; }

void check_registered(const ExperimentSpec& spec) {
  for (const auto& k : spec.kernels)
    if (!KernelRegistry::instance().has(k.name))
      throw std::runtime_error("slako: invalid experiment: unknown kernel '" + k.name +
                               "'. " + KernelRegistry::instance().available());
  for (const auto& m : spec.matrices)
    if (!MatrixSourceRegistry::instance().has(m.source))
      throw std::runtime_error("slako: invalid experiment: matrix '" + m.id +
                               "' has unknown source '" + m.source + "'. " +
                               MatrixSourceRegistry::instance().available());
}

RunContext build_context(const ExperimentSpec& spec, const RunSpec& rs) {
  const ExperimentSpec::MatrixEntry* entry = nullptr;
  for (const auto& m : spec.matrices)
    if (m.id == rs.matrix_id) entry = &m;
  if (!entry) throw std::runtime_error("slako: unknown matrix: " + rs.matrix_id);

  const ExperimentSpec::KernelEntry* kernel_entry = nullptr;
  for (const auto& k : spec.kernels)
    if (k.name == rs.kernel) kernel_entry = &k;
  if (!kernel_entry) throw std::runtime_error("slako: unknown kernel: " + rs.kernel);

  RunContext ctx;
  ctx.matrix = &load_matrix_cached(entry->id, entry->source, entry->params);
  ctx.options = kernel_entry->params;
  ctx.format = parse_axis(rs.config, "format", Format::Csr);
  ctx.arith = parse_axis(rs.config, "arith", Arith::Fp64);
  ctx.index_type = parse_axis(rs.config, "index_type", IndexType::Int32);
  ctx.vector_layout = parse_axis(rs.config, "vector_layout", VectorLayout::Left);
  ctx.schedule = parse_axis(rs.config, "schedule", Schedule::Static);
  ctx.reorder = parse_axis(rs.config, "reorder", Reorder::Natural);
  ctx.algo = parse_axis(rs.config, "spmv_algorithm", SpmvAlgo::Default);

  auto bs = rs.config.find("block_size");
  ctx.block_size = (bs == rs.config.end()) ? 1 : std::stoi(bs->second);

  auto sc = rs.config.find("sell_c");
  if (sc != rs.config.end()) ctx.sell_c = std::stoi(sc->second);
  auto ss = rs.config.find("sell_sigma");
  if (ss != rs.config.end()) ctx.sell_sigma = std::stoi(ss->second);

  auto nv = rs.config.find("num_vectors");
  ctx.num_vectors = (nv == rs.config.end()) ? 1 : std::stoi(nv->second);
  return ctx;
}

Runner::Runner(const ExperimentSpec& spec, std::function<void(const RunRecord&)> sink)
    : spec_(spec), sink_(std::move(sink)) {
  // Progress goes to stderr so stdout stays machine-readable when the console
  // reporter is piped.
  on_begin = [](std::size_t i, std::size_t n, const RunSpec& rs) {
    std::cerr << "[slako] " << (i + 1) << '/' << n << "  " << rs.describe() << std::endl;
  };
}

RunRecord Runner::execute_one(const RunSpec& rs, const result_view_t& reference) {
  RunRecord rec;
  rec.experiment = spec_.name;
  rec.run_id = rs.run_id(spec_.name);
  rec.matrix_id = rs.matrix_id;
  rec.kernel = rs.kernel;
  rec.config = rs.config;

  try {
    const RunContext ctx = build_context(spec_, rs);
    auto kernel = KernelRegistry::instance().create(rs.kernel);

    // Setup is untimed by contract, but measured and reported: conversion
    // amortizes over many SpMVs for an iterative solver, and the reader needs
    // both numbers to apply the amortization model that fits their case.
    Kokkos::Timer timer;
    kernel->setup(ctx);
    Kokkos::fence();
    rec.setup_time_s = timer.seconds();
    check_widths_reported(rs.kernel, rs, kernel->metadata());

    // Power and frequency state, read around the measurement and not at the
    // start of the process: a laptop can be unplugged halfway through a sweep.
    // Both reads are outside the timed region.
    const Environment env_before = sample_environment();

    for (int i = 0; i < spec_.measure.warmup; ++i) kernel->warmup();
    Kokkos::fence();

    // One sample times `batch` back-to-back runs and divides: for a kernel of a few
    // microseconds the timer read and the fence would otherwise be a visible part of
    // every sample. `auto` picks the count, per point, from one short timing of the
    // kernel, so that they are at most 2% of a sample. The runs are not fenced between:
    // only the last one is.
    int batch = spec_.measure.flush_cache ? 1 : spec_.measure.batch;
    if (batch == 0) {
      double single = 1e300;
      for (int i = 0; i < 3; ++i) {
        Kokkos::Timer probe;
        kernel->run();
        Kokkos::fence();
        single = std::min(single, probe.seconds());
      }
      batch = choose_batch(single, timer_overhead_);
    }
    rec.batch = batch;
    rec.notes["batch"] = std::to_string(batch);

    // Both conditions must be met: `repetitions` guards statistical validity,
    // `min_time_s` guards against a kernel so fast that timer resolution
    // dominates. Whichever binds, binds.
    //
    // With a target_ci the measurement then goes on until the 95% confidence interval
    // of the median is that tight, a point that settles quickly costing little and a
    // noisy one getting the samples it needs, up to max_repetitions. A third reason to
    // stop is the timeout. Whichever it was is recorded.
    Kokkos::Timer budget;
    int rep = 0;
    const double target = spec_.measure.target_ci;
    bool ci_reached = false;
    std::string stop_reason = "repetitions";
    while (true) {
      const bool minimum_done = rep >= spec_.measure.repetitions &&
                                budget.seconds() >= spec_.measure.min_time_s;
      if (minimum_done) {
        if (target <= 0.0) break;
        if (ci_reached) {
          stop_reason = "target_ci";
          break;
        }
        if (rep >= spec_.measure.max_repetitions) {
          stop_reason = "max_repetitions";
          break;
        }
      }
      if (spec_.measure.flush_cache) flush_cache();
      Kokkos::Timer t;
      for (int b = 0; b < batch; ++b) kernel->run();
      Kokkos::fence();
      rec.samples.add(t.seconds() / batch);
      ++rep;
      // Checked at growing intervals: sorting the samples at every repetition would
      // cost more than it saves on a long measurement.
      if (target > 0.0 && rep >= spec_.measure.repetitions &&
          rep % std::max(5, rep / 20) == 0) {
        const auto ci = rec.samples.median_interval(0.95);
        ci_reached =
            ci.coverage >= 0.95 && (ci.hi - ci.lo) / 2.0 <= target * rec.samples.median();
      }
      if (budget.seconds() > spec_.measure.timeout_s) {
        rec.notes["truncated"] = "timeout after " + std::to_string(rep) + " repetitions";
        stop_reason = "timeout";
        break;
      }
    }
    rec.notes["stop_reason"] = stop_reason;

    // A sample whose time is not much more than the cost of timing it says little about
    // the kernel: say so in the record (the driver counts them), not only in the numbers.
    rec.timer_overhead_s = timer_overhead_;
    if (!rec.samples.empty() && timer_overhead_ > 0.0) {
      const double sample = rec.samples.median() * rec.batch;
      if (sample > 0.0 && timer_overhead_ / sample > 0.05)
        rec.notes["short_kernel"] = "true";
    }

    rec.environment = environment_during(env_before, sample_environment());

    rec.cost = kernel->cost();
    rec.matrix_stats = ctx.matrix->stats_map();
    for (const auto& kv : kernel->metadata()) rec.notes[kv.first] = kv.second;

    if (spec_.verify.enabled && reference.size() > 0) {
      rec.verification = compare(kernel->result(), reference);
      // A comparison that was not made cannot have passed.
      rec.verification.passed =
          rec.verification.performed &&
          rec.verification.rel_2norm <= verify_tolerance(spec_, ctx.arith);
    }
    rec.ok = true;
  } catch (const std::exception& e) {
    // A single unsupported (format, algorithm) pair must not lose an hour of
    // queue time. Record it and carry on.
    rec.ok = false;
    rec.error = e.what();
  }
  return rec;
}

void Runner::run(const std::vector<RunSpec>& sweep) {
  const auto refs = reference_indices(spec_, sweep);

  // The points of each matrix, by index, and the matrices in order of first
  // appearance. Matrices stay grouped whatever the order inside them.
  std::vector<std::string> matrices;
  std::map<std::string, std::vector<std::size_t>> by_matrix;
  for (std::size_t i = 0; i < sweep.size(); ++i) {
    auto& group = by_matrix[sweep[i].matrix_id];
    if (group.empty()) matrices.push_back(sweep[i].matrix_id);
    group.push_back(i);
  }

  // One reference per matrix, computed before anything runs and kept for every
  // round: it must not depend on the order the points are visited in. Released
  // when this function returns, before Kokkos is finalized.
  std::map<std::string, result_view_t> references;
  for (const auto& m : matrices) {
    auto it = refs.find(m);
    if (!(spec_.verify.enabled && it != refs.end() && it->second >= 0)) continue;
    const auto ctx = build_context(spec_, sweep[it->second]);
    auto ref_kernel = KernelRegistry::instance().create(sweep[it->second].kernel);
    ref_kernel->setup(ctx);
    ref_kernel->run();
    Kokkos::fence();
    // Deep copy: the reference kernel dies at the end of this block and its view
    // would be released with it.
    result_view_t ref(Kokkos::view_alloc("slako::ref", Kokkos::WithoutInitializing),
                      ref_kernel->result().size());
    Kokkos::deep_copy(ref, ref_kernel->result());
    references[m] = ref;
  }

  // The machine's bandwidth ceiling, before any point runs: what the fractions of
  // bandwidth in the records are relative to.
  if (spec_.measure.bandwidth)
    bandwidth_ = measure_bandwidth(
        static_cast<std::size_t>(spec_.measure.bandwidth_array_mib) << 20);

  // What timing a run costs by itself (a timer read and a fence), measured once on the
  // idle machine: recorded with every point, to say how much of a short kernel's time it
  // is.
  timer_overhead_ = measure_timer_overhead();

  const int rounds = spec_.measure.rounds;
  const std::size_t total = sweep.size() * static_cast<std::size_t>(rounds);
  std::size_t done = 0;
  Kokkos::Timer sweep_clock;
  for (int round = 0; round < rounds; ++round) {
    for (std::size_t mi = 0; mi < matrices.size(); ++mi) {
      const auto& group = by_matrix[matrices[mi]];
      // A different order in every round and every matrix, from a seed that is
      // part of the experiment.
      const bool shuffled = spec_.measure.order == "shuffled";
      const auto order =
          shuffled ? shuffled_indices(group.size(), spec_.measure.order_seed +
                                                        1000003ull * round + 7919ull * mi)
                   : std::vector<std::size_t>();
      for (std::size_t k = 0; k < group.size(); ++k) {
        const std::size_t i = group[shuffled ? order[k] : k];
        if (on_begin) on_begin(done, total, sweep[i]);
        ++done;
        const auto ref = references.find(matrices[mi]);
        RunRecord rec = execute_one(
            sweep[i], ref == references.end() ? result_view_t() : ref->second);
        rec.round = round + round_offset;
        if (bandwidth_.measured()) rec.bandwidth = bandwidth_.as_map();
        rec.timer_overhead_s = timer_overhead_;
        rec.sweep_elapsed_s = sweep_clock.seconds();
        rec.timestamp_utc = utc_now_iso();
        // Streamed immediately: a job killed mid-sweep keeps every completed point.
        sink_(rec);
      }
    }
  }
}

}  // namespace slako