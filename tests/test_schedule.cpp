// SPDX-License-Identifier: CeCILL-B
// How the hand-rolled kernels share rows between threads: static, dynamic, balanced.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/core/Types.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/io/MatrixBundle.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/WorkSchedule.hpp>

namespace {

using slako::Format;
using slako::Schedule;

// The prefix sum of per-item work, on the device.
Kokkos::View<int*, Kokkos::DefaultExecutionSpace> prefix_of(
    const std::vector<int>& work) {
  Kokkos::View<int*, Kokkos::HostSpace> h("prefix_h", work.size() + 1);
  h(0) = 0;
  for (std::size_t i = 0; i < work.size(); ++i) h(i + 1) = h(i) + work[i];
  Kokkos::View<int*, Kokkos::DefaultExecutionSpace> d("prefix", work.size() + 1);
  Kokkos::deep_copy(d, h);
  return d;
}

// Every item visited exactly once?
bool visits_each_once(const slako::WorkSchedule<int>& sched, int n) {
  Kokkos::View<int*, Kokkos::DefaultExecutionSpace> hits("hits", std::max(n, 1));
  Kokkos::deep_copy(hits, 0);
  sched.for_each(
      "slako::test_visit",
      KOKKOS_LAMBDA(const int i) { Kokkos::atomic_add(&hits(i), 1); });
  Kokkos::fence();
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hits);
  for (int i = 0; i < n; ++i)
    if (h(i) != 1) return false;
  return true;
}

std::unique_ptr<slako::Kernel> run_point(const char* name, const slako::RunContext& ctx) {
  auto k = slako::KernelRegistry::instance().create(name);
  k->setup(ctx);
  k->run();
  Kokkos::fence();
  return k;
}

bool throws(const char* kernel, const slako::RunContext& ctx) {
  auto k = slako::KernelRegistry::instance().create(kernel);
  try {
    k->setup(ctx);
  } catch (...) {
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // --- the imbalance of an equal-rows split -------------------------------
    // One enormous row first: with 2 threads, thread 0 gets rows 0-1 (101 entries) and
    // thread 1 rows 2-3 (2): the busiest holds 101 of an average 51.5.
    {
      const auto off = prefix_of({100, 1, 1, 1});
      slako::WorkSchedule<int> s(Schedule::Static, off, 4, 2);
      assert(std::abs(s.static_imbalance() - 101.0 / 51.5) < 1e-12);
      // The same rows in the other order are balanced the other way: still 101 / 51.5.
      slako::WorkSchedule<int> one(Schedule::Static, off, 4, 1);
      assert(one.static_imbalance() == 1.0);  // one thread: nothing to balance
      slako::WorkSchedule<int> four(Schedule::Static, off, 4, 4);
      assert(std::abs(four.static_imbalance() - 100.0 / (103.0 / 4.0)) < 1e-12);
    }
    {
      const auto even = prefix_of(std::vector<int>(64, 5));
      for (int t : {1, 2, 4, 8, 16})
        assert(
            slako::WorkSchedule<int>(Schedule::Static, even, 64, t).static_imbalance() ==
            1.0);
      // Fewer items than threads: some threads idle, and it shows.
      const auto few = prefix_of({3, 3});
      assert(
          std::abs(
              slako::WorkSchedule<int>(Schedule::Static, few, 2, 4).static_imbalance() -
              2.0) < 1e-12);
      // Nothing to do is not a division by zero.
      const auto none = prefix_of({});
      assert(slako::WorkSchedule<int>(Schedule::Static, none, 0, 4).static_imbalance() ==
             1.0);
      const auto zeros = prefix_of({0, 0, 0});
      assert(slako::WorkSchedule<int>(Schedule::Static, zeros, 3, 2).static_imbalance() ==
             1.0);
    }

    // --- the balanced parts -------------------------------------------------
    {
      std::mt19937_64 rng(11);
      std::vector<int> work(1000);
      for (auto& w : work) w = 1 + static_cast<int>(rng() % 20);
      work[10] = 5000;  // one row far heavier than a part
      const auto off = prefix_of(work);
      const int total = std::accumulate(work.begin(), work.end(), 0);

      slako::WorkSchedule<int> s(Schedule::Balanced, off, 1000, 4);
      const auto b = s.part_bounds();
      assert(s.parts() == 32 && b.size() == 33);  // 8 parts per thread
      assert(b.front() == 0 && b.back() == 1000);
      for (std::size_t k = 1; k < b.size(); ++k)
        assert(b[k] >= b[k - 1]);  // contiguous, ordered
      // Every part but the ones holding the heavy row is near its share, and none exceeds
      // the share by more than the largest row.
      const double share = static_cast<double>(total) / 32.0;
      for (std::size_t k = 0; k + 1 < b.size(); ++k) {
        int w = 0;
        for (int i = b[k]; i < b[k + 1]; ++i) w += work[i];
        assert(w <= share + 5000 + 20);
      }
      // Deterministic.
      assert(slako::WorkSchedule<int>(Schedule::Balanced, off, 1000, 4).part_bounds() ==
             b);
    }

    // --- every item exactly once, for every schedule and size ---------------
    for (const auto kind : {Schedule::Static, Schedule::Dynamic, Schedule::Balanced})
      for (int n : {0, 1, 2, 7, 33, 1000}) {
        std::vector<int> work(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) work[i] = 1 + (i * 7) % 13;
        const auto off = prefix_of(work);
        for (int threads : {1, 3, 8})
          assert(visits_each_once(slako::WorkSchedule<int>(kind, off, n, threads), n));
      }

    // --- the axis -----------------------------------------------------------
    const auto accepted = slako::accepted_values("schedule");
    assert((accepted == std::vector<std::string>{"balanced", "dynamic", "static"}));
    slako::Schedule back;
    assert(slako::from_string("balanced", back) && back == Schedule::Balanced);
    assert(!slako::from_string("guided", back));

    // --- the kernels --------------------------------------------------------
    // A power-law graph with the hubs left in the first rows: the case a static split
    // gets wrong. Results must not depend on the schedule.
    const auto& g = slako::load_matrix_cached(
        "hubs", "rmat",
        {{"scale", "11"}, {"edge_factor", "8"}, {"seed", "3"}, {"scramble", "false"}});
    slako::RunContext base;
    base.matrix = &g;
    const auto ref_y = run_point("spmv", base)->result();
    const int concurrency =
        static_cast<int>(Kokkos::DefaultExecutionSpace().concurrency());

    struct Case {
      const char* kernel;
      Format format;
    };
    for (const Case c : {Case{"spmv_simd", Format::Csr}, Case{"spmv_sell", Format::Sell},
                         Case{"spmv_sell_simd", Format::Sell}}) {
      for (const auto kind : {Schedule::Static, Schedule::Dynamic, Schedule::Balanced}) {
        for (const int nv : {1, 3}) {
          if (nv > 1 && std::string(c.kernel) == "spmv_sell_simd")
            continue;  // one vector
          slako::RunContext ctx = base;
          ctx.format = c.format;
          ctx.sell_c = 8;
          ctx.schedule = kind;
          ctx.num_vectors = nv;
          const auto k = run_point(c.kernel, ctx);
          const auto v = slako::compare(k->result(), ref_y);
          assert(v.performed && v.rel_2norm < 1e-12);
          const auto meta = k->metadata();
          assert(meta.at("schedule") == slako::to_string(kind));
          assert(std::stod(meta.at("static_imbalance")) >= 1.0);
          assert((meta.count("schedule_parts") == 1) == (kind == Schedule::Balanced));
          // With hubs first and more than one thread, an equal-rows split is visibly
          // unbalanced.
          if (concurrency > 1 && std::string(c.kernel) == "spmv_simd")
            assert(std::stod(meta.at("static_imbalance")) > 1.2);
        }
      }
    }

    // KokkosKernels' spmv chooses its own schedule: refused, not ignored.
    slako::RunContext kk = base;
    kk.schedule = Schedule::Dynamic;
    assert(throws("spmv", kk));
    kk.schedule = Schedule::Static;
    assert(!throws("spmv", kk));
  }
  slako::clear_matrix_cache();
  std::cout << "schedule: ok (concurrency "
            << Kokkos::DefaultExecutionSpace().concurrency() << ")\n";
  return 0;
}
