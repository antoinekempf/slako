// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include <Kokkos_Core.hpp>

#include <slako/core/Types.hpp>

namespace slako {

// How the hand-rolled kernels share their rows (or slices) between threads. A plain
// parallel loop gives every thread the same NUMBER of rows; what a row costs is its
// number of stored entries, so on a matrix with a few enormous rows (a power-law graph) a
// few threads hold most of the work and the others wait. Built once per point, in
// setup().
//
// `offsets` is the prefix sum of the work per item: the row map of a CSR matrix, the
// slice offsets of a SELL one; the work of item i is offsets(i+1) - offsets(i).
template <class I>
class WorkSchedule {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;

  WorkSchedule() = default;

  // `concurrency` is the number of threads the loop will run on; it is a parameter so
  // that the balance can be computed (and tested) for any thread count.
  template <class Offsets>
  WorkSchedule(Schedule kind, const Offsets& offsets, I n, int concurrency)
      : kind_(kind), n_(n), threads_(std::max(concurrency, 1)) {
    Kokkos::View<I*, Kokkos::HostSpace> h(
        Kokkos::view_alloc(std::string("slako::sched_offsets"),
                           Kokkos::WithoutInitializing),
        offsets.extent(0));
    Kokkos::deep_copy(h, offsets);
    off_.assign(h.data(), h.data() + h.extent(0));

    static_imbalance_ = imbalance_of_equal_rows();
    // About 32 chunks per thread for dynamic: small enough to balance, large enough that
    // handing them out is not the work. Between 1 and 256 items.
    chunk_ = static_cast<int>(std::clamp<long long>(
        static_cast<long long>(n_) / (static_cast<long long>(threads_) * 32), 1, 256));
    if (kind_ == Schedule::Balanced) build_parts();
  }

  Schedule kind() const { return kind_; }
  // Parts handed out by Balanced (0 otherwise).
  I parts() const { return parts_; }
  // max over threads of the work an equal-rows split gives it, over the mean: 1 is
  // perfectly balanced, 4 on 8 threads means the busiest thread has 4x its share. A
  // property of the matrix and the thread count, whatever schedule is in use.
  double static_imbalance() const { return static_imbalance_; }

  // Runs body(i) for every i in [0, n), shared between the threads as the schedule says.
  template <class Body>
  void for_each(const char* label, Body body) const {
    switch (kind_) {
      case Schedule::Static:
        Kokkos::parallel_for(label, Kokkos::RangePolicy<exec_space>(0, n_), body);
        break;
      case Schedule::Dynamic: {
        Kokkos::RangePolicy<exec_space, Kokkos::Schedule<Kokkos::Dynamic>> policy(0, n_);
        policy.set_chunk_size(chunk_);
        Kokkos::parallel_for(label, policy, body);
        break;
      }
      case Schedule::Balanced: {
        const auto bounds = bounds_;
        Kokkos::RangePolicy<exec_space, Kokkos::Schedule<Kokkos::Dynamic>> policy(0,
                                                                                  parts_);
        policy.set_chunk_size(1);
        Kokkos::parallel_for(
            label, policy, KOKKOS_LAMBDA(const I p) {
              for (I i = bounds(p); i < bounds(p + 1); ++i) body(i);
            });
        break;
      }
    }
  }

 private:
  I work(I lo, I hi) const { return off_[hi] - off_[lo]; }

  // The equal-rows split: thread t gets rows [t*chunk, (t+1)*chunk) with chunk =
  // ceil(n/T).
  double imbalance_of_equal_rows() const {
    if (n_ <= 0) return 1.0;
    const double total = static_cast<double>(work(0, n_));
    if (total <= 0.0) return 1.0;
    const I chunk =
        static_cast<I>((static_cast<long long>(n_) + threads_ - 1) / threads_);
    double busiest = 0.0;
    for (int t = 0; t < threads_; ++t) {
      const I lo = std::min<I>(static_cast<I>(static_cast<long long>(t) * chunk), n_);
      const I hi = std::min<I>(static_cast<I>(static_cast<long long>(t + 1) * chunk), n_);
      busiest = std::max(busiest, static_cast<double>(work(lo, hi)));
    }
    return busiest / (total / threads_);
  }

  // Contiguous parts of about equal work: 8 per thread, so that handing them out
  // dynamically evens out what a cut could not (a single row heavier than a part).
  void build_parts() {
    if (n_ <= 0) {
      parts_ = 0;
      return;
    }
    const long long wanted = static_cast<long long>(threads_) * 8;
    parts_ = static_cast<I>(std::min<long long>(wanted, n_));
    std::vector<I> cut(static_cast<std::size_t>(parts_) + 1);
    cut[0] = 0;
    const double total = static_cast<double>(off_[n_]);
    for (I k = 1; k < parts_; ++k) {
      const double target = total * static_cast<double>(k) / static_cast<double>(parts_);
      // first item whose prefix reaches the target
      const auto it = std::lower_bound(off_.begin(), off_.begin() + n_ + 1, target,
                                       [](I prefix, double t) { return prefix < t; });
      cut[k] = std::max<I>(cut[k - 1], static_cast<I>(it - off_.begin()));
    }
    cut[parts_] = n_;
    for (I k = 1; k <= parts_; ++k) cut[k] = std::max(cut[k], cut[k - 1]);

    bounds_ = Kokkos::View<I*, exec_space>(
        Kokkos::view_alloc(std::string("slako::sched_bounds"),
                           Kokkos::WithoutInitializing),
        cut.size());
    Kokkos::View<I*, Kokkos::HostSpace> h(cut.data(), cut.size());
    Kokkos::deep_copy(bounds_, h);
  }

  Schedule kind_ = Schedule::Static;
  I n_ = 0;
  int threads_ = 1;
  int chunk_ = 1;
  I parts_ = 0;
  double static_imbalance_ = 1.0;
  std::vector<I> off_;                   // the prefix sums, on the host
  Kokkos::View<I*, exec_space> bounds_;  // Balanced: the n+1 cut points of the parts

 public:
  // The cut points of the parts, on the host (for tests): parts()+1 values from 0 to n.
  std::vector<I> part_bounds() const {
    std::vector<I> out(static_cast<std::size_t>(parts_) + (parts_ > 0 ? 1 : 0));
    if (parts_ > 0) {
      Kokkos::View<I*, Kokkos::HostSpace> h(out.data(), out.size());
      Kokkos::deep_copy(h, bounds_);
    }
    return out;
  }
};

}  // namespace slako
