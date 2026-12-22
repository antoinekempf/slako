// SPDX-License-Identifier: CeCILL-B
#include <slako/core/Bandwidth.hpp>

#include <algorithm>
#include <limits>
#include <sstream>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include <slako/core/Provenance.hpp>

namespace slako {

std::map<std::string, double> BandwidthCeiling::as_map() const {
  return {{"read_gbps", read_gbps},
          {"triad_gbps", triad_gbps},
          {"array_bytes", array_bytes},
          {"concurrency", static_cast<double>(concurrency)}};
}

std::size_t default_bandwidth_array_bytes() {
  constexpr std::size_t kMin = std::size_t(128) << 20;
  const double llc = Provenance::capture().llc_bytes;  // 0 when undeterminable
  return llc > 0 ? std::max(kMin, static_cast<std::size_t>(4.0 * llc)) : kMin;
}

BandwidthCeiling measure_bandwidth(std::size_t array_bytes, int repeats) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  if (array_bytes == 0) array_bytes = default_bandwidth_array_bytes();
  repeats = std::max(repeats, 1);
  const std::size_t n = std::max<std::size_t>(array_bytes / sizeof(double), 1);

  Kokkos::View<double*, exec_space> a(
      Kokkos::view_alloc(std::string("slako::bw_a"), Kokkos::WithoutInitializing), n);
  Kokkos::View<double*, exec_space> b(
      Kokkos::view_alloc(std::string("slako::bw_b"), Kokkos::WithoutInitializing), n);
  Kokkos::View<double*, exec_space> c(
      Kokkos::view_alloc(std::string("slako::bw_c"), Kokkos::WithoutInitializing), n);

  // First touch by the threads that will use each part.
  Kokkos::parallel_for(
      "slako::bw_init", Kokkos::RangePolicy<exec_space>(0, n),
      KOKKOS_LAMBDA(const std::size_t i) {
        a(i) = 0.0;
        b(i) = 1.0;
        c(i) = 2.0;
      });
  Kokkos::fence();

  auto triad = [&]() {
    Kokkos::parallel_for(
        "slako::bw_triad", Kokkos::RangePolicy<exec_space>(0, n),
        KOKKOS_LAMBDA(const std::size_t i) { a(i) = b(i) + 3.0 * c(i); });
    Kokkos::fence();
  };
  // A plain `acc += b(i)` is one chain of dependent additions that the compiler may
  // not reorder, so it is limited by the latency of an addition (a few GB/s on one
  // core, growing with the thread count) and says nothing about memory. Each step
  // here sums a block of independent elements in a tree, which leaves the loads free
  // to run at the speed of the memory.
  //
  // On a GPU it is the other way round: one element per thread is what lets a warp or
  // wavefront read a cache line together, and a block per thread is what slows it down.
  constexpr bool on_gpu = !std::is_same_v<exec_space, Kokkos::DefaultHostExecutionSpace>;
  constexpr std::size_t kBlock = on_gpu ? 1 : 16;
  const std::size_t blocks = n / kBlock;
  double sink = 0.0;
  auto read = [&]() {
    double sum = 0.0;
    Kokkos::parallel_reduce(
        "slako::bw_read", Kokkos::RangePolicy<exec_space>(0, blocks),
        KOKKOS_LAMBDA(const std::size_t j, double& acc) {
          if (kBlock == 1) {
            acc += b(j);
          } else {
            const std::size_t i = j * kBlock;
            const double s01 = (b(i) + b(i + 1)) + (b(i + 2) + b(i + 3));
            const double s23 = (b(i + 4) + b(i + 5)) + (b(i + 6) + b(i + 7));
            const double s45 = (b(i + 8) + b(i + 9)) + (b(i + 10) + b(i + 11));
            const double s67 = (b(i + 12) + b(i + 13)) + (b(i + 14) + b(i + 15));
            acc += (s01 + s23) + (s45 + s67);
          }
        },
        sum);
    Kokkos::fence();
    sink += sum;
  };

  triad();  // warm-up: pages, threads, clocks
  read();
  double best_triad = std::numeric_limits<double>::max();
  double best_read = std::numeric_limits<double>::max();
  for (int r = 0; r < repeats; ++r) {
    Kokkos::Timer t1;
    triad();
    best_triad = std::min(best_triad, t1.seconds());
    Kokkos::Timer t2;
    read();
    best_read = std::min(best_read, t2.seconds());
  }
  // Keep the reductions observable.
  static volatile double keep;
  keep = sink;
  (void)keep;

  BandwidthCeiling out;
  out.array_bytes = static_cast<double>(n * sizeof(double));
  out.triad_gbps = 3.0 * static_cast<double>(n) * sizeof(double) / best_triad / 1e9;
  // Only whole blocks are read: count the bytes actually read.
  out.read_gbps = static_cast<double>(blocks * kBlock) * sizeof(double) / best_read / 1e9;
  out.concurrency = static_cast<int>(exec_space().concurrency());
  return out;
}

std::string bandwidth_warning(const BandwidthCeiling& start, const BandwidthCeiling& end,
                              double min_ratio) {
  if (!start.measured() || !end.measured()) return "";
  if (end.read_gbps >= min_ratio * start.read_gbps) return "";
  std::ostringstream os;
  os.setf(std::ios::fixed);
  os.precision(1);
  os << "the machine moved less data per second at the end of the run than at its start "
        "(read bandwidth "
     << start.read_gbps << " GB/s, then " << end.read_gbps
     << " GB/s): the fractions of bandwidth in the records are against the first figure";
  return os.str();
}

}  // namespace slako
