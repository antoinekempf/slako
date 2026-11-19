// SPDX-License-Identifier: CeCILL-B
#include <slako/core/TimerOverhead.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include <Kokkos_Core.hpp>

namespace slako {

double measure_timer_overhead(int samples) {
  samples = std::max(samples, 1);
  std::vector<double> t(static_cast<std::size_t>(samples));
  for (auto& s : t) {
    Kokkos::Timer timer;
    Kokkos::fence();
    s = timer.seconds();
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int choose_batch(double single_run_s, double overhead_s, double target_fraction,
                 int max_batch) {
  if (!(single_run_s > 0.0) || !(overhead_s > 0.0) || !(target_fraction > 0.0)) return 1;
  const double wanted = std::ceil(overhead_s / (target_fraction * single_run_s));
  if (wanted >= static_cast<double>(max_batch)) return std::max(max_batch, 1);
  return std::max(static_cast<int>(wanted), 1);
}

}  // namespace slako
