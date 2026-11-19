// SPDX-License-Identifier: CeCILL-B
#pragma once

namespace slako {

// Every sample is a Kokkos::Timer read around `run()` and a fence. When the kernel is
// long that costs nothing; when it is a few microseconds, the timer and the fence are a
// visible part of what is measured, and a point that is "faster" for being cache-resident
// is also more inflated by it. The cost is measured here, on an idle execution space, so
// it can be recorded and compared with each point's time.

// The median, over `samples` reads, of `Kokkos::Timer t; Kokkos::fence(); t.seconds();`
// with nothing in between. A median, not a mean: the first reads are slower and a
// transient only ever adds. Needs Kokkos initialised.
double measure_timer_overhead(int samples = 2000);

// How many back-to-back runs one sample should time so that the overhead is at most
// `target_fraction` of it: ceil(overhead / (target_fraction * single_run_s)), clamped to
// [1, max_batch]. 1 when the kernel is already long enough, and when either figure is
// unusable (not positive).
int choose_batch(double single_run_s, double overhead_s, double target_fraction = 0.02,
                 int max_batch = 1000);

}  // namespace slako
