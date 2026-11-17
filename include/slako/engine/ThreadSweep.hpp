// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace slako {

// Running one experiment at several thread counts (`slako_engine run exp.yaml
// --threads 1,2,4,8`). Kokkos fixes its thread count when it starts, so each count
// is a separate process; the driver relaunches itself once per count and every
// process appends to the same result file, told apart by `provenance.concurrency`.
// These are the pieces of that, apart from the process handling so they can be
// tested.

// "1,2,4,8" -> {1, 2, 4, 8}, in the order given. Each count is a positive integer
// (at most 4096) and appears once: a count twice would be two identical records
// that look like a repeat, and repeating is what --thread-rounds is for.
// Throws std::runtime_error with the offending token otherwise.
std::vector<int> parse_thread_list(const std::string& list);

// The thread counts of each pass over the list. One pass keeps the order given
// (ascending is what a scaling curve reads best in). With several, every pass
// visits the counts in its own seeded random order, so that a count does not
// always run at the same moment of the machine's life: a drift (thermal, battery)
// would otherwise line up with the thread count and look like scaling.
std::vector<std::vector<int>> thread_passes(const std::vector<int>& counts, int passes,
                                            unsigned long long seed = 20260825ull);

// The environment variables to set for a child running with `threads` threads. The
// thread count always. Placement (`OMP_PROC_BIND=spread`, `OMP_PLACES=threads`, the
// pairing Kokkos recommends) only when the caller has not set it: the user's own
// choice wins. `lookup` returns a variable's value, or "" if unset.
std::vector<std::pair<std::string, std::string>> thread_env(
    int threads, const std::function<std::string(const std::string&)>& lookup);

}  // namespace slako
