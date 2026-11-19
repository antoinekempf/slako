// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <map>
#include <memory>
#include <string>

#include <Kokkos_Core.hpp>

#include <slako/core/Registry.hpp>
#include <slako/core/Result.hpp>
#include <slako/core/Types.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace slako {

// A fully resolved sweep point: what the runner hands a kernel.
struct RunContext {
  const MatrixBundle* matrix = nullptr;
  Format format = Format::Csr;
  int block_size = 1;
  Arith arith = Arith::Fp64;
  IndexType index_type = IndexType::Int32;
  // Number of right-hand sides: 1 is SpMV, more is SpMM (y_j = A x_j).
  int num_vectors = 1;
  // Only read when format is Sell.
  int sell_c = 8;
  int sell_sigma = 1;
  VectorLayout vector_layout = VectorLayout::Left;
  // How the hand-rolled kernels share rows between threads; `spmv` takes only Static.
  Schedule schedule = Schedule::Static;
  Reorder reorder = Reorder::Natural;
  SpmvAlgo algo = SpmvAlgo::Default;

  // Fixed and reported in the record: a benchmark whose input vector changes
  // between runs is not a benchmark.
  std::uint64_t seed = 20260825;

  // Free-form, from this kernel's own `params` entry in the experiment YAML
  // (`kernels: [{name: ..., params: {...}}]`) -- see
  // ExperimentSpec::KernelEntry. Empty for a kernel that takes none, and
  // never inspected outside the kernel that declared the keys: no other
  // framework code reads this map.
  std::map<std::string, std::string> options;
};

using result_view_t = Kokkos::View<scalar_t*, Kokkos::DefaultExecutionSpace>;

// The single interface a contributor implements.
//
// The contract, and why each method exists separately:
//   setup()   untimed by contract, but measured and reported. Conversion,
//             handle creation, allocation, first touch. Once per
//             configuration.
//   warmup()  defaults to run(). Override only if the first call must be
//             excluded for some other reason (autotuner probe, JIT).
//   run()     exactly one invocation. No fence inside: the runner fences, so
//             that cost is accounted identically for every kernel.
//   cost()    analytic flops and bytes, so derived rates are computed once by
//             the framework rather than ad hoc per kernel.
//   result()  device output, used by the runner to build the reference and to
//             compare against it. Empty if the kernel has no vector output.
//
// Anything holding a Kokkos::View in a static or a singleton must be released
// before Kokkos::finalize(); a View destroyed after finalize aborts the
// program. See clear_matrix_cache() and clear_flush_buffer().
class Kernel {
 public:
  virtual ~Kernel() = default;

  virtual std::string name() const = 0;
  virtual void setup(const RunContext&) = 0;
  virtual void warmup() { run(); }
  virtual void run() = 0;
  virtual Cost cost() const = 0;
  virtual result_view_t result() const { return {}; }

  // Merged into the record: algorithm actually selected, conversion time,
  // fill ratio, seed, and anything else specific to the kernel.
  virtual std::map<std::string, std::string> metadata() const { return {}; }
};

using KernelRegistry = Registry<Kernel>;

// Relative 2-norm difference, computed on device with KokkosBlas. No host
// copy: verification stays cheap enough to run on every point rather than
// being switched off "for performance".
//
// A kernel with no output (empty `got`) yields performed=false. A result whose
// size differs from the reference's throws: it is a failure to report, not a
// comparison to skip.
Verification compare(const result_view_t& got, const result_view_t& reference);

}  // namespace slako