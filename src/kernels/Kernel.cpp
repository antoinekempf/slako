// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/Kernel.hpp>

#include <KokkosBlas1_axpby.hpp>
#include <KokkosBlas1_nrm2.hpp>

#include <stdexcept>
#include <string>

namespace slako {

Verification compare(const result_view_t& got, const result_view_t& reference) {
  Verification v;
  // No output at all is "not performed" (a kernel with no vector result is
  // allowed). An output of the wrong size is not: comparing nothing and calling
  // it fine would let a kernel that returns the wrong thing pass.
  if (got.size() == 0) return v;
  if (got.size() != reference.size())
    throw std::runtime_error("slako: the result has " + std::to_string(got.size()) +
                             " entries, the reference has " +
                             std::to_string(reference.size()));

  result_view_t diff(Kokkos::view_alloc("slako::diff", Kokkos::WithoutInitializing),
                     got.size());
  Kokkos::deep_copy(diff, got);
  KokkosBlas::axpby(scalar_t{-1}, reference, scalar_t{1}, diff);

  const double num = KokkosBlas::nrm2(diff);
  const double den = KokkosBlas::nrm2(reference);

  v.performed = true;
  v.rel_2norm = (den > 0.0) ? num / den : num;
  return v;
}

}  // namespace slako