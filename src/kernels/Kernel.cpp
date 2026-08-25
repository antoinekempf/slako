// SPDX-License-Identifier: BSD-3-Clause
#include <slako/kernels/Kernel.hpp>

#include <KokkosBlas1_axpby.hpp>
#include <KokkosBlas1_nrm2.hpp>

namespace slako {

Verification compare(const result_view_t& got, const result_view_t& reference) {
  Verification v;
  if (got.size() == 0 || got.size() != reference.size()) return v;

  // diff = got - reference, sur une vue temporaire : les deux opérandes
  // appartiennent à des noyaux vivants et ne doivent pas être écrasées.
  result_view_t diff(Kokkos::view_alloc("slako::diff", Kokkos::WithoutInitializing),
                     got.size());
  Kokkos::deep_copy(diff, got);
  KokkosBlas::axpby(scalar_t{-1}, reference, scalar_t{1}, diff);

  const double num = KokkosBlas::nrm2(diff);
  const double den = KokkosBlas::nrm2(reference);

  v.performed = true;
  // Référence nulle : on bascule sur l'erreur absolue plutôt que de diviser
  // par zéro et de rapporter un NaN qui passerait pour un échec de calcul.
  v.rel_2norm = (den > 0.0) ? num / den : num;
  return v;
}

}  // namespace slako