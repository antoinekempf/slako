// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>

#include <Kokkos_Core.hpp>

namespace slako::cg {

// BLAS-1 helpers shared by every CG variant, so that the variants differ only by
// their SpMV. Plain Kokkos range policies: the same static split of the rows as
// the SpMV, which keeps first-touch placement consistent across CMGs.

template <class Vec>
using policy_t =
    Kokkos::RangePolicy<typename Vec::execution_space, Kokkos::IndexType<std::int64_t>>;

// a . b
template <class Vec>
typename Vec::non_const_value_type dot(const Vec& a, const Vec& b) {
  using S = typename Vec::non_const_value_type;
  S result{};
  Kokkos::parallel_reduce(
      "slako::cg::dot", policy_t<Vec>(0, static_cast<std::int64_t>(a.extent(0))),
      KOKKOS_LAMBDA(const std::int64_t i, S& acc) { acc += a(i) * b(i); }, result);
  return result;
}

// y = y + alpha * x
template <class Vec>
void axpy(typename Vec::non_const_value_type alpha, const Vec& x, const Vec& y) {
  Kokkos::parallel_for(
      "slako::cg::axpy", policy_t<Vec>(0, static_cast<std::int64_t>(y.extent(0))),
      KOKKOS_LAMBDA(const std::int64_t i) { y(i) += alpha * x(i); });
}

// y = x + beta * y
template <class Vec>
void xpay(const Vec& x, typename Vec::non_const_value_type beta, const Vec& y) {
  Kokkos::parallel_for(
      "slako::cg::xpay", policy_t<Vec>(0, static_cast<std::int64_t>(y.extent(0))),
      KOKKOS_LAMBDA(const std::int64_t i) { y(i) = x(i) + beta * y(i); });
}

}  // namespace slako::cg
