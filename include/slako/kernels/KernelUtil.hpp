// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>

#include <slako/kernels/Kernel.hpp>

namespace slako {

// True when the kernels run on a device of their own (HIP, CUDA, SYCL) rather than on
// the host's cores.
inline constexpr bool kOnGpu =
    !std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

// KokkosKernels 5.2.2's BSR SpMV has a GPU path of its own, whose block GEMV takes the
// matrix values and the vectors in one type only: with V != S it does not compile there.
// On the host it does.
template <class S, class V>
inline constexpr bool kNativeBsrSpmv = std::is_same_v<S, V> || !kOnGpu;

inline constexpr const char* kNoMixedBsrOnGpu =
    "slako: KokkosKernels' BSR SpMV needs the matrix and the vectors in one precision on "
    "a GPU (its block GEMV does not compile otherwise): with arith=mixed use the csr, "
    "ell "
    "or sell formats";

// The input vector of a sweep point, in the point's own scalar type.
//
// It is ALWAYS drawn in fp64 and then converted. Drawing in fp32 would give a
// different vector from the fp64 reference's (same seed, different generator
// output), and an fp32 point would then be compared against a result computed
// from other data: the verification would measure the vectors, not the
// arithmetic. Converted, the only difference left is the rounding being
// studied. For fp64 this is exactly the vector the kernels always used.
template <class S>
Kokkos::View<S*, Kokkos::DefaultExecutionSpace> make_random_x(const char* label,
                                                              std::size_t n,
                                                              std::uint64_t seed) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  result_view_t x64(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing),
                    n);
  Kokkos::Random_XorShift64_Pool<exec_space> pool(seed);
  Kokkos::fill_random(x64, pool, scalar_t{-1}, scalar_t{1});
  if constexpr (std::is_same_v<S, scalar_t>) {
    return x64;
  } else {
    Kokkos::View<S*, exec_space> x(
        Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), n);
    Kokkos::parallel_for(
        "slako::convert_x", Kokkos::RangePolicy<exec_space>(0, n),
        KOKKOS_LAMBDA(const std::size_t i) { x(i) = static_cast<S>(x64(i)); });
    Kokkos::fence();
    return x;
  }
}

// A kernel's output, in the fp64 form Kernel::result() promises. For fp64 it is
// the output itself; for another scalar type it is converted into `cache`.
// Called from result(), outside the timed region.
template <class S>
result_view_t to_result(const Kokkos::View<S*, Kokkos::DefaultExecutionSpace>& y,
                        result_view_t& cache) {
  if constexpr (std::is_same_v<S, scalar_t>) {
    return y;
  } else {
    if (cache.extent(0) != y.extent(0))
      cache = result_view_t(
          Kokkos::view_alloc("slako::result64", Kokkos::WithoutInitializing),
          y.extent(0));
    const auto out = cache;
    Kokkos::parallel_for(
        "slako::convert_y",
        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, y.extent(0)),
        KOKKOS_LAMBDA(const std::size_t i) { out(i) = static_cast<scalar_t>(y(i)); });
    Kokkos::fence();
    return cache;
  }
}

}  // namespace slako
