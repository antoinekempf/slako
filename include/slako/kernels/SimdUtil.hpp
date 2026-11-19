// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <type_traits>

#include <Kokkos_SIMD.hpp>

namespace slako {

// What the hand-rolled SIMD kernels (spmv_simd, spmv_sell_simd) share: the SIMD
// type for a value type, the matching index type, how many lanes there are, and
// whether x is gathered with Kokkos' own gather or lane by lane.

template <class S>
using simd_of = Kokkos::Experimental::simd<S>;

// NOT Kokkos::Experimental::simd<Index>: that picks Index's OWN native width,
// which is not simd<S>'s on any ISA where the two types differ in size -- e.g.
// on AVX2, simd<double> is 4-wide (256 bits / 64) but simd<int> is 8-wide
// (256 bits / 32). unchecked_gather_from needs exactly as many indices as the
// value vector has lanes, so the index type is pinned to the value type's own
// Abi instead of asking Kokkos to pick one for Index. Caught only by actually
// compiling for AVX2 (avx2_fixed_size<4> vs <8> is a hard compile error
// there); silently well-defined by coincidence on the NEON build this kernel
// was first written and tested against, which is exactly why this needed a
// second ISA to find. With `index_type` and `arith` as axes the same pairing
// now also covers fp32 values with 64-bit indices.
template <class S, class I>
using simd_index_of = Kokkos::Experimental::basic_simd<I, typename simd_of<S>::abi_type>;

// Whether the x entries are fetched with Kokkos' own gather, or lane by lane.
//
// Kokkos 5.2.2 has no usable gather for float on AVX2 (the fp32 and 32-bit
// index pairing fails to compile inside Kokkos_SIMD_AVX2.hpp), and an
// 8-lane vector of 64-bit indices -- what fp32 values would need -- does not
// exist there. So fp32 loads x one lane at a time into a register-sized
// buffer and builds the SIMD vector from it; fp64 keeps Kokkos' gather.
// `simd_gather` in the record says which one a point used, because the two are
// not the same kernel and a fp32/fp64 timing comparison has to know it.
//
// Checked: fp64 with int32 and int64 compiles for NEON (the native build, run)
// and x86 AVX2 (compile only); every combination compiles for NEON.
template <class S>
inline constexpr bool kNativeGather = std::is_same_v<S, double>;

// Not constexpr: basic_simd<T,Abi>::size is itself a runtime-callable
// integral_constant, and there is no need to force this through a constexpr
// path just to read it.
// A SIMD vector of `width` matrix values, in the precision of the vectors: a plain load
// when the matrix and the vectors share a type, a conversion lane by lane when they do
// not (mixed precision: values stored in float, vectors and sums in double).
template <class S, class V>
KOKKOS_INLINE_FUNCTION simd_of<S> load_values(const V* p, int width) {
  if constexpr (std::is_same_v<S, V>) {
    (void)width;
    return simd_of<S>(p, Kokkos::Experimental::element_aligned_tag{});
  } else {
    S lanes[64];  // far beyond any SIMD register
    for (int l = 0; l < width; ++l) lanes[l] = static_cast<S>(p[l]);
    return simd_of<S>(lanes, Kokkos::Experimental::element_aligned_tag{});
  }
}

template <class S>
inline int simd_width() {
  return static_cast<int>(simd_of<S>::size());
}

}  // namespace slako
