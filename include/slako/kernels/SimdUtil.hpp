// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <type_traits>
#include <cstdint>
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

// That pairing needs a vector of Index on the value type's own Abi. It exists on
// NEON and, while deprecated code is compiled, as the half-size int32 vectors
// of AVX2/AVX512. It does not exist on SVE: basic_simd<int, sve_fixed_size<8>> is
// declared but never defined. Where it is missing, the index vector is an
// integer as wide as the value type, and load_gather_indices() widens the
// matrix's indices into it.
namespace detail {
template <class T, class = void>
struct is_complete : std::false_type {};
template <class T>
struct is_complete<T, std::void_t<decltype(sizeof(T))>> : std::true_type {};
}  // namespace detail

template <class S, class I>
using same_abi_index_simd_t =
    Kokkos::Experimental::basic_simd<I, typename simd_of<S>::abi_type>;

template <class S>
using wide_index_t = std::conditional_t<sizeof(S) == 8, std::int64_t, std::int32_t>;

template <class S, class I>
inline constexpr bool kSameAbiIndexExists =
    detail::is_complete<same_abi_index_simd_t<S, I>>::value;

template <class S, class I>
using simd_index_of =
    std::conditional_t<kSameAbiIndexExists<S, I>, same_abi_index_simd_t<S, I>,
                       Kokkos::Experimental::basic_simd<wide_index_t<S>,
                                                        typename simd_of<S>::abi_type>>;

// Whether the x entries are fetched with Kokkos' own gather, or lane by lane.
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

// A SIMD vector of `width` column indices read from the matrix: a plain load when
// the index vector has the matrix's index type, a widening copy otherwise.
template <class S, class I>
KOKKOS_INLINE_FUNCTION simd_index_of<S, I> load_gather_indices(const I* p, int width) {
  using index_t = simd_index_of<S, I>;
  using elem_t = typename index_t::value_type;
  if constexpr (std::is_same_v<elem_t, I>) {
    (void)width;
    return index_t(p, Kokkos::Experimental::element_aligned_tag{});
  } else {
    elem_t lanes[64];  // far beyond any SIMD register
    for (int l = 0; l < width; ++l) lanes[l] = static_cast<elem_t>(p[l]);
    return index_t(lanes, Kokkos::Experimental::element_aligned_tag{});
  }
}

}  // namespace slako
