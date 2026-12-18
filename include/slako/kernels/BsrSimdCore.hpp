// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <Kokkos_Core.hpp>
#include <Kokkos_SIMD.hpp>

#include <slako/format/Operator.hpp>
#include <slako/kernels/WorkSchedule.hpp>

namespace slako::bsr_simd {

// KokkosKernels stores each block row-major (LayoutRight). Repack to
// column-major so that one block column is contiguous: out[K*b*b + c*b + r]
// = in[K*b*b + r*b + c]. Parallel over blocks, so first touch follows the
// same static partition as the compute loop.
template <class V, class In>
Kokkos::View<V*, Kokkos::DefaultExecutionSpace> repack_column_major(const In& in,
                                                                    std::int64_t nnzb,
                                                                    int b) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  Kokkos::View<V*, exec_space> out(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "slako::bsr_simd_vals"),
      in.extent(0));
  Kokkos::parallel_for(
      "slako::bsr_simd_repack", Kokkos::RangePolicy<exec_space>(0, nnzb),
      KOKKOS_LAMBDA(const std::int64_t K) {
        const std::int64_t base = K * b * b;
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < b; ++r) out(base + c * b + r) = in(base + r * b + c);
      });
  return out;
}

// Same repack, but written one block row per iteration over the same RangePolicy as the
// Static SpMV loop, so that each thread first-touches the pages it will read (NUMA).
template <class V, class In, class RowMap>
Kokkos::View<V*, Kokkos::DefaultExecutionSpace> repack_column_major_rows(const In& in,
                                                                         const RowMap& row_map,
                                                                         int b) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  const std::int64_t n_rows = static_cast<std::int64_t>(row_map.extent(0)) - 1;
  Kokkos::View<V*, exec_space> out(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "slako::bsr_simd_vals"), in.extent(0));
  Kokkos::parallel_for(
      "slako::bsr_simd_repack_rows", Kokkos::RangePolicy<exec_space>(0, n_rows),
      KOKKOS_LAMBDA(const std::int64_t i) {
        for (std::int64_t K = row_map(i); K < static_cast<std::int64_t>(row_map(i + 1)); ++K) {
          const std::int64_t base = K * b * b;
          for (int c = 0; c < b; ++c)
            for (int r = 0; r < b; ++r) out(base + c * b + r) = in(base + r * b + c);
        }
      });
  return out;
}

// A SIMD vector of one block column, in the precision of the vectors. Like
// load_values() in SimdUtil.hpp, but for any SIMD type (native or scalar ABI).
template <class SimdT, class S, class V>
KOKKOS_INLINE_FUNCTION SimdT load_block_column(const V* p, int width) {
  if constexpr (std::is_same_v<S, V>) {
    (void)width;
    return SimdT(p, Kokkos::Experimental::element_aligned_tag{});
  } else {
    S lanes[64];  // far beyond any SIMD register
    for (int l = 0; l < width; ++l) lanes[l] = static_cast<S>(p[l]);
    return SimdT(lanes, Kokkos::Experimental::element_aligned_tag{});
  }
}

// y = A x, one block row per iteration. SIMD runs across the rows of a block:
// acc[c] += (column c of the block) * broadcast(x[b*j + c]). One accumulator per
// block column keeps the b FMA chains independent; they are summed once per
// block row. B is a compile-time constant so acc[] stays in registers. SimdT is
// the SIMD type of the vectors: the native one, or the 1-lane scalar ABI that
// isolates what the SIMD width brings with the same code.
template <class SimdT, int B, class S, class I, class V>
void bsr_simd_single(const typename OperatorT<S, I, V>::bsr_t& A,
                     const Kokkos::View<V*, Kokkos::DefaultExecutionSpace>& vals_cm,
                     const typename OperatorT<S, I, V>::vec_t& x,
                     const typename OperatorT<S, I, V>::vec_t& y,
                     const WorkSchedule<I>& sched) {
  using simd_t = SimdT;
  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;
  const V* vals = vals_cm.data();
  const S* xp = x.data();
  S* yp = y.data();
  const int width = static_cast<int>(simd_t::size());

  sched.for_each(
      "slako::spmv_bsr_simd", KOKKOS_LAMBDA(const I i) {
        for (int r0 = 0; r0 < B; r0 += width) {
          simd_t acc[B];
          for (int c = 0; c < B; ++c) acc[c] = simd_t(S{0});
          for (I k = row_map(i); k < row_map(i + 1); ++k) {
            const S* xj = xp + static_cast<std::int64_t>(entries(k)) * B;
            const V* blk = vals + static_cast<std::int64_t>(k) * B * B + r0;
            for (int c = 0; c < B; ++c)
              acc[c] = Kokkos::fma(load_block_column<simd_t, S, V>(blk + c * B, width),
                                   simd_t(xj[c]), acc[c]);
          }
          for (int s = B / 2; s >= 1; s /= 2)
            for (int c = 0; c < s; ++c) acc[c] = acc[c] + acc[c + s];
          Kokkos::Experimental::simd_unchecked_store(
              acc[0], yp + static_cast<std::int64_t>(i) * B + r0,
              Kokkos::Experimental::element_aligned_tag{});
        }
      });
}

// Runtime block size -> compile-time B.
template <class F>
void with_block_size(int b, F&& f) {
  switch (b) {
    case 2:  f(std::integral_constant<int, 2>{});  break;
    case 4:  f(std::integral_constant<int, 4>{});  break;
    case 8:  f(std::integral_constant<int, 8>{});  break;
    case 16: f(std::integral_constant<int, 16>{}); break;
    default:
      throw std::runtime_error(
          "slako: the SIMD BSR kernels support block_size in {2, 4, 8, 16}");
  }
}

}  // namespace slako::bsr_simd
