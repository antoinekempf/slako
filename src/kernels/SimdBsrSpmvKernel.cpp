// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SimdBsrSpmvKernel.hpp>

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <map>
#include <string>
#include <Kokkos_SIMD.hpp>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/SimdUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>

namespace slako {
namespace {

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
      throw std::runtime_error("slako: spmv_bsr_simd supports block_size in {2, 4, 8, 16}");
  }
}

}  // namespace

template <class S, class I, class V>
void SimdBsrSpmvKernel<S, I, V>::setup(const RunContext& ctx) {
  if (ctx.format != Format::Bsr)
    throw std::runtime_error("slako: spmv_bsr_simd only supports format=bsr");
  if (ctx.num_vectors != 1)
    throw std::runtime_error("slako: spmv_bsr_simd is SpMV only (num_vectors=1)");
  if (ctx.algo != SpmvAlgo::Default)
    throw std::runtime_error(
        "slako: spmv_bsr_simd has no algorithm choice: use spmv_algorithm: default");
  const auto abi_it = ctx.options.find("abi");
  const std::string abi = abi_it == ctx.options.end() ? "native" : abi_it->second;
  if (abi != "native" && abi != "scalar")
    throw std::runtime_error(
        "slako: spmv_bsr_simd param abi must be native or scalar (got " + abi + ")");
  scalar_abi_ = (abi == "scalar");
  const int b = ctx.block_size;
  const int width = scalar_abi_ ? 1 : simd_width<S>();
  // One SIMD vector must fit in one block column, and tile it exactly.
  if (width > b || b % width != 0)
    throw std::runtime_error("slako: spmv_bsr_simd needs simd_width <= block_size and "
                             "block_size % simd_width == 0 (simd_width=" +
                             std::to_string(width) + ", block_size=" + std::to_string(b) + ")");

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, Format::Bsr, b, ctx.reorder, ctx.seed);
  const auto& A = op_.bsr();

  const auto t0 = std::chrono::steady_clock::now();
  vals_cm_ = repack_column_major<V>(A.values, static_cast<std::int64_t>(A.nnz()), b);
  Kokkos::fence();
  repack_time_s_ =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  sched_ = WorkSchedule<I>(ctx.schedule, A.graph.row_map, A.numRows(),
                           static_cast<int>(exec_space().concurrency()));
  buf_ = VectorBuffers<S, I, V>(op_, ctx.seed);
  cost_ = op_.spmv_cost(*ctx.matrix);  // same traffic model as the native BSR spmv
  Kokkos::fence();
}

template <class S, class I, class V>
void SimdBsrSpmvKernel<S, I, V>::run() {
  using scalar_simd_t =
      Kokkos::Experimental::basic_simd<S, Kokkos::Experimental::simd_abi::scalar>;
  with_block_size(ctx_.block_size, [&](auto bc) {
    constexpr int B = decltype(bc)::value;
    if (scalar_abi_)
      bsr_simd_single<scalar_simd_t, B, S, I, V>(op_.bsr(), vals_cm_, buf_.x(), buf_.y(), sched_);
    else
      bsr_simd_single<simd_of<S>, B, S, I, V>(op_.bsr(), vals_cm_, buf_.x(), buf_.y(), sched_);
  });
}

template <class S, class I, class V>
result_view_t SimdBsrSpmvKernel<S, I, V>::result() const {
  return buf_.result(op_);
}

template <class S, class I, class V>
std::map<std::string, std::string> SimdBsrSpmvKernel<S, I, V>::metadata() const {
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"block_size", std::to_string(ctx_.block_size)},
      {"block_layout", "column_major"},
      {"simd_abi", scalar_abi_ ? "scalar" : "native"},
      {"simd_width", std::to_string(scalar_abi_ ? 1 : simd_width<S>())},
      {"repack_time_s", std::to_string(repack_time_s_)},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"schedule", to_string(ctx_.schedule)},
      {"static_imbalance", std::to_string(sched_.static_imbalance())},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"seed", std::to_string(ctx_.seed)}};
  if (ctx_.schedule == Schedule::Balanced)
    m["schedule_parts"] = std::to_string(sched_.parts());
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

namespace {
struct SimdBsrFactory {
  template <class S, class I, class V>
  static std::unique_ptr<Kernel> make() {
    return std::make_unique<SimdBsrSpmvKernel<S, I, V>>();
  }
};

}  // namespace

SLAKO_REGISTER(KernelRegistry, "spmv_bsr_simd",
               "y <- A*x, BSR, hand-rolled with Kokkos::Experimental::simd "
               "(blocks repacked column-major)",
               [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_bsr_simd", &make_typed_kernel<SimdBsrFactory>));
               });

}  // namespace slako
