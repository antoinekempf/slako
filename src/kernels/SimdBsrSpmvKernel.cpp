// SPDX-License-Identifier: CeCILL-B
#include <Kokkos_SIMD.hpp>
#include <chrono>
#include <cstdint>
#include <map>
#include <slako/kernels/BsrSimdCore.hpp>
#include <slako/kernels/SimdBsrSpmvKernel.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/SimdUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>

namespace slako {

using namespace bsr_simd;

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
  with_block_size(b, [](auto) {});  // refuses an unsupported size here, not in run()
  const int width = scalar_abi_ ? 1 : simd_width<S>();
  // One SIMD vector must fit in one block column, and tile it exactly.
  if (width > b || b % width != 0)
    throw std::runtime_error(
        "slako: spmv_bsr_simd needs simd_width <= block_size and "
        "block_size % simd_width == 0 (simd_width=" +
        std::to_string(width) + ", block_size=" + std::to_string(b) + ")");

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, Format::Bsr, b, ctx.reorder, ctx.seed);
  const auto& A = op_.bsr();

  const auto t0 = std::chrono::steady_clock::now();
  vals_cm_ = repack_column_major_rows<V>(A.values, A.graph.row_map, b);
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
      bsr_simd_single<scalar_simd_t, B, S, I, V>(op_.bsr(), vals_cm_, buf_.x(), buf_.y(),
                                                 sched_);
    else
      bsr_simd_single<simd_of<S>, B, S, I, V>(op_.bsr(), vals_cm_, buf_.x(), buf_.y(),
                                              sched_);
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
