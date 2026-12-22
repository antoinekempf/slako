// SPDX-License-Identifier: CeCILL-B
#pragma once
// The implementation of SpmvKernel. It instantiates all of KokkosKernels' SpMV, which
// takes minutes per type combination on a GPU compiler: CMakeLists.txt generates one
// source file per combination from SpmvKernelInst.cpp.in, so that they build in parallel.
#include <slako/kernels/SpmvKernel.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>

namespace slako {
namespace {

// Upstream semantics, worth keeping in mind when reading results:
//   SPMV_DEFAULT            best overall performance for repeated handle use
//   SPMV_FAST_SETUP         optimizes the non-reuse case; SLAKO reuses the
//                           handle across repetitions, so this algorithm is
//                           measured outside its intended use case
//   SPMV_NATIVE             KokkosKernels implementation even if a TPL exists
//   SPMV_NATIVE_MERGE_PATH  merge-path variant, aimed at irregular nnz/row;
//                           rejected by KokkosKernels for BsrMatrix
KokkosSparse::SPMVAlgorithm to_kk_algo(SpmvAlgo a) {
  switch (a) {
    case SpmvAlgo::FastSetup:
      return KokkosSparse::SPMV_FAST_SETUP;
    case SpmvAlgo::Native:
      return KokkosSparse::SPMV_NATIVE;
    case SpmvAlgo::NativeMergePath:
      return KokkosSparse::SPMV_NATIVE_MERGE_PATH;
    default:
      return KokkosSparse::SPMV_DEFAULT;
  }
}

// Y = A*X through KokkosKernels, for one layout of the multi-vectors. The X and
// Y buffers and the column checks are MultiVectorBuffers'.
template <class S, class I, class V, class Layout>
class SpmvMultiVectorImpl final : public MultiVectorPath {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<S, I, V>;
  using vec_t = typename op_t::vec_t;
  using buffers_t = MultiVectorBuffers<S, I, Layout, V>;
  using mv_t = typename buffers_t::mv_t;

  SpmvMultiVectorImpl(const op_t& op, const RunContext& ctx)
      : op_(op), ctx_(ctx), buf_(op, ctx) {
    // Built here, not in run(): handle construction must stay outside the
    // timed region.
    const auto algo = to_kk_algo(ctx.algo);
    if (ctx.format == Format::Csr) {
      h_csr_ = std::make_unique<csr_handle_t>(algo);
    } else {
      if constexpr (std::is_same_v<S, V>) {
        h_bsr_ = std::make_unique<bsr_handle_t>(algo);
      } else {
        throw std::runtime_error(
            "slako: KokkosKernels' BSR SpMM needs the matrix and the vectors in one "
            "precision (its block GEMM does not compile otherwise): with arith=mixed "
            "use num_vectors=1, or the csr, ell or sell formats");
      }
    }
  }

  void run() override {
    // beta = 0, as in the single-vector path.
    if (ctx_.format == Format::Csr) {
      KokkosSparse::spmv(h_csr_.get(), "N", S{1}, op_.csr(), buf_.x(), S{0}, buf_.y());
    } else {
      if constexpr (std::is_same_v<S, V>)
        KokkosSparse::spmv(h_bsr_.get(), "N", S{1}, op_.bsr(), buf_.x(), S{0}, buf_.y());
    }
  }

  result_view_t result() override {
    const auto algo = to_kk_algo(ctx_.algo);
    csr_handle1_t h_csr(algo);
    bsr_handle1_t h_bsr(algo);
    return buf_.result([&](const vec_t& x, const vec_t& y) {
      if (ctx_.format == Format::Csr)
        KokkosSparse::spmv(&h_csr, "N", S{1}, op_.csr(), x, S{0}, y);
      else if constexpr (kNativeBsrSpmv<S, V>)
        KokkosSparse::spmv(&h_bsr, "N", S{1}, op_.bsr(), x, S{0}, y);
    });
  }

 private:
  using csr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::crs_t, mv_t, mv_t>;
  using bsr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::bsr_t, mv_t, mv_t>;
  using csr_handle1_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::crs_t, vec_t, vec_t>;
  using bsr_handle1_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::bsr_t, vec_t, vec_t>;

  const op_t& op_;
  RunContext ctx_;
  buffers_t buf_;
  std::unique_ptr<csr_handle_t> h_csr_;
  std::unique_ptr<bsr_handle_t> h_bsr_;
};

template <class S, class I, class V>
std::unique_ptr<MultiVectorPath> make_multi_vector(const OperatorT<S, I, V>& op,
                                                   const RunContext& ctx) {
  if (ctx.vector_layout == VectorLayout::Right)
    return std::make_unique<SpmvMultiVectorImpl<S, I, V, Kokkos::LayoutRight>>(op, ctx);
  return std::make_unique<SpmvMultiVectorImpl<S, I, V, Kokkos::LayoutLeft>>(op, ctx);
}

}  // namespace

template <class S, class I, class V>
void SpmvKernel<S, I, V>::setup(const RunContext& ctx) {
  ctx_ = ctx;
  if (ctx.format == Format::Sell)
    throw std::runtime_error(
        "slako: KokkosKernels' SpMV has no multi-slice SELL (its SellMatrix is a "
        "single-slice ELLPACK); use the spmv_sell kernel for format=sell");
  if (ctx.format == Format::Bell)
    throw std::runtime_error(
        "slako: KokkosKernels has no block ELLPACK; use the spmv_bell kernel for "
        "format=bell");
  if (ctx.num_vectors < 1) throw std::runtime_error("slako: num_vectors must be >= 1");
  if (ctx.schedule != Schedule::Static)
    throw std::runtime_error(
        "slako: KokkosKernels' SpMV chooses its own schedule: schedule=" +
        to_string(ctx.schedule) +
        " applies to the hand-rolled kernels (spmv_simd, spmv_sell, spmv_sell_simd)");
  if (ctx.format == Format::Ell) {
    if (ctx.num_vectors != 1)
      throw std::runtime_error(
          "slako: KokkosKernels' SellMatrix SpMV is rank-1 only: format=ell needs "
          "num_vectors=1");
    if (ctx.algo != SpmvAlgo::Default)
      throw std::runtime_error(
          "slako: KokkosKernels' SellMatrix SpMV has no algorithm choice: format=ell "
          "needs spmv_algorithm=default");
  }
  if (ctx.format == Format::Bsr && !kNativeBsrSpmv<S, V>)
    throw std::runtime_error(kNoMixedBsrOnGpu);
  op_ = op_t::build(*ctx.matrix, ctx.format, ctx.block_size, ctx.reorder, ctx.seed);

  // SpMM: the multi-vector path owns its own X and Y, handles and checks. A
  // single vector falls through to the rank-1 path below, unchanged.
  if (ctx.num_vectors > 1) {
    mv_ = make_multi_vector(op_, ctx);
    cost_ = op_.spmv_cost(*ctx.matrix, ctx.num_vectors);
    Kokkos::fence();
    return;
  }

  buf_ = VectorBuffers<S, I, V>(op_, ctx.seed);

  using csr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::crs_t, vec_t, vec_t>;
  using bsr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::bsr_t, vec_t, vec_t>;

  // Handles are built here, not in run(): creating one inside the timed region
  // would measure handle construction along with the kernel. Common and very
  // misleading benchmark bug.
  const auto algo = to_kk_algo(ctx.algo);
  if (ctx.format == Format::Csr)
    h_csr_ = std::make_unique<csr_handle_t>(algo);
  else if (ctx.format == Format::Bsr)
    h_bsr_ = std::make_unique<bsr_handle_t>(algo);
  // Ell: no handle, see the class comment.

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

template <class S, class I, class V>
void SpmvKernel<S, I, V>::run() {
  if (mv_) return mv_->run();

  // beta = 0 rather than 1: with beta = 1 the result grows across repetitions
  // and eventually overflows or denormalises, silently changing the measured
  // time.
  //
  // The handle is passed by pointer (see the overload in
  // KokkosSparse_spmv.hpp): .get() on the unique_ptr, no dereference.
  if (ctx_.format == Format::Csr)
    KokkosSparse::spmv(h_csr_.get(), "N", S{1}, op_.csr(), buf_.x(), S{0}, buf_.y());
  else if (ctx_.format == Format::Bsr) {
    // setup() has refused the case that does not compile.
    if constexpr (kNativeBsrSpmv<S, V>)
      KokkosSparse::spmv(h_bsr_.get(), "N", S{1}, op_.bsr(), buf_.x(), S{0}, buf_.y());
  } else
    KokkosSparse::Experimental::spmv(exec_space(), "N", S{1}, op_.ell(), buf_.x(), S{0},
                                     buf_.y());
}

template <class S, class I, class V>
result_view_t SpmvKernel<S, I, V>::result() const {
  if (mv_) return mv_->result();
  return buf_.result(op_);
}

template <class S, class I, class V>
std::map<std::string, std::string> SpmvKernel<S, I, V>::metadata() const {
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"num_vectors", std::to_string(ctx_.num_vectors)},
      {"vector_layout", to_string(ctx_.vector_layout)},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"stored_values", std::to_string(op_.stored_values())},
      {"seed", std::to_string(ctx_.seed)}};
  if (ctx_.format == Format::Ell) m["ell_width"] = std::to_string(op_.ell_width());
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

}  // namespace slako
