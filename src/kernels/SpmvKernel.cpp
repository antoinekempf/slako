// SPDX-License-Identifier: CeCILL-B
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

// Y = A*X for one layout of the multi-vectors. X column j is drawn from
// seed + j, so it does not depend on num_vectors: column 0 is the vector the
// single-vector reference used, and the others are the same whatever the sweep.
template <class S, class I, class Layout>
class SpmvMultiVectorImpl final : public SpmvMultiVector {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<S, I>;
  using vec_t = typename op_t::vec_t;
  using mv_t = Kokkos::View<S**, Layout, exec_space>;

  SpmvMultiVectorImpl(const op_t& op, const RunContext& ctx)
      : op_(op),
        ctx_(ctx),
        nv_(ctx.num_vectors),
        permuted_(op.reorder() != Reorder::Natural) {
    const std::size_t nr = op.num_rows(), nc = op.num_cols();
    x_ = mv_t(Kokkos::view_alloc("slako::X", Kokkos::WithoutInitializing), nc, nv_);
    y_ = mv_t(Kokkos::view_alloc("slako::Y", Kokkos::WithoutInitializing), nr, nv_);
    for (int j = 0; j < nv_; ++j) {
      const vec_t xj = make_random_x<S>("slako::x_col", nc, ctx.seed + j);
      const mv_t x = x_;
      Kokkos::parallel_for(
          "slako::fill_X", Kokkos::RangePolicy<exec_space>(0, nc),
          KOKKOS_LAMBDA(const std::size_t i) { x(i, j) = xj(i); });
    }
    Kokkos::deep_copy(y_, S{0});
    if (permuted_) {
      xp_ =
          mv_t(Kokkos::view_alloc("slako::X_perm", Kokkos::WithoutInitializing), nc, nv_);
      yp_ =
          mv_t(Kokkos::view_alloc("slako::Y_perm", Kokkos::WithoutInitializing), nr, nv_);
      op_.to_permuted(x_, xp_);
      Kokkos::deep_copy(yp_, S{0});
    }

    // Built here, not in run(): handle construction must stay outside the
    // timed region.
    const auto algo = to_kk_algo(ctx.algo);
    if (ctx.format == Format::Csr)
      h_csr_ = std::make_unique<csr_handle_t>(algo);
    else
      h_bsr_ = std::make_unique<bsr_handle_t>(algo);
    Kokkos::fence();
  }

  void run() override {
    // beta = 0, as in the single-vector path.
    const mv_t& x = permuted_ ? xp_ : x_;
    const mv_t& y = permuted_ ? yp_ : y_;
    if (ctx_.format == Format::Csr)
      KokkosSparse::spmv(h_csr_.get(), "N", S{1}, op_.csr(), x, S{0}, y);
    else
      KokkosSparse::spmv(h_bsr_.get(), "N", S{1}, op_.bsr(), x, S{0}, y);
  }

  result_view_t result() override {
    check_columns();

    const mv_t& yi = permuted_ ? yp_ : y_;
    const std::size_t nr = op_.num_rows();
    vec_t col0(Kokkos::view_alloc("slako::Y_col0", Kokkos::WithoutInitializing), nr);
    copy_column(yi, 0, col0);
    if (!permuted_) return to_result<S>(col0, y64_);
    vec_t nat(Kokkos::view_alloc("slako::Y_col0_nat", Kokkos::WithoutInitializing), nr);
    op_.from_permuted(col0, nat);
    return to_result<S>(nat, y64_);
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

  static void copy_column(const mv_t& m, int j, const vec_t& out) {
    Kokkos::parallel_for(
        "slako::copy_column", Kokkos::RangePolicy<exec_space>(0, out.extent(0)),
        KOKKOS_LAMBDA(const std::size_t i) { out(i) = m(i, j); });
    Kokkos::fence();
  }

  // Every column of Y against a single-vector SpMV of the same operator on the
  // same column of X, in the operator's own (possibly permuted) numbering.
  // Untimed: only runs when the point is verified.
  void check_columns() {
    const mv_t& xi = permuted_ ? xp_ : x_;
    const mv_t& yi = permuted_ ? yp_ : y_;
    const std::size_t nr = op_.num_rows(), nc = op_.num_cols();
    const auto algo = to_kk_algo(ctx_.algo);
    csr_handle1_t h_csr(algo);
    bsr_handle1_t h_bsr(algo);
    vec_t xc(Kokkos::view_alloc("slako::x_check", Kokkos::WithoutInitializing), nc);
    vec_t yc(Kokkos::view_alloc("slako::y_check", Kokkos::WithoutInitializing), nr);
    // Same bounds as the sweep's own defaults: a summation order that differs
    // between the two kernels is rounding, a wrong column is far above it.
    const double tol = std::is_same_v<S, double> ? 1e-12 : 1e-4;

    for (int j = 1; j < nv_; ++j) {
      copy_column(xi, j, xc);
      if (ctx_.format == Format::Csr)
        KokkosSparse::spmv(&h_csr, "N", S{1}, op_.csr(), xc, S{0}, yc);
      else
        KokkosSparse::spmv(&h_bsr, "N", S{1}, op_.bsr(), xc, S{0}, yc);
      Kokkos::fence();

      double num = 0.0, den = 0.0;
      Kokkos::parallel_reduce(
          "slako::check_column", Kokkos::RangePolicy<exec_space>(0, nr),
          KOKKOS_LAMBDA(const std::size_t i, double& a, double& b) {
            const double d = static_cast<double>(yi(i, j)) - static_cast<double>(yc(i));
            a += d * d;
            b += static_cast<double>(yc(i)) * static_cast<double>(yc(i));
          },
          num, den);
      const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
      if (!(rel <= tol))
        throw std::runtime_error(
            "slako: multi-vector column " + std::to_string(j) +
            " differs from a single-vector SpMV (rel_2norm=" + std::to_string(rel) + ")");
    }
  }

  const op_t& op_;
  RunContext ctx_;
  int nv_;
  bool permuted_;
  mv_t x_, y_, xp_, yp_;
  std::unique_ptr<csr_handle_t> h_csr_;
  std::unique_ptr<bsr_handle_t> h_bsr_;
  result_view_t y64_;
};

template <class S, class I>
std::unique_ptr<SpmvMultiVector> make_multi_vector(const OperatorT<S, I>& op,
                                                   const RunContext& ctx) {
  if (ctx.vector_layout == VectorLayout::Right)
    return std::make_unique<SpmvMultiVectorImpl<S, I, Kokkos::LayoutRight>>(op, ctx);
  return std::make_unique<SpmvMultiVectorImpl<S, I, Kokkos::LayoutLeft>>(op, ctx);
}

}  // namespace

template <class S, class I>
void SpmvKernel<S, I>::setup(const RunContext& ctx) {
  ctx_ = ctx;
  if (ctx.format == Format::Sell)
    throw std::runtime_error(
        "slako: KokkosKernels' SpMV has no multi-slice SELL (its SellMatrix is a "
        "single-slice ELLPACK); use the spmv_sell kernel for format=sell");
  if (ctx.num_vectors < 1) throw std::runtime_error("slako: num_vectors must be >= 1");
  op_ = op_t::build(*ctx.matrix, ctx.format, ctx.block_size, ctx.reorder, ctx.seed);

  // SpMM: the multi-vector path owns its own X and Y, handles and checks. A
  // single vector falls through to the rank-1 path below, unchanged.
  if (ctx.num_vectors > 1) {
    mv_ = make_multi_vector(op_, ctx);
    cost_ = op_.spmv_cost(*ctx.matrix, ctx.num_vectors);
    Kokkos::fence();
    return;
  }

  // Random x, never constant: a constant vector removes all cancellation and
  // would flatter any reduced-precision comparison. Fixed seed, reported in
  // the record. Always drawn in fp64, then converted: see make_random_x().
  x_ = make_random_x<S>("slako::x", op_.num_cols(), ctx.seed);
  y_ = vec_t(Kokkos::view_alloc("slako::y", Kokkos::WithoutInitializing), op_.num_rows());
  Kokkos::deep_copy(y_, S{0});

  if (op_.reorder() != Reorder::Natural) {
    xp_ = vec_t(Kokkos::view_alloc("slako::x_perm", Kokkos::WithoutInitializing),
                op_.num_cols());
    yp_ = vec_t(Kokkos::view_alloc("slako::y_perm", Kokkos::WithoutInitializing),
                op_.num_rows());
    op_.to_permuted(x_, xp_);
    Kokkos::deep_copy(yp_, S{0});
  }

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
  else
    h_bsr_ = std::make_unique<bsr_handle_t>(algo);

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

template <class S, class I>
void SpmvKernel<S, I>::run() {
  if (mv_) return mv_->run();

  // beta = 0 rather than 1: with beta = 1 the result grows across repetitions
  // and eventually overflows or denormalises, silently changing the measured
  // time.
  //
  // The handle is passed by pointer (see the overload in
  // KokkosSparse_spmv.hpp): .get() on the unique_ptr, no dereference.
  const bool permuted = op_.reorder() != Reorder::Natural;
  const vec_t x = permuted ? xp_ : x_;
  const vec_t y = permuted ? yp_ : y_;
  if (ctx_.format == Format::Csr)
    KokkosSparse::spmv(h_csr_.get(), "N", S{1}, op_.csr(), x, S{0}, y);
  else
    KokkosSparse::spmv(h_bsr_.get(), "N", S{1}, op_.bsr(), x, S{0}, y);
}

template <class S, class I>
result_view_t SpmvKernel<S, I>::result() const {
  if (mv_) return mv_->result();
  if (op_.reorder() != Reorder::Natural) op_.from_permuted(yp_, y_);
  return to_result<S>(y_, y64_);
}

template <class S, class I>
std::map<std::string, std::string> SpmvKernel<S, I>::metadata() const {
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"num_vectors", std::to_string(ctx_.num_vectors)},
      {"vector_layout", to_string(ctx_.vector_layout)},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"stored_values", std::to_string(op_.stored_values())},
      {"seed", std::to_string(ctx_.seed)}};
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

SLAKO_REGISTER(KernelRegistry, "spmv", "y <- A*x", [] {
  return std::unique_ptr<Kernel>(
      new TypeDispatchedKernel("spmv", &make_typed_kernel<SpmvKernel>));
})

}  // namespace slako