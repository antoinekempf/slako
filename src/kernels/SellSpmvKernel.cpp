// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SellSpmvKernel.hpp>

#include <stdexcept>
#include <string>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>

namespace slako {
namespace {

// y = A x for one vector, SELL-C-sigma. See the class comment for the layout.
template <class S, class I>
void sell_single(const typename OperatorT<S, I>::sell_t& sell,
                 const typename OperatorT<S, I>::vec_t& x,
                 const typename OperatorT<S, I>::vec_t& y) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  const auto offsets = sell.slice_offsets;
  const auto entries = sell.entries;
  const auto values = sell.values;
  const auto row_of_slot = sell.row_of_slot;
  const I rows = sell.num_rows;
  const I c = sell.c;
  const bool sorted = sell.sigma > 1;

  Kokkos::parallel_for(
      "slako::spmv_sell", Kokkos::RangePolicy<exec_space>(0, sell.num_slices),
      KOKKOS_LAMBDA(const I s) {
        S acc[kSellMaxC];
        for (I r = 0; r < c; ++r) acc[r] = S{0};

        const I base = offsets(s);
        const I width = (offsets(s + 1) - base) / c;
        for (I j = 0; j < width; ++j) {
          const I p = base + j * c;
          for (I r = 0; r < c; ++r) acc[r] += values(p + r) * x(entries(p + r));
        }

        // The last slice is padded to C rows: those slots own no row.
        const I first = s * c;
        for (I r = 0; r < c && first + r < rows; ++r)
          y(sorted ? row_of_slot(first + r) : first + r) = acc[r];
      });
}

// Y = A X for num_vectors vectors, in one pass over the matrix: each slice keeps
// c * num_vectors partial sums, acc[r * num_vectors + v].
template <class S, class I, class Layout>
void sell_multi(const typename OperatorT<S, I>::sell_t& sell,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& x,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& y,
                int num_vectors) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  const auto offsets = sell.slice_offsets;
  const auto entries = sell.entries;
  const auto values = sell.values;
  const auto row_of_slot = sell.row_of_slot;
  const I rows = sell.num_rows;
  const I c = sell.c;
  const I nv = num_vectors;
  const bool sorted = sell.sigma > 1;

  Kokkos::parallel_for(
      "slako::spmm_sell", Kokkos::RangePolicy<exec_space>(0, sell.num_slices),
      KOKKOS_LAMBDA(const I s) {
        S acc[kSellMaxAccumulators];
        for (I q = 0; q < c * nv; ++q) acc[q] = S{0};

        const I base = offsets(s);
        const I width = (offsets(s + 1) - base) / c;
        for (I j = 0; j < width; ++j) {
          const I p = base + j * c;
          for (I r = 0; r < c; ++r) {
            const S a = values(p + r);
            const I col = entries(p + r);
            for (I v = 0; v < nv; ++v) acc[r * nv + v] += a * x(col, v);
          }
        }

        const I first = s * c;
        for (I r = 0; r < c && first + r < rows; ++r) {
          const I row = sorted ? row_of_slot(first + r) : first + r;
          for (I v = 0; v < nv; ++v) y(row, v) = acc[r * nv + v];
        }
      });
}

// The SpMM side of SellSpmvKernel for one layout of X and Y.
template <class S, class I, class Layout>
class SellMultiVectorImpl final : public MultiVectorPath {
 public:
  using op_t = OperatorT<S, I>;
  using vec_t = typename op_t::vec_t;

  SellMultiVectorImpl(const op_t& op, const RunContext& ctx)
      : op_(op), nv_(ctx.num_vectors), buf_(op, ctx) {}

  void run() override { sell_multi<S, I, Layout>(op_.sell(), buf_.x(), buf_.y(), nv_); }

  result_view_t result() override {
    return buf_.result(
        [&](const vec_t& x, const vec_t& y) { sell_single<S, I>(op_.sell(), x, y); });
  }

 private:
  const op_t& op_;
  int nv_;
  MultiVectorBuffers<S, I, Layout> buf_;
};

template <class S, class I>
std::unique_ptr<MultiVectorPath> make_multi_vector(const OperatorT<S, I>& op,
                                                   const RunContext& ctx) {
  if (ctx.vector_layout == VectorLayout::Right)
    return std::make_unique<SellMultiVectorImpl<S, I, Kokkos::LayoutRight>>(op, ctx);
  return std::make_unique<SellMultiVectorImpl<S, I, Kokkos::LayoutLeft>>(op, ctx);
}

}  // namespace

template <class S, class I>
void SellSpmvKernel<S, I>::setup(const RunContext& ctx) {
  if (ctx.format != Format::Sell || ctx.block_size != 1)
    throw std::runtime_error(
        "slako: spmv_sell only supports format=sell, block_size=1 (use spmv for csr "
        "and bsr)");
  if (ctx.num_vectors < 1) throw std::runtime_error("slako: num_vectors must be >= 1");
  if (static_cast<long long>(ctx.sell_c) * ctx.num_vectors > kSellMaxAccumulators)
    throw std::runtime_error(
        "slako: spmv_sell keeps one partial sum per (row of a slice, vector): sell_c * "
        "num_vectors must be <= " +
        std::to_string(kSellMaxAccumulators) + " (got " + std::to_string(ctx.sell_c) +
        " * " + std::to_string(ctx.num_vectors) + ")");

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, Format::Sell, 1, ctx.reorder, ctx.seed,
                    SellParams{ctx.sell_c, ctx.sell_sigma});

  // SpMM: the multi-vector path owns its own X and Y; a single vector falls
  // through to the code below, unchanged.
  if (ctx.num_vectors > 1) {
    mv_ = make_multi_vector(op_, ctx);
    cost_ = op_.spmv_cost(*ctx.matrix, ctx.num_vectors);
    Kokkos::fence();
    return;
  }

  x_ = make_random_x<S>("slako::x_sell", op_.num_cols(), ctx.seed);
  y_ = vec_t(Kokkos::view_alloc("slako::y_sell", Kokkos::WithoutInitializing),
             op_.num_rows());
  Kokkos::deep_copy(y_, S{0});

  if (op_.reorder() != Reorder::Natural) {
    xp_ = vec_t(Kokkos::view_alloc("slako::x_sell_perm", Kokkos::WithoutInitializing),
                op_.num_cols());
    yp_ = vec_t(Kokkos::view_alloc("slako::y_sell_perm", Kokkos::WithoutInitializing),
                op_.num_rows());
    op_.to_permuted(x_, xp_);
    Kokkos::deep_copy(yp_, S{0});
  }

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

template <class S, class I>
void SellSpmvKernel<S, I>::run() {
  if (mv_) return mv_->run();
  const bool permuted = op_.reorder() != Reorder::Natural;
  sell_single<S, I>(op_.sell(), permuted ? xp_ : x_, permuted ? yp_ : y_);
}

template <class S, class I>
result_view_t SellSpmvKernel<S, I>::result() const {
  if (mv_) return mv_->result();
  if (op_.reorder() != Reorder::Natural) op_.from_permuted(yp_, y_);
  return to_result<S>(y_, y64_);
}

template <class S, class I>
std::map<std::string, std::string> SellSpmvKernel<S, I>::metadata() const {
  const auto& sell = op_.sell();
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"num_vectors", std::to_string(ctx_.num_vectors)},
      {"vector_layout", to_string(ctx_.vector_layout)},
      {"sell_c", std::to_string(ctx_.sell_c)},
      {"sell_sigma", std::to_string(ctx_.sell_sigma)},
      {"sell_slices", std::to_string(sell.num_slices)},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"stored_values", std::to_string(op_.stored_values())},
      {"seed", std::to_string(ctx_.seed)}};
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

SLAKO_REGISTER(KernelRegistry, "spmv_sell",
               "y <- A*x, SELL-C-sigma (format=sell), hand-rolled", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_sell", &make_typed_kernel<SellSpmvKernel>));
               })

}  // namespace slako
