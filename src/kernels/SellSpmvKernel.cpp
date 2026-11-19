// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SellSpmvKernel.hpp>

#include <span>
#include <stdexcept>
#include <string>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/SimdUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>
#include <slako/kernels/WorkSchedule.hpp>

namespace slako {
namespace {

// y = A x for one vector, SELL-C-sigma. See the class comment for the layout.
template <class S, class I, class V>
void sell_single(const typename OperatorT<S, I, V>::sell_t& sell,
                 const typename OperatorT<S, I, V>::vec_t& x,
                 const typename OperatorT<S, I, V>::vec_t& y,
                 const WorkSchedule<I>& sched) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  const auto offsets = sell.slice_offsets;
  const auto entries = sell.entries;
  const auto values = sell.values;
  const auto row_of_slot = sell.row_of_slot;
  const I rows = sell.num_rows;
  const I c = sell.c;
  const bool sorted = sell.sigma > 1;

  sched.for_each(
      "slako::spmv_sell", KOKKOS_LAMBDA(const I s) {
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

// y = A x for one vector with explicit SIMD: a slice is c / width groups of `width`
// rows, each kept in one SIMD accumulator; for every column of the slice the group's
// values are one load and its x entries one gather. `c` must be a multiple of the
// SIMD width (checked by setup()).
template <class S, class I, class V>
void sell_simd_single(const typename OperatorT<S, I, V>::sell_t& sell,
                      const typename OperatorT<S, I, V>::vec_t& x,
                      const typename OperatorT<S, I, V>::vec_t& y,
                      const WorkSchedule<I>& sched) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using simd_t = simd_of<S>;
  const auto offsets = sell.slice_offsets;
  const auto entries = sell.entries;
  const auto values = sell.values;
  const auto row_of_slot = sell.row_of_slot;
  const I rows = sell.num_rows;
  const I c = sell.c;
  const int width = simd_width<S>();
  const I groups = c / width;
  const bool sorted = sell.sigma > 1;

  sched.for_each(
      "slako::spmv_sell_simd", KOKKOS_LAMBDA(const I s) {
        simd_t acc[kSellMaxC];  // groups <= c <= kSellMaxC
        for (I g = 0; g < groups; ++g) acc[g] = simd_t(S{0});
        const std::span<const S> xs(x.data(), x.extent(0));

        const I base = offsets(s);
        const I cols_in_slice = (offsets(s + 1) - base) / c;
        for (I j = 0; j < cols_in_slice; ++j) {
          const I p = base + j * c;
          for (I g = 0; g < groups; ++g) {
            const I q = p + g * width;
            const simd_t v = load_values<S, V>(values.data() + q, width);
            if constexpr (kNativeGather<S>) {
              using simd_index_t = simd_index_of<S, I>;
              const simd_index_t col(entries.data() + q,
                                     Kokkos::Experimental::element_aligned_tag{});
              acc[g] = acc[g] + v * Kokkos::Experimental::unchecked_gather_from(xs, col);
            } else {
              S lanes[64];
              for (int l = 0; l < width; ++l) lanes[l] = x(entries(q + l));
              acc[g] =
                  acc[g] + v * simd_t(lanes, Kokkos::Experimental::element_aligned_tag{});
            }
          }
        }

        // Place the c row sums; the last slice is padded to c rows (those slots
        // own no row) and, with sigma > 1, rows are written through the permutation.
        const I first = s * c;
        for (I g = 0; g < groups; ++g) {
          for (int l = 0; l < width; ++l) {
            const I slot = first + g * width + l;
            if (slot < rows) y(sorted ? row_of_slot(slot) : slot) = acc[g][l];
          }
        }
      });
}

// Y = A X for num_vectors vectors, in one pass over the matrix: each slice keeps
// c * num_vectors partial sums, acc[r * num_vectors + v].
template <class S, class I, class V, class Layout>
void sell_multi(const typename OperatorT<S, I, V>::sell_t& sell,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& x,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& y,
                int num_vectors, const WorkSchedule<I>& sched) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  const auto offsets = sell.slice_offsets;
  const auto entries = sell.entries;
  const auto values = sell.values;
  const auto row_of_slot = sell.row_of_slot;
  const I rows = sell.num_rows;
  const I c = sell.c;
  const I nv = num_vectors;
  const bool sorted = sell.sigma > 1;

  sched.for_each(
      "slako::spmm_sell", KOKKOS_LAMBDA(const I s) {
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
template <class S, class I, class V, class Layout>
class SellMultiVectorImpl final : public MultiVectorPath {
 public:
  using op_t = OperatorT<S, I, V>;
  using vec_t = typename op_t::vec_t;

  SellMultiVectorImpl(const op_t& op, const RunContext& ctx)
      : op_(op),
        nv_(ctx.num_vectors),
        buf_(op, ctx),
        sched_(ctx.schedule, op.sell().slice_offsets, op.sell().num_slices,
               static_cast<int>(Kokkos::DefaultExecutionSpace().concurrency())) {}

  void run() override {
    sell_multi<S, I, V, Layout>(op_.sell(), buf_.x(), buf_.y(), nv_, sched_);
  }

  result_view_t result() override {
    return buf_.result([&](const vec_t& x, const vec_t& y) {
      sell_single<S, I, V>(op_.sell(), x, y, sched_);
    });
  }

 private:
  const op_t& op_;
  int nv_;
  MultiVectorBuffers<S, I, Layout, V> buf_;
  WorkSchedule<I> sched_;
};

template <class S, class I, class V>
std::unique_ptr<MultiVectorPath> make_multi_vector(const OperatorT<S, I, V>& op,
                                                   const RunContext& ctx) {
  if (ctx.vector_layout == VectorLayout::Right)
    return std::make_unique<SellMultiVectorImpl<S, I, V, Kokkos::LayoutRight>>(op, ctx);
  return std::make_unique<SellMultiVectorImpl<S, I, V, Kokkos::LayoutLeft>>(op, ctx);
}

}  // namespace

template <class S, class I, class V, bool Simd>
void SellSpmvKernelT<S, I, V, Simd>::setup(const RunContext& ctx) {
  if (ctx.format != Format::Sell || ctx.block_size != 1)
    throw std::runtime_error(
        "slako: spmv_sell only supports format=sell, block_size=1 (use spmv for csr "
        "and bsr)");
  if (ctx.num_vectors < 1) throw std::runtime_error("slako: num_vectors must be >= 1");
  if constexpr (Simd) {
    if (ctx.num_vectors != 1)
      throw std::runtime_error(
          "slako: spmv_sell_simd takes one vector (use spmv_sell for several)");
    if (ctx.sell_c % simd_width<S>() != 0)
      throw std::runtime_error(
          "slako: spmv_sell_simd needs sell_c to be a multiple of the "
          "SIMD width (" +
          std::to_string(simd_width<S>()) + " for this scalar type, got " +
          std::to_string(ctx.sell_c) + ")");
  }
  if (static_cast<long long>(ctx.sell_c) * ctx.num_vectors > kSellMaxAccumulators)
    throw std::runtime_error(
        "slako: spmv_sell keeps one partial sum per (row of a slice, vector): sell_c * "
        "num_vectors must be <= " +
        std::to_string(kSellMaxAccumulators) + " (got " + std::to_string(ctx.sell_c) +
        " * " + std::to_string(ctx.num_vectors) + ")");

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, Format::Sell, 1, ctx.reorder, ctx.seed,
                    SellParams{ctx.sell_c, ctx.sell_sigma});

  // How the slices are shared between threads (see WorkSchedule): built here for the
  // single vector path and for the record; the multi-vector path builds its own.
  sched_ =
      WorkSchedule<I>(ctx.schedule, op_.sell().slice_offsets, op_.sell().num_slices,
                      static_cast<int>(Kokkos::DefaultExecutionSpace().concurrency()));

  // SpMM: the multi-vector path owns its own X and Y; a single vector falls
  // through to the code below, unchanged.
  if (ctx.num_vectors > 1) {
    mv_ = make_multi_vector(op_, ctx);
    cost_ = op_.spmv_cost(*ctx.matrix, ctx.num_vectors);
    Kokkos::fence();
    return;
  }

  buf_ = VectorBuffers<S, I, V>(op_, ctx.seed);

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

template <class S, class I, class V, bool Simd>
void SellSpmvKernelT<S, I, V, Simd>::run() {
  if (mv_) return mv_->run();
  if constexpr (Simd)
    sell_simd_single<S, I, V>(op_.sell(), buf_.x(), buf_.y(), sched_);
  else
    sell_single<S, I, V>(op_.sell(), buf_.x(), buf_.y(), sched_);
}

template <class S, class I, class V, bool Simd>
result_view_t SellSpmvKernelT<S, I, V, Simd>::result() const {
  if (mv_) return mv_->result();
  return buf_.result(op_);
}

template <class S, class I, class V, bool Simd>
std::map<std::string, std::string> SellSpmvKernelT<S, I, V, Simd>::metadata() const {
  const auto& sell = op_.sell();
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"num_vectors", std::to_string(ctx_.num_vectors)},
      {"vector_layout", to_string(ctx_.vector_layout)},
      {"sell_c", std::to_string(ctx_.sell_c)},
      {"sell_sigma", std::to_string(ctx_.sell_sigma)},
      {"sell_slices", std::to_string(sell.num_slices)},
      {"schedule", to_string(ctx_.schedule)},
      {"static_imbalance", std::to_string(sched_.static_imbalance())},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"stored_values", std::to_string(op_.stored_values())},
      {"seed", std::to_string(ctx_.seed)}};
  if constexpr (Simd) {
    m["simd_width"] = std::to_string(simd_width<S>());
    m["simd_gather"] = kNativeGather<S> ? "native" : "emulated";
  }
  if (ctx_.schedule == Schedule::Balanced)
    m["schedule_parts"] = std::to_string(sched_.parts());
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

namespace {
struct SellFactory {
  template <class S, class I, class V>
  static std::unique_ptr<Kernel> make() {
    return std::make_unique<SellSpmvKernel<S, I, V>>();
  }
};
struct SellSimdFactory {
  template <class S, class I, class V>
  static std::unique_ptr<Kernel> make() {
    return std::make_unique<SellSimdSpmvKernel<S, I, V>>();
  }
};
}  // namespace

SLAKO_REGISTER(KernelRegistry, "spmv_sell_simd",
               "y <- A*x, SELL-C-sigma (format=sell), hand-rolled with Kokkos::simd", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_sell_simd", &make_typed_kernel<SellSimdFactory>));
               })

SLAKO_REGISTER(KernelRegistry, "spmv_sell",
               "y <- A*x, SELL-C-sigma (format=sell), hand-rolled", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_sell", &make_typed_kernel<SellFactory>));
               })

}  // namespace slako
