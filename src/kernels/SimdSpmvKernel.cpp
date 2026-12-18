// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SimdSpmvKernel.hpp>

#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

#include <Kokkos_SIMD.hpp>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/SimdUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>
#include <slako/kernels/WorkSchedule.hpp>

namespace slako {
namespace {

// y = A x for one vector.
template <class S, class I, class V>
void simd_single(const typename OperatorT<S, I, V>::crs_t& A,
                 const typename OperatorT<S, I, V>::vec_t& x,
                 const typename OperatorT<S, I, V>::vec_t& y,
                 const WorkSchedule<I>& sched) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using simd_t = simd_of<S>;
  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;
  const auto values = A.values;
  const I rows = A.numRows();
  const int width = simd_width<S>();

  sched.for_each(
      "slako::spmv_simd", KOKKOS_LAMBDA(const I i) {
        const I begin = row_map(i);
        const I end = row_map(i + 1);
        const I nnz = end - begin;
        const V* row_vals = values.data() + begin;
        const I* row_cols = entries.data() + begin;
        const std::span<const S> xs(x.data(), x.extent(0));

        simd_t acc(S{0});
        I k = 0;
        for (; k + width <= nnz; k += width) {
          const simd_t v = load_values<S, V>(row_vals + k, width);
          if constexpr (kNativeGather<S>) {
            const auto col = load_gather_indices<S, I>(row_cols + k, width);
            acc = acc + v * Kokkos::Experimental::unchecked_gather_from(xs, col);
          } else {
            // 64 lanes is far beyond any SIMD register (AVX-512 fp32: 16).
            S lanes[64];
            for (int l = 0; l < width; ++l) lanes[l] = x(row_cols[k + l]);
            acc = acc + v * simd_t(lanes, Kokkos::Experimental::element_aligned_tag{});
          }
        }
        S sum = Kokkos::Experimental::reduce(acc, std::plus<>());
        // Tail: fewer than `width` nonzeros left in this row -- plain scalar.
        for (; k < nnz; ++k) sum += row_vals[k] * x(row_cols[k]);
        y(i) = sum;
      });
}

// Y = A X for num_vectors vectors, one pass over the matrix: the values and
// column indices of a SIMD block are loaded once and used for every vector.
template <class S, class I, class V, class Layout>
void simd_multi(const typename OperatorT<S, I, V>::crs_t& A,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& x,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& y,
                int num_vectors, const WorkSchedule<I>& sched) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using simd_t = simd_of<S>;
  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;
  const auto values = A.values;
  const I rows = A.numRows();
  const int width = simd_width<S>();
  const int nv = num_vectors;

  // X is contiguous (checked by the caller): entry (col, q) is at
  // col * nv + q row-major, col + q * ncols column-major. The gather indexes that
  // flat array, so col is scaled by `col_scale` and vector q adds `q * q_stride`.
  constexpr bool right = std::is_same_v<Layout, Kokkos::LayoutRight>;
  const I col_scale = right ? static_cast<I>(nv) : I{1};
  const I q_stride = right ? I{1} : static_cast<I>(x.extent(0));

  sched.for_each(
      "slako::spmm_simd", KOKKOS_LAMBDA(const I i) {
        const I begin = row_map(i);
        const I nnz = row_map(i + 1) - begin;
        const V* row_vals = values.data() + begin;
        const I* row_cols = entries.data() + begin;
        const std::span<const S> xs(x.data(), x.extent(0) * x.extent(1));

        simd_t acc[kSimdMaxVectors];
        for (int q = 0; q < nv; ++q) acc[q] = simd_t(S{0});
        I k = 0;
        for (; k + width <= nnz; k += width) {
          const simd_t v = load_values<S, V>(row_vals + k, width);
          if constexpr (kNativeGather<S>) {
            using simd_index_t = simd_index_of<S, I>;
            using index_elem_t = typename simd_index_t::value_type;
            // col * col_scale, one lane at a time (a vector multiply of 64-bit
            // integers is not available on every ISA), then + q * q_stride per
            // vector.
            index_elem_t scaled[64];
            for (int l = 0; l < width; ++l)
              scaled[l] = static_cast<index_elem_t>(row_cols[k + l]) *
                          static_cast<index_elem_t>(col_scale);
            const simd_index_t base(scaled, Kokkos::Experimental::element_aligned_tag{});
            for (int q = 0; q < nv; ++q) {
              const simd_index_t idx =
                  base + simd_index_t(static_cast<index_elem_t>(q) *
                                      static_cast<index_elem_t>(q_stride));
              acc[q] = acc[q] + v * Kokkos::Experimental::unchecked_gather_from(xs, idx);
            }
          } else {
            for (int q = 0; q < nv; ++q) {
              S lanes[64];
              for (int l = 0; l < width; ++l) lanes[l] = x(row_cols[k + l], q);
              acc[q] =
                  acc[q] + v * simd_t(lanes, Kokkos::Experimental::element_aligned_tag{});
            }
          }
        }
        for (int q = 0; q < nv; ++q) {
          S sum = Kokkos::Experimental::reduce(acc[q], std::plus<>());
          for (I t = k; t < nnz; ++t) sum += row_vals[t] * x(row_cols[t], q);
          y(i, q) = sum;
        }
      });
}

// The SpMM side of SimdSpmvKernel for one layout of X and Y.
template <class S, class I, class V, class Layout>
class SimdMultiVectorImpl final : public MultiVectorPath {
 public:
  using op_t = OperatorT<S, I, V>;
  using vec_t = typename op_t::vec_t;

  SimdMultiVectorImpl(const op_t& op, const RunContext& ctx)
      : op_(op),
        nv_(ctx.num_vectors),
        buf_(op, ctx),
        sched_(ctx.schedule, op.csr().graph.row_map, op.num_rows(),
               static_cast<int>(Kokkos::DefaultExecutionSpace().concurrency())) {
    // The gather indexes X as one flat array.
    if (!buf_.x().span_is_contiguous() || !buf_.y().span_is_contiguous())
      throw std::runtime_error("slako: spmv_simd needs contiguous X and Y");
  }

  void run() override {
    simd_multi<S, I, V, Layout>(op_.csr(), buf_.x(), buf_.y(), nv_, sched_);
  }

  result_view_t result() override {
    return buf_.result([&](const vec_t& x, const vec_t& y) {
      simd_single<S, I, V>(op_.csr(), x, y, sched_);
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
    return std::make_unique<SimdMultiVectorImpl<S, I, V, Kokkos::LayoutRight>>(op, ctx);
  return std::make_unique<SimdMultiVectorImpl<S, I, V, Kokkos::LayoutLeft>>(op, ctx);
}

}  // namespace

template <class S, class I, class V>
void SimdSpmvKernel<S, I, V>::setup(const RunContext& ctx) {
  if (ctx.num_vectors < 1) throw std::runtime_error("slako: num_vectors must be >= 1");
  if (ctx.num_vectors > kSimdMaxVectors)
    throw std::runtime_error("slako: spmv_simd supports at most " +
                             std::to_string(kSimdMaxVectors) + " vectors (got " +
                             std::to_string(ctx.num_vectors) + ")");
  if (ctx.format != Format::Csr || ctx.block_size != 1)
    throw std::runtime_error(
        "slako: spmv_simd only supports format=csr, block_size=1 (a "
        "block-SIMD variant is future work -- see SimdSpmvKernel.hpp)");

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, Format::Csr, 1, ctx.reorder, ctx.seed);

  // How the rows are shared between threads (see WorkSchedule). Built here for the single
  // vector path and for the record; the multi-vector path builds its own.
  sched_ = WorkSchedule<I>(ctx.schedule, op_.csr().graph.row_map, op_.num_rows(),
                           static_cast<int>(exec_space().concurrency()));

  // SpMM: the gather indexes X as one flat array, so its size must fit the index
  // type. The multi-vector path owns its own X and Y; a single vector falls
  // through to the code below, unchanged.
  if (ctx.num_vectors > 1) {
    if (static_cast<long long>(op_.num_cols()) * ctx.num_vectors >
        static_cast<long long>(std::numeric_limits<I>::max()))
      throw std::runtime_error(
          "slako: spmv_simd's gather index (column * num_vectors) does not fit the "
          "index type; use index_type int64");
    mv_ = make_multi_vector(op_, ctx);
    cost_ = op_.spmv_cost(*ctx.matrix, ctx.num_vectors);
    Kokkos::fence();
    return;
  }

  buf_ = VectorBuffers<S, I, V>(op_, ctx.seed);

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

template <class S, class I, class V>
void SimdSpmvKernel<S, I, V>::run() {
  if (mv_) return mv_->run();
  simd_single<S, I, V>(op_.csr(), buf_.x(), buf_.y(), sched_);
}

template <class S, class I, class V>
result_view_t SimdSpmvKernel<S, I, V>::result() const {
  if (mv_) return mv_->result();
  return buf_.result(op_);
}

template <class S, class I, class V>
std::map<std::string, std::string> SimdSpmvKernel<S, I, V>::metadata() const {
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"num_vectors", std::to_string(ctx_.num_vectors)},
      {"vector_layout", to_string(ctx_.vector_layout)},
      {"simd_width", std::to_string(simd_width<S>())},
      {"simd_gather", kNativeGather<S> ? "native" : "emulated"},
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
struct SimdFactory {
  template <class S, class I, class V>
  static std::unique_ptr<Kernel> make() {
    return std::make_unique<SimdSpmvKernel<S, I, V>>();
  }
};
}  // namespace

SLAKO_REGISTER(KernelRegistry, "spmv_simd",
               "y <- A*x, CSR, hand-rolled with Kokkos::Experimental::simd", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_simd", &make_typed_kernel<SimdFactory>));
               })

}  // namespace slako
