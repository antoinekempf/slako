// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SimdSpmvKernel.hpp>

#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

#include <Kokkos_SIMD.hpp>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>

namespace slako {
namespace {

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
constexpr bool kNativeGather = std::is_same_v<S, double>;

// Not constexpr: basic_simd<T,Abi>::size is itself a runtime-callable
// integral_constant, and there is no need to force this through a constexpr
// path just to read it.
template <class S>
int simd_width() {
  return static_cast<int>(simd_of<S>::size());
}

}  // namespace

namespace {

// y = A x for one vector.
template <class S, class I>
void simd_single(const typename OperatorT<S, I>::crs_t& A,
                 const typename OperatorT<S, I>::vec_t& x,
                 const typename OperatorT<S, I>::vec_t& y) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using simd_t = simd_of<S>;
  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;
  const auto values = A.values;
  const I rows = A.numRows();
  const int width = simd_width<S>();

  Kokkos::parallel_for(
      "slako::spmv_simd", Kokkos::RangePolicy<exec_space>(0, rows),
      KOKKOS_LAMBDA(const I i) {
        const I begin = row_map(i);
        const I end = row_map(i + 1);
        const I nnz = end - begin;
        const S* row_vals = values.data() + begin;
        const I* row_cols = entries.data() + begin;
        const std::span<const S> xs(x.data(), x.extent(0));

        simd_t acc(S{0});
        I k = 0;
        for (; k + width <= nnz; k += width) {
          const simd_t v(row_vals + k, Kokkos::Experimental::element_aligned_tag{});
          if constexpr (kNativeGather<S>) {
            using simd_index_t = simd_index_of<S, I>;
            const simd_index_t col(row_cols + k,
                                   Kokkos::Experimental::element_aligned_tag{});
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
template <class S, class I, class Layout>
void simd_multi(const typename OperatorT<S, I>::crs_t& A,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& x,
                const Kokkos::View<S**, Layout, Kokkos::DefaultExecutionSpace>& y,
                int num_vectors) {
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

  Kokkos::parallel_for(
      "slako::spmm_simd", Kokkos::RangePolicy<exec_space>(0, rows),
      KOKKOS_LAMBDA(const I i) {
        const I begin = row_map(i);
        const I nnz = row_map(i + 1) - begin;
        const S* row_vals = values.data() + begin;
        const I* row_cols = entries.data() + begin;
        const std::span<const S> xs(x.data(), x.extent(0) * x.extent(1));

        simd_t acc[kSimdMaxVectors];
        for (int q = 0; q < nv; ++q) acc[q] = simd_t(S{0});
        I k = 0;
        for (; k + width <= nnz; k += width) {
          const simd_t v(row_vals + k, Kokkos::Experimental::element_aligned_tag{});
          if constexpr (kNativeGather<S>) {
            using simd_index_t = simd_index_of<S, I>;
            // col * col_scale, one lane at a time (a vector multiply of 64-bit
            // integers is not available on every ISA), then + q * q_stride per
            // vector.
            I scaled[64];
            for (int l = 0; l < width; ++l) scaled[l] = row_cols[k + l] * col_scale;
            const simd_index_t base(scaled, Kokkos::Experimental::element_aligned_tag{});
            for (int q = 0; q < nv; ++q) {
              const simd_index_t idx = base + simd_index_t(static_cast<I>(q) * q_stride);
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
template <class S, class I, class Layout>
class SimdMultiVectorImpl final : public MultiVectorPath {
 public:
  using op_t = OperatorT<S, I>;
  using vec_t = typename op_t::vec_t;

  SimdMultiVectorImpl(const op_t& op, const RunContext& ctx)
      : op_(op), nv_(ctx.num_vectors), buf_(op, ctx) {
    // The gather indexes X as one flat array.
    if (!buf_.x().span_is_contiguous() || !buf_.y().span_is_contiguous())
      throw std::runtime_error("slako: spmv_simd needs contiguous X and Y");
  }

  void run() override { simd_multi<S, I, Layout>(op_.csr(), buf_.x(), buf_.y(), nv_); }

  result_view_t result() override {
    return buf_.result(
        [&](const vec_t& x, const vec_t& y) { simd_single<S, I>(op_.csr(), x, y); });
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
    return std::make_unique<SimdMultiVectorImpl<S, I, Kokkos::LayoutRight>>(op, ctx);
  return std::make_unique<SimdMultiVectorImpl<S, I, Kokkos::LayoutLeft>>(op, ctx);
}

}  // namespace

template <class S, class I>
void SimdSpmvKernel<S, I>::setup(const RunContext& ctx) {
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

  // Same seed convention as SpmvKernel: fixed, random, reported, and drawn in
  // fp64 whatever the point's scalar type (see make_random_x()).
  x_ = make_random_x<S>("slako::x_simd", op_.num_cols(), ctx.seed);
  y_ = vec_t(Kokkos::view_alloc("slako::y_simd", Kokkos::WithoutInitializing),
             op_.num_rows());
  Kokkos::deep_copy(y_, S{0});

  if (op_.reorder() != Reorder::Natural) {
    xp_ = vec_t(Kokkos::view_alloc("slako::x_simd_perm", Kokkos::WithoutInitializing),
                op_.num_cols());
    yp_ = vec_t(Kokkos::view_alloc("slako::y_simd_perm", Kokkos::WithoutInitializing),
                op_.num_rows());
    op_.to_permuted(x_, xp_);
    Kokkos::deep_copy(yp_, S{0});
  }

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

template <class S, class I>
void SimdSpmvKernel<S, I>::run() {
  if (mv_) return mv_->run();
  const bool permuted = op_.reorder() != Reorder::Natural;
  simd_single<S, I>(op_.csr(), permuted ? xp_ : x_, permuted ? yp_ : y_);
}

template <class S, class I>
result_view_t SimdSpmvKernel<S, I>::result() const {
  if (mv_) return mv_->result();
  if (op_.reorder() != Reorder::Natural) op_.from_permuted(yp_, y_);
  return to_result<S>(y_, y64_);
}

template <class S, class I>
std::map<std::string, std::string> SimdSpmvKernel<S, I>::metadata() const {
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"num_vectors", std::to_string(ctx_.num_vectors)},
      {"vector_layout", to_string(ctx_.vector_layout)},
      {"simd_width", std::to_string(simd_width<S>())},
      {"simd_gather", kNativeGather<S> ? "native" : "emulated"},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"seed", std::to_string(ctx_.seed)}};
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

SLAKO_REGISTER(KernelRegistry, "spmv_simd",
               "y <- A*x, CSR, hand-rolled with Kokkos::Experimental::simd", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_simd", &make_typed_kernel<SimdSpmvKernel>));
               })

}  // namespace slako
