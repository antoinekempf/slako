// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SimdSpmvKernel.hpp>

#include <functional>
#include <span>
#include <stdexcept>

#include <Kokkos_Random.hpp>
#include <Kokkos_SIMD.hpp>

namespace slako {
namespace {

using simd_t = Kokkos::Experimental::simd<scalar_t>;
// NOT Kokkos::Experimental::simd<ordinal_t>: that picks ordinal_t's OWN
// native width, which is not simd_t's on any ISA where the two types differ
// in size -- e.g. on AVX2, simd<double> is 4-wide (256 bits / 64) but
// simd<int> is 8-wide (256 bits / 32). unchecked_gather_from needs exactly
// as many indices as simd_t has lanes, so the index type is pinned to
// simd_t's own Abi instead of asking Kokkos to pick one for ordinal_t.
// Caught only by actually compiling for AVX2 (avx2_fixed_size<4> vs <8> is
// a hard compile error there); silently well-defined by coincidence on the
// NEON build this kernel was first written and tested against, which is
// exactly why this needed a second ISA to find.
using simd_index_t =
    Kokkos::Experimental::basic_simd<ordinal_t, typename simd_t::abi_type>;

// Not constexpr: basic_simd<T,Abi>::size is itself a runtime-callable
// integral_constant, and there is no need to force this through a constexpr
// path just to read it once at static-init time.
const int kSimdWidth = static_cast<int>(simd_t::size());

}  // namespace

void SimdSpmvKernel::setup(const RunContext& ctx) {
  if (ctx.format != Format::Csr || ctx.block_size != 1)
    throw std::runtime_error(
        "slako: spmv_simd only supports format=csr, block_size=1 (a "
        "block-SIMD variant is future work -- see SimdSpmvKernel.hpp)");

  ctx_ = ctx;
  op_ = Operator::build(*ctx.matrix, Format::Csr, 1, ctx.reorder);

  x_ = vec_t(Kokkos::view_alloc("slako::x_simd", Kokkos::WithoutInitializing),
             op_.num_cols());
  y_ = vec_t(Kokkos::view_alloc("slako::y_simd", Kokkos::WithoutInitializing),
             op_.num_rows());

  // Same seed convention as SpmvKernel: fixed, random, reported.
  Kokkos::Random_XorShift64_Pool<exec_space> pool(ctx.seed);
  Kokkos::fill_random(x_, pool, scalar_t{-1}, scalar_t{1});
  Kokkos::deep_copy(y_, scalar_t{0});

  if (op_.reorder() != Reorder::Natural) {
    xp_ = vec_t(Kokkos::view_alloc("slako::x_simd_perm", Kokkos::WithoutInitializing),
                op_.num_cols());
    yp_ = vec_t(Kokkos::view_alloc("slako::y_simd_perm", Kokkos::WithoutInitializing),
                op_.num_rows());
    op_.to_permuted(x_, xp_);
    Kokkos::deep_copy(yp_, scalar_t{0});
  }

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

void SimdSpmvKernel::run() {
  const auto row_map = op_.csr().graph.row_map;
  const auto entries = op_.csr().graph.entries;
  const auto values = op_.csr().values;
  const bool permuted = op_.reorder() != Reorder::Natural;
  const auto x = permuted ? xp_ : x_;
  const auto y = permuted ? yp_ : y_;
  const ordinal_t rows = op_.num_rows();
  const int width = kSimdWidth;

  Kokkos::parallel_for(
      "slako::spmv_simd", Kokkos::RangePolicy<exec_space>(0, rows),
      KOKKOS_LAMBDA(const ordinal_t i) {
        const size_type begin = row_map(i);
        const size_type end = row_map(i + 1);
        const size_type nnz = end - begin;
        const scalar_t* row_vals = values.data() + begin;
        const ordinal_t* row_cols = entries.data() + begin;
        const std::span<const scalar_t> xs(x.data(), x.extent(0));

        simd_t acc(scalar_t{0});
        size_type k = 0;
        for (; k + width <= nnz; k += width) {
          const simd_t v(row_vals + k, Kokkos::Experimental::element_aligned_tag{});
          const simd_index_t col(row_cols + k,
                                 Kokkos::Experimental::element_aligned_tag{});
          const auto xg = Kokkos::Experimental::unchecked_gather_from(xs, col);
          acc = acc + v * xg;
        }
        scalar_t sum = Kokkos::Experimental::reduce(acc, std::plus<>());
        // Tail: fewer than `width` nonzeros left in this row -- plain scalar.
        for (; k < nnz; ++k) sum += row_vals[k] * x(row_cols[k]);
        y(i) = sum;
      });
}

result_view_t SimdSpmvKernel::result() const {
  if (op_.reorder() != Reorder::Natural) op_.from_permuted(yp_, y_);
  return y_;
}

std::map<std::string, std::string> SimdSpmvKernel::metadata() const {
  std::map<std::string, std::string> m = {
      {"simd_width", std::to_string(kSimdWidth)},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"seed", std::to_string(ctx_.seed)}};
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

SLAKO_REGISTER(KernelRegistry, "spmv_simd",
               "y <- A*x, CSR, hand-rolled with Kokkos::Experimental::simd",
               [] { return std::unique_ptr<Kernel>(new SimdSpmvKernel()); })

}  // namespace slako
