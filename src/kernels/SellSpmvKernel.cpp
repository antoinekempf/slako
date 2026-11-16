// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SellSpmvKernel.hpp>

#include <stdexcept>
#include <string>

#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>

namespace slako {

template <class S, class I>
void SellSpmvKernel<S, I>::setup(const RunContext& ctx) {
  if (ctx.format != Format::Sell || ctx.block_size != 1)
    throw std::runtime_error(
        "slako: spmv_sell only supports format=sell, block_size=1 (use spmv for csr "
        "and bsr)");
  if (ctx.num_vectors != 1)
    throw std::runtime_error("slako: spmv_sell only supports num_vectors=1");

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, Format::Sell, 1, ctx.reorder, ctx.seed,
                    SellParams{ctx.sell_c, ctx.sell_sigma});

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
  const auto& sell = op_.sell();
  const auto offsets = sell.slice_offsets;
  const auto entries = sell.entries;
  const auto values = sell.values;
  const auto row_of_slot = sell.row_of_slot;
  const I rows = sell.num_rows;
  const I c = sell.c;
  const bool sorted = sell.sigma > 1;
  const bool permuted = op_.reorder() != Reorder::Natural;
  const vec_t x = permuted ? xp_ : x_;
  const vec_t y = permuted ? yp_ : y_;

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

template <class S, class I>
result_view_t SellSpmvKernel<S, I>::result() const {
  if (op_.reorder() != Reorder::Natural) op_.from_permuted(yp_, y_);
  return to_result<S>(y_, y64_);
}

template <class S, class I>
std::map<std::string, std::string> SellSpmvKernel<S, I>::metadata() const {
  const auto& sell = op_.sell();
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"num_vectors", "1"},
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
