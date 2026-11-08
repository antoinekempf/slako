// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SpmvKernel.hpp>

#include <Kokkos_Random.hpp>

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

}  // namespace

void SpmvKernel::setup(const RunContext& ctx) {
  ctx_ = ctx;
  op_ = Operator::build(*ctx.matrix, ctx.format, ctx.block_size, ctx.reorder);

  x_ = vec_t(Kokkos::view_alloc("slako::x", Kokkos::WithoutInitializing), op_.num_cols());
  y_ = vec_t(Kokkos::view_alloc("slako::y", Kokkos::WithoutInitializing), op_.num_rows());

  // Random x, never constant: a constant vector removes all cancellation and
  // would flatter any reduced-precision comparison added later. Fixed seed,
  // reported in the record.
  Kokkos::Random_XorShift64_Pool<exec_space> pool(ctx.seed);
  Kokkos::fill_random(x_, pool, scalar_t{-1}, scalar_t{1});
  Kokkos::deep_copy(y_, scalar_t{0});

  if (op_.reorder() != Reorder::Natural) {
    xp_ = vec_t(Kokkos::view_alloc("slako::x_perm", Kokkos::WithoutInitializing),
                op_.num_cols());
    yp_ = vec_t(Kokkos::view_alloc("slako::y_perm", Kokkos::WithoutInitializing),
                op_.num_rows());
    op_.to_permuted(x_, xp_);
    Kokkos::deep_copy(yp_, scalar_t{0});
  }

  using csr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, Operator::crs_t, vec_t, vec_t>;
  using bsr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, Operator::bsr_t, vec_t, vec_t>;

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

void SpmvKernel::run() {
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
    KokkosSparse::spmv(h_csr_.get(), "N", scalar_t{1}, op_.csr(), x, scalar_t{0}, y);
  else
    KokkosSparse::spmv(h_bsr_.get(), "N", scalar_t{1}, op_.bsr(), x, scalar_t{0}, y);
}

result_view_t SpmvKernel::result() const {
  if (op_.reorder() != Reorder::Natural) op_.from_permuted(yp_, y_);
  return y_;
}

std::map<std::string, std::string> SpmvKernel::metadata() const {
  std::map<std::string, std::string> m = {
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"stored_values", std::to_string(op_.stored_values())},
      {"seed", std::to_string(ctx_.seed)}};
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

SLAKO_REGISTER(KernelRegistry, "spmv", "y <- A*x",
               [] { return std::unique_ptr<Kernel>(new SpmvKernel()); })

}  // namespace slako