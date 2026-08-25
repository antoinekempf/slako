// SPDX-License-Identifier: BSD-3-Clause
#include <slako/kernels/SpmvKernel.hpp>

#include <Kokkos_Random.hpp>

namespace slako {
namespace {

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
  op_ = Operator::build(*ctx.matrix, ctx.format, ctx.block_size);

  x_ = vec_t(Kokkos::view_alloc("slako::x", Kokkos::WithoutInitializing), op_.num_cols());
  y_ = vec_t(Kokkos::view_alloc("slako::y", Kokkos::WithoutInitializing), op_.num_rows());

  // x aléatoire, jamais constant : un vecteur constant supprime toute
  // compensation d'erreur et rendrait flatteuse toute comparaison de précision
  // réduite ajoutée plus tard. Graine fixe, reportée dans l'enregistrement.
  Kokkos::Random_XorShift64_Pool<exec_space> pool(ctx.seed);
  Kokkos::fill_random(x_, pool, scalar_t{-1}, scalar_t{1});
  Kokkos::deep_copy(y_, scalar_t{0});

  using csr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, Operator::crs_t, vec_t, vec_t>;
  using bsr_handle_t =
      KokkosSparse::SPMVHandle<exec_space, Operator::bsr_t, vec_t, vec_t>;

  const auto algo = to_kk_algo(ctx.algo);
  if (ctx.format == Format::Csr)
    h_csr_ = std::make_unique<csr_handle_t>(algo);
  else
    h_bsr_ = std::make_unique<bsr_handle_t>(algo);

  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

void SpmvKernel::run() {
  // beta = 0 et non 1 : avec beta = 1 le résultat croît au fil des
  // répétitions et finit par déborder ou dénormaliser, ce qui change le temps
  // mesuré sans prévenir.
  //
  // Le handle est passé par pointeur (surcharge de KokkosSparse_spmv.hpp) :
  // .get() sur l'unique_ptr, pas de déréférencement.
  if (ctx_.format == Format::Csr)
    KokkosSparse::spmv(h_csr_.get(), "N", scalar_t{1}, op_.csr(), x_, scalar_t{0}, y_);
  else
    KokkosSparse::spmv(h_bsr_.get(), "N", scalar_t{1}, op_.bsr(), x_, scalar_t{0}, y_);
}

std::map<std::string, std::string> SpmvKernel::metadata() const {
  return {{"conversion_time_s", std::to_string(op_.conversion_time_s())},
          {"fill_ratio", std::to_string(op_.fill_ratio())},
          {"stored_values", std::to_string(op_.stored_values())},
          {"seed", std::to_string(ctx_.seed)}};
}

SLAKO_REGISTER(KernelRegistry, "spmv", "y <- A*x",
               [] { return std::unique_ptr<Kernel>(new SpmvKernel()); })

}  // namespace slako