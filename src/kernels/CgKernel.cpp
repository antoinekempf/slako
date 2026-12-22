// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/CgKernel.hpp>

#include <KokkosSparse_spmv.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <map>
#include <memory>
#include <slako/kernels/BsrSimdCore.hpp>
#include <slako/kernels/CgBlas.hpp>
#include <slako/kernels/KernelUtil.hpp>
#include <slako/kernels/SimdUtil.hpp>
#include <slako/kernels/TypeDispatch.hpp>
#include <slako/kernels/WorkSchedule.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace slako {
namespace {

// A*p through KokkosKernels on CSR. The handle is built in setup(), outside the
// timed region.
template <class S, class I, class V>
struct CsrSpmv {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<S, I, V>;
  using vec_t = typename op_t::vec_t;
  using handle_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::crs_t, vec_t, vec_t>;

  static constexpr const char* kName = "cg_csr";
  static constexpr Format kFormat = Format::Csr;

  void setup(const op_t&, const RunContext& ctx) {
    if (ctx.schedule != Schedule::Static)
      throw std::runtime_error(
          std::string("slako: ") + kName +
          ": KokkosKernels' SpMV chooses its own schedule: schedule=" +
          to_string(ctx.schedule) + " is not supported, use static");
    handle_ = std::make_unique<handle_t>(KokkosSparse::SPMV_DEFAULT);
  }
  void add_metadata(std::map<std::string, std::string>&, const RunContext&) const {}
  void apply(const op_t& op, const vec_t& p, const vec_t& ap) {
    KokkosSparse::spmv(handle_.get(), "N", S{1}, op.csr(), p, S{0}, ap);
  }

  std::unique_ptr<handle_t> handle_;
};

// Same on KokkosKernels' native BSR.
template <class S, class I, class V>
struct BsrSpmv {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<S, I, V>;
  using vec_t = typename op_t::vec_t;
  using handle_t =
      KokkosSparse::SPMVHandle<exec_space, typename op_t::bsr_t, vec_t, vec_t>;

  static constexpr const char* kName = "cg_bsr";
  static constexpr Format kFormat = Format::Bsr;

  void setup(const op_t&, const RunContext& ctx) {
    if (ctx.schedule != Schedule::Static)
      throw std::runtime_error(
          std::string("slako: ") + kName +
          ": KokkosKernels' SpMV chooses its own schedule: schedule=" +
          to_string(ctx.schedule) + " is not supported, use static");
    if (!kNativeBsrSpmv<S, V>) throw std::runtime_error(kNoMixedBsrOnGpu);
    handle_ = std::make_unique<handle_t>(KokkosSparse::SPMV_DEFAULT);
  }
  void add_metadata(std::map<std::string, std::string>&, const RunContext&) const {}
  void apply(const op_t& op, const vec_t& p, const vec_t& ap) {
    if constexpr (kNativeBsrSpmv<S, V>)
      KokkosSparse::spmv(handle_.get(), "N", S{1}, op.bsr(), p, S{0}, ap);
  }

  std::unique_ptr<handle_t> handle_;
};

// A*p with the hand-rolled SIMD BSR kernel of spmv_bsr_simd (blocks repacked
// column-major in setup(), outside the timed region). kScalar selects the scalar
// SIMD ABI (width 1): same layout and loop structure, no SIMD.
template <class S, class I, class V, bool kScalar>
struct BsrSimdSpmvT {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<S, I, V>;
  using vec_t = typename op_t::vec_t;
  using simd_t = std::conditional_t<
      kScalar,
      Kokkos::Experimental::basic_simd<S, Kokkos::Experimental::simd_abi::scalar>,
      simd_of<S>>;

  static constexpr const char* kName = kScalar ? "cg_bsr_scalar" : "cg_bsr_simd";
  static constexpr Format kFormat = Format::Bsr;

  void setup(const op_t& op, const RunContext& ctx) {
    block_ = ctx.block_size;
    const int width = kScalar ? 1 : simd_width<S>();
    if (width > block_ || block_ % width != 0)
      throw std::runtime_error(std::string("slako: ") + kName +
                               " needs simd_width <= block_size and block_size % "
                               "simd_width == 0 (simd_width=" +
                               std::to_string(width) +
                               ", block_size=" + std::to_string(block_) + ")");
    bsr_simd::with_block_size(block_, [](auto) {});  // refuses an unsupported size now
    const auto& A = op.bsr();
    vals_cm_ = bsr_simd::repack_column_major_rows<V>(A.values, A.graph.row_map, block_);
    sched_ = WorkSchedule<I>(ctx.schedule, A.graph.row_map, A.numRows(),
                             static_cast<int>(exec_space().concurrency()));
    Kokkos::fence();
  }

  void apply(const op_t& op, const vec_t& p, const vec_t& ap) {
    bsr_simd::with_block_size(block_, [&](auto bc) {
      constexpr int B = decltype(bc)::value;
      bsr_simd::bsr_simd_single<simd_t, B, S, I, V>(op.bsr(), vals_cm_, p, ap, sched_);
    });
  }

  void add_metadata(std::map<std::string, std::string>& md, const RunContext& ctx) const {
    md["block_layout"] = "column_major";
    md["simd_abi"] = kScalar ? "scalar" : "native";
    md["simd_width"] = std::to_string(kScalar ? 1 : simd_width<S>());
    md["schedule"] = to_string(ctx.schedule);
    md["static_imbalance"] = std::to_string(sched_.static_imbalance());
    if (ctx.schedule == Schedule::Balanced)
      md["schedule_parts"] = std::to_string(sched_.parts());
  }

  int block_ = 0;
  Kokkos::View<V*, exec_space> vals_cm_;
  WorkSchedule<I> sched_;
};

template <class S, class I, class V>
using BsrSimdSpmv = BsrSimdSpmvT<S, I, V, false>;
template <class S, class I, class V>
using BsrScalarSpmv = BsrSimdSpmvT<S, I, V, true>;

}  // namespace

template <class S, class I, class V, template <class, class, class> class P>
void CgKernel<S, I, V, P>::setup(const RunContext& ctx) {
  using policy_t = P<S, I, V>;
  if (ctx.format != policy_t::kFormat)
    throw std::runtime_error(std::string("slako: ") + policy_t::kName +
                             " does not apply to this format");
  if (ctx.format == Format::Csr && ctx.block_size != 1)
    throw std::runtime_error("slako: cg_csr needs block_size=1");
  if (ctx.num_vectors != 1)
    throw std::runtime_error("slako: the CG kernels solve one right-hand side");
  if (ctx.algo != SpmvAlgo::Default)
    throw std::runtime_error("slako: the CG kernels use the default SpMV algorithm only");
  if (ctx.reorder != Reorder::Natural)
    throw std::runtime_error("slako: the CG kernels do not support reorder");

  iters_ = 20;
  if (const auto it = ctx.options.find("iters"); it != ctx.options.end()) {
    iters_ = std::stoi(it->second);
    if (iters_ < 1) throw std::runtime_error("slako: iters must be >= 1");
  }

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, ctx.format, ctx.block_size, ctx.reorder, ctx.seed);
  spmv_.setup(op_, ctx);
  buf_ = VectorBuffers<S, I, V>(op_, ctx.seed);

  const std::size_t n = static_cast<std::size_t>(op_.num_rows());
  auto make = [n](const char* label) {
    vec_t v(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), n);
    Kokkos::deep_copy(v, S{0});
    return v;
  };
  sol_ = make("slako::cg_x");
  r_ = make("slako::cg_r");
  p_ = make("slako::cg_p");
  ap_ = make("slako::cg_ap");

  // One iteration: the SpMV plus 12 passes of BLAS-1 over n entries (p.Ap 2,
  // x+=ap 3, r-=a*Ap 3, r.r 1, p=r+bp 3), compulsory traffic like spmv_cost.
  // Initialisation: x=0 (1), r=b (2), p=b (2), r.r (1).
  const Cost spmv = op_.spmv_cost(*ctx.matrix);
  const double n_rows = static_cast<double>(ctx.matrix->rows);
  const double sv = static_cast<double>(sizeof(S));
  const double its = static_cast<double>(iters_);
  const double blas_bytes = 12.0 * n_rows * sv;
  const double init_bytes = 6.0 * n_rows * sv;
  cost_.flops = its * (spmv.flops + 10.0 * n_rows) + 2.0 * n_rows;
  cost_.bytes_min = its * (spmv.bytes_min + blas_bytes) + init_bytes;
  cost_.bytes_max = its * (spmv.bytes_max + blas_bytes) + init_bytes;
}

template <class S, class I, class V, template <class, class, class> class P>
void CgKernel<S, I, V, P>::run() {
  const vec_t& b = buf_.x();
  Kokkos::deep_copy(sol_, S{0});
  Kokkos::deep_copy(r_, b);
  Kokkos::deep_copy(p_, b);

  S rr = cg::dot(r_, r_);
  const S rr0 = rr;
  for (int it = 0; it < iters_; ++it) {  // fixed count, no early exit
    spmv_.apply(op_, p_, ap_);           // ap = A p
    const S alpha = rr / cg::dot(p_, ap_);
    cg::axpy(alpha, p_, sol_);  // x += alpha p
    cg::axpy(-alpha, ap_, r_);  // r -= alpha ap
    const S rr_new = cg::dot(r_, r_);
    const S beta = rr_new / rr;
    cg::xpay(r_, beta, p_);  // p = r + beta p
    rr = rr_new;
  }
  Kokkos::fence();
  rel_residual_ = std::sqrt(static_cast<double>(rr) / static_cast<double>(rr0));
}

template <class S, class I, class V, template <class, class, class> class P>
result_view_t CgKernel<S, I, V, P>::result() const {
  return to_result<S>(sol_, sol64_);
}

template <class S, class I, class V, template <class, class, class> class P>
std::map<std::string, std::string> CgKernel<S, I, V, P>::metadata() const {
  std::map<std::string, std::string> md = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"block_size", std::to_string(ctx_.block_size)},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"seed", std::to_string(ctx_.seed)},
      {"cg_iters", std::to_string(iters_)},
      {"cg_blas1", "unfused"}};
  std::ostringstream res;
  res << std::scientific << std::setprecision(3) << rel_residual_;
  md["cg_rel_residual"] = res.str();  // recursive residual
  spmv_.add_metadata(md, ctx_);
  for (const auto& kv : op_.reorder_metadata()) md.insert(kv);
  return md;
}

namespace {

template <template <class, class, class> class P>
struct CgFactory {
  template <class S, class I, class V>
  static std::unique_ptr<Kernel> make() {
    return std::make_unique<CgKernel<S, I, V, P>>();
  }
};

}  // namespace

SLAKO_REGISTER(KernelRegistry, "cg_csr",
               "unpreconditioned CG, fixed iterations, CSR SpMV (KokkosKernels)", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "cg_csr", &make_typed_kernel<CgFactory<CsrSpmv>>));
               });

SLAKO_REGISTER(KernelRegistry, "cg_bsr",
               "unpreconditioned CG, fixed iterations, BSR SpMV (KokkosKernels)", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "cg_bsr", &make_typed_kernel<CgFactory<BsrSpmv>>));
               });

SLAKO_REGISTER(KernelRegistry, "cg_bsr_simd",
               "unpreconditioned CG, fixed iterations, hand-rolled SIMD BSR SpMV "
               "(blocks repacked column-major)",
               [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "cg_bsr_simd", &make_typed_kernel<CgFactory<BsrSimdSpmv>>));
               });

SLAKO_REGISTER(KernelRegistry, "cg_bsr_scalar",
               "unpreconditioned CG, fixed iterations, SIMD BSR SpMV with the scalar ABI "
               "(blocks repacked column-major, no SIMD)",
               [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "cg_bsr_scalar", &make_typed_kernel<CgFactory<BsrScalarSpmv>>));
               });
}  // namespace slako
