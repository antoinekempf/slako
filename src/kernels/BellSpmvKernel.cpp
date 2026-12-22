// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/BellSpmvKernel.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <slako/kernels/TypeDispatch.hpp>

namespace slako {
namespace {

// One thread per row. B is the block size, or 0 to read it at run time.
template <int B, class S, class I, class V>
void bell_flat(const typename OperatorT<S, I, V>::bell_t& A,
               const typename OperatorT<S, I, V>::vec_t& x,
               const typename OperatorT<S, I, V>::vec_t& y) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  const auto entries = A.entries;
  const auto values = A.values;
  const I n = A.num_rows, nb = A.num_block_rows, width = A.width;
  const I runtime_b = A.block;
  Kokkos::parallel_for(
      "slako::spmv_bell", Kokkos::RangePolicy<exec_space>(0, n),
      KOKKOS_LAMBDA(const I r) {
        const I b = B > 0 ? I(B) : runtime_b;
        const I ib = r / b;
        S sum = 0;
        for (I k = 0; k < width; ++k) {
          const I col = entries(ib + k * nb) * b;
          for (I j = 0; j < b; ++j)
            sum += static_cast<S>(values(r + (k * b + j) * n)) * x(col + j);
        }
        y(r) = sum;
      });
}

// Teams of `cells` block rows sharing their x entries through scratch memory.
template <int B, class S, class I, class V>
void bell_team(const typename OperatorT<S, I, V>::bell_t& A,
               const typename OperatorT<S, I, V>::vec_t& x,
               const typename OperatorT<S, I, V>::vec_t& y, int cells) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using policy_t = Kokkos::TeamPolicy<exec_space>;
  using scratch_t = Kokkos::View<S*, typename exec_space::scratch_memory_space,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const auto entries = A.entries;
  const auto values = A.values;
  const I n = A.num_rows, nb = A.num_block_rows, width = A.width;
  const I runtime_b = A.block;
  const I team_cells = cells;
  const int league = static_cast<int>((nb + team_cells - 1) / team_cells);
  const auto scratch = scratch_t::shmem_size(static_cast<std::size_t>(team_cells) *
                                             static_cast<std::size_t>(width * runtime_b));
  Kokkos::parallel_for(
      "slako::spmv_bell_team",
      policy_t(league, Kokkos::AUTO).set_scratch_size(0, Kokkos::PerTeam(scratch)),
      KOKKOS_LAMBDA(const typename policy_t::member_type& team) {
        const I b = B > 0 ? I(B) : runtime_b;
        const I first = static_cast<I>(team.league_rank()) * team_cells;
        const I count = nb - first < team_cells ? nb - first : team_cells;
        const I per_cell = width * b;
        scratch_t xs(team.team_scratch(0), static_cast<std::size_t>(team_cells) *
                                               static_cast<std::size_t>(per_cell));
        // One item per (block row, block): copy the b entries of x it reads.
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, count * width),
                             [&](const I q) {
                               const I c = q / width, k = q % width;
                               const I col = entries(first + c + k * nb) * b;
                               for (I j = 0; j < b; ++j)
                                 xs(c * per_cell + k * b + j) = x(col + j);
                             });
        team.team_barrier();
        // One item per row.
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, count * b), [&](const I q) {
          const I r = first * b + q;
          const I base = (q / b) * per_cell;
          S sum = 0;
          for (I k = 0; k < width; ++k)
            for (I j = 0; j < b; ++j)
              sum += static_cast<S>(values(r + (k * b + j) * n)) * xs(base + k * b + j);
          y(r) = sum;
        });
      });
}

// Runtime block size -> compile-time B for the usual DG blocks (P1 4, Q1 8, P2 10, P3
// 20, Q2 27), 0 for the others. Returns whether the size has an instantiation.
template <class F>
bool with_bell_block(int b, F&& f) {
  switch (b) {
    case 4:
      f(std::integral_constant<int, 4>{});
      return true;
    case 8:
      f(std::integral_constant<int, 8>{});
      return true;
    case 10:
      f(std::integral_constant<int, 10>{});
      return true;
    case 20:
      f(std::integral_constant<int, 20>{});
      return true;
    case 27:
      f(std::integral_constant<int, 27>{});
      return true;
    default:
      f(std::integral_constant<int, 0>{});
      return false;
  }
}

}  // namespace

template <class S, class I, class V, bool Team>
void BellSpmvKernel<S, I, V, Team>::setup(const RunContext& ctx) {
  if (ctx.format != Format::Bell)
    throw std::runtime_error(
        "slako: spmv_bell and spmv_bell_team only support format=bell");
  if (ctx.num_vectors != 1)
    throw std::runtime_error(
        "slako: spmv_bell and spmv_bell_team are SpMV only (num_vectors=1)");
  if (ctx.algo != SpmvAlgo::Default)
    throw std::runtime_error(
        "slako: spmv_bell and spmv_bell_team have no algorithm choice: use "
        "spmv_algorithm: default");
  if (ctx.schedule != Schedule::Static)
    throw std::runtime_error("slako: spmv_bell and spmv_bell_team need schedule=static");
  const auto it = ctx.options.find("team_cells");
  if constexpr (Team) {
    team_cells_ = it == ctx.options.end() ? 64 : std::stoi(it->second);
    if (team_cells_ < 1)
      throw std::runtime_error("slako: spmv_bell_team param team_cells must be >= 1");
  } else if (it != ctx.options.end()) {
    throw std::runtime_error("slako: team_cells is a param of spmv_bell_team");
  }

  ctx_ = ctx;
  op_ = op_t::build(*ctx.matrix, Format::Bell, ctx.block_size, ctx.reorder, ctx.seed);
  if constexpr (Team) {
    const std::size_t need = sizeof(S) * static_cast<std::size_t>(team_cells_) *
                             static_cast<std::size_t>(op_.bell().width) *
                             static_cast<std::size_t>(ctx.block_size);
    const std::size_t room = static_cast<std::size_t>(
        Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>::scratch_size_max(0));
    // Kokkos aligns the scratch it hands out: leave it some room.
    if (need + 64 > room)
      throw std::runtime_error("slako: spmv_bell_team: " + std::to_string(team_cells_) +
                               " cells need " + std::to_string(need) +
                               " bytes of team scratch, this execution space has " +
                               std::to_string(room) + ": lower team_cells");
  }
  buf_ = VectorBuffers<S, I, V>(op_, ctx.seed);
  cost_ = op_.spmv_cost(*ctx.matrix);
  Kokkos::fence();
}

template <class S, class I, class V, bool Team>
void BellSpmvKernel<S, I, V, Team>::run() {
  with_bell_block(ctx_.block_size, [&](auto bc) {
    constexpr int B = decltype(bc)::value;
    if constexpr (Team)
      bell_team<B, S, I, V>(op_.bell(), buf_.x(), buf_.y(), team_cells_);
    else
      bell_flat<B, S, I, V>(op_.bell(), buf_.x(), buf_.y());
  });
}

template <class S, class I, class V, bool Team>
result_view_t BellSpmvKernel<S, I, V, Team>::result() const {
  return buf_.result(op_);
}

template <class S, class I, class V, bool Team>
std::map<std::string, std::string> BellSpmvKernel<S, I, V, Team>::metadata() const {
  std::map<std::string, std::string> m = {
      {"arith", to_string(ctx_.arith)},
      {"index_type", to_string(ctx_.index_type)},
      {"block_size", std::to_string(ctx_.block_size)},
      {"bell_width", std::to_string(op_.bell().width)},
      {"bell_variant", Team ? "team" : "flat"},
      {"team_cells", std::to_string(team_cells_)},
      {"block_unrolled", with_bell_block(ctx_.block_size, [](auto) {}) ? "yes" : "no"},
      {"conversion_time_s", std::to_string(op_.conversion_time_s())},
      {"fill_ratio", std::to_string(op_.fill_ratio())},
      {"stored_values", std::to_string(op_.stored_values())},
      {"seed", std::to_string(ctx_.seed)}};
  for (const auto& kv : op_.reorder_metadata()) m.insert(kv);
  return m;
}

namespace {
template <bool Team>
struct BellFactory {
  template <class S, class I, class V>
  static std::unique_ptr<Kernel> make() {
    return std::make_unique<BellSpmvKernel<S, I, V, Team>>();
  }
};
}  // namespace

SLAKO_REGISTER(KernelRegistry, "spmv_bell",
               "y <- A*x, block ELLPACK (format=bell), hand-rolled", [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_bell", &make_typed_kernel<BellFactory<false>>));
               })

SLAKO_REGISTER(KernelRegistry, "spmv_bell_team",
               "y <- A*x, block ELLPACK (format=bell), teams of block rows sharing x",
               [] {
                 return std::unique_ptr<Kernel>(new TypeDispatchedKernel(
                     "spmv_bell_team", &make_typed_kernel<BellFactory<true>>));
               })

}  // namespace slako
