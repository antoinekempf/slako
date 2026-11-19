// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>
#include <string>

#include <Kokkos_Core.hpp>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/KernelUtil.hpp>

namespace slako {

// The x and y vectors of one single-vector sweep point, shared by every kernel
// that does SpMV (the multi-vector counterpart is MultiVectorBuffers).
//
// x is random, never constant (a constant vector removes all cancellation and
// would flatter any reduced-precision comparison), drawn from `seed` and always
// in fp64 before being converted (see make_random_x()); y starts at zero. When
// the operator is also symmetrically reordered (the `reorder` axis) a kernel works
// on the permuted copies x() and y(), made here once, and result() maps y back to
// the natural numbering, outside the timed region. Without a reordering x() and y()
// are the natural vectors themselves.
template <class Scalar, class Index, class Value = Scalar>
class VectorBuffers {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index, Value>;
  using vec_t = typename op_t::vec_t;

  VectorBuffers() = default;

  VectorBuffers(const op_t& op, std::uint64_t seed)
      : permuted_(op.reorder() != Reorder::Natural) {
    x_ = make_random_x<Scalar>("slako::x", op.num_cols(), seed);
    y_ = vec_t(Kokkos::view_alloc(std::string("slako::y"), Kokkos::WithoutInitializing),
               op.num_rows());
    Kokkos::deep_copy(y_, Scalar{0});
    if (permuted_) {
      xp_ = vec_t(
          Kokkos::view_alloc(std::string("slako::x_perm"), Kokkos::WithoutInitializing),
          op.num_cols());
      yp_ = vec_t(
          Kokkos::view_alloc(std::string("slako::y_perm"), Kokkos::WithoutInitializing),
          op.num_rows());
      op.to_permuted(x_, xp_);
      Kokkos::deep_copy(yp_, Scalar{0});
    }
  }

  // What the kernel reads and writes.
  const vec_t& x() const { return permuted_ ? xp_ : x_; }
  const vec_t& y() const { return permuted_ ? yp_ : y_; }

  // y in the natural numbering and in fp64, as Kernel::result() promises.
  result_view_t result(const op_t& op) const {
    if (permuted_) op.from_permuted(yp_, y_);
    return to_result<Scalar>(y_, y64_);
  }

 private:
  bool permuted_ = false;
  vec_t x_, y_;                // natural numbering
  vec_t xp_, yp_;              // permuted, only when the operator is reordered
  mutable result_view_t y64_;  // fp64 copy of y_, only used when Scalar != fp64
};

}  // namespace slako
