// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include <slako/format/Operator.hpp>
#include <slako/kernels/Kernel.hpp>
#include <slako/kernels/KernelUtil.hpp>

namespace slako {

// The SpMM (num_vectors > 1) side of a kernel, for one view layout. A kernel
// creates one in setup() when num_vectors > 1 and forwards run() and result() to
// it; the layout (`vector_layout`) is a runtime choice over a compile-time view
// type, hence an interface with one implementation per layout.
class MultiVectorPath {
 public:
  virtual ~MultiVectorPath() = default;
  virtual void run() = 0;
  // Column 0 of Y, in the matrix's natural numbering and in fp64: the vector the
  // sweep's single-vector reference is compared with. Before returning it,
  // checks every other column against a single-vector SpMV of the same operator
  // and throws if one differs: the columns of X are independent, so an error
  // that only touches some of them would otherwise go unseen.
  virtual result_view_t result() = 0;
};

// The X and Y multi-vectors of one sweep point, shared by every kernel that does
// SpMM, with the checks that make them comparable.
//
// X column j is drawn from seed + j, so it does not depend on num_vectors:
// column 0 is the vector the single-vector reference used, and the others are the
// same whatever the sweep. Y is zero-initialised. When the operator is also
// symmetrically reordered, x() and y() are the permuted copies the kernel works
// on, and result() maps column 0 back to the natural numbering.
template <class Scalar, class Index, class Layout, class Value = Scalar>
class MultiVectorBuffers {
 public:
  using exec_space = Kokkos::DefaultExecutionSpace;
  using op_t = OperatorT<Scalar, Index, Value>;
  using vec_t = typename op_t::vec_t;
  using mv_t = Kokkos::View<Scalar**, Layout, exec_space>;

  MultiVectorBuffers(const op_t& op, const RunContext& ctx)
      : op_(op), nv_(ctx.num_vectors), permuted_(op.reorder() != Reorder::Natural) {
    const std::size_t nr = op.num_rows(), nc = op.num_cols();
    x_ = mv_t(Kokkos::view_alloc(std::string("slako::X"), Kokkos::WithoutInitializing),
              nc, nv_);
    y_ = mv_t(Kokkos::view_alloc(std::string("slako::Y"), Kokkos::WithoutInitializing),
              nr, nv_);
    for (int j = 0; j < nv_; ++j) {
      const vec_t xj = make_random_x<Scalar>("slako::x_col", nc, ctx.seed + j);
      const mv_t x = x_;
      Kokkos::parallel_for(
          "slako::fill_X", Kokkos::RangePolicy<exec_space>(0, nc),
          KOKKOS_LAMBDA(const std::size_t i) { x(i, j) = xj(i); });
    }
    Kokkos::deep_copy(y_, Scalar{0});
    if (permuted_) {
      xp_ = mv_t(
          Kokkos::view_alloc(std::string("slako::X_perm"), Kokkos::WithoutInitializing),
          nc, nv_);
      yp_ = mv_t(
          Kokkos::view_alloc(std::string("slako::Y_perm"), Kokkos::WithoutInitializing),
          nr, nv_);
      op_.to_permuted(x_, xp_);
      Kokkos::deep_copy(yp_, Scalar{0});
    }
    Kokkos::fence();
  }

  // What the kernel reads and writes.
  const mv_t& x() const { return permuted_ ? xp_ : x_; }
  const mv_t& y() const { return permuted_ ? yp_ : y_; }
  int num_vectors() const { return nv_; }

  // Checks every column against `single(x_j, y_j)` -- the same kernel's
  // single-vector path, on the same column of X, in the operator's own numbering
  // -- then returns column 0 of Y in the natural numbering and in fp64. Untimed:
  // only called when the point is verified.
  template <class SingleVectorSpmv>
  result_view_t result(SingleVectorSpmv&& single) {
    check_columns(single);

    const std::size_t nr = op_.num_rows();
    vec_t col0(
        Kokkos::view_alloc(std::string("slako::Y_col0"), Kokkos::WithoutInitializing),
        nr);
    copy_column(y(), 0, col0);
    if (!permuted_) return to_result<Scalar>(col0, y64_);
    vec_t nat(
        Kokkos::view_alloc(std::string("slako::Y_col0_nat"), Kokkos::WithoutInitializing),
        nr);
    op_.from_permuted(col0, nat);
    return to_result<Scalar>(nat, y64_);
  }

 private:
  static void copy_column(const mv_t& m, int j, const vec_t& out) {
    Kokkos::parallel_for(
        "slako::copy_column", Kokkos::RangePolicy<exec_space>(0, out.extent(0)),
        KOKKOS_LAMBDA(const std::size_t i) { out(i) = m(i, j); });
    Kokkos::fence();
  }

  template <class SingleVectorSpmv>
  void check_columns(SingleVectorSpmv& single) {
    const mv_t& xi = x();
    const mv_t& yi = y();
    const std::size_t nr = op_.num_rows(), nc = op_.num_cols();
    vec_t xc(
        Kokkos::view_alloc(std::string("slako::x_check"), Kokkos::WithoutInitializing),
        nc);
    vec_t yc(
        Kokkos::view_alloc(std::string("slako::y_check"), Kokkos::WithoutInitializing),
        nr);
    // Same bounds as the sweep's own defaults: a summation order that differs
    // between the two paths is rounding, a wrong column is far above it.
    const double tol = std::is_same_v<Scalar, double> ? 1e-12 : 1e-4;

    for (int j = 1; j < nv_; ++j) {
      copy_column(xi, j, xc);
      single(xc, yc);
      Kokkos::fence();

      double num = 0.0, den = 0.0;
      Kokkos::parallel_reduce(
          "slako::check_column", Kokkos::RangePolicy<exec_space>(0, nr),
          KOKKOS_LAMBDA(const std::size_t i, double& a, double& b) {
            const double d = static_cast<double>(yi(i, j)) - static_cast<double>(yc(i));
            a += d * d;
            b += static_cast<double>(yc(i)) * static_cast<double>(yc(i));
          },
          num, den);
      const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
      if (!(rel <= tol))
        throw std::runtime_error(
            "slako: multi-vector column " + std::to_string(j) +
            " differs from a single-vector SpMV (rel_2norm=" + std::to_string(rel) + ")");
    }
  }

  const op_t& op_;
  int nv_;
  bool permuted_;
  mv_t x_, y_, xp_, yp_;
  result_view_t y64_;
};

}  // namespace slako
