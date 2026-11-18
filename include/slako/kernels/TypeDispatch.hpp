// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include <slako/kernels/Kernel.hpp>

namespace slako {

// `arith` and `index_type` are sweep axes, but KokkosKernels' types carry them
// at compile time. A kernel that supports them is written as a template on the
// vector scalar, the index and the value type; the registry only knows a Kernel by
// name and creates it before the point's configuration is known, so what it
// registers is this dispatcher. Its setup() picks the instantiation from the RunContext
// and everything else forwards. The cost is one extra virtual call per run(), around a
// full SpMV: unmeasurable, as for the format branch in Operator.
using TypedKernelFactory = std::unique_ptr<Kernel> (*)(Arith, IndexType);

// `Factory` is a small struct with `template <class S, class I, class V> static
// std::unique_ptr<Kernel> make()`: S the type of the vectors and of the accumulation, I
// the index type, V the type of the matrix values. The three precisions are (double,
// double), (float, float) and, for mixed, vectors in double over values in float.
template <class Factory>
std::unique_ptr<Kernel> make_typed_kernel(Arith a, IndexType i) {
  auto with_types = [i]<class S, class V>() -> std::unique_ptr<Kernel> {
    if (i == IndexType::Int64) return Factory::template make<S, std::int64_t, V>();
    return Factory::template make<S, std::int32_t, V>();
  };
  switch (a) {
    case Arith::Fp32:
      return with_types.template operator()<float, float>();
    case Arith::Mixed:
      return with_types.template operator()<double, float>();
    default:
      return with_types.template operator()<double, double>();
  }
}

class TypeDispatchedKernel final : public Kernel {
 public:
  TypeDispatchedKernel(std::string name, TypedKernelFactory factory)
      : name_(std::move(name)), factory_(factory) {}

  std::string name() const override { return name_; }
  void setup(const RunContext& ctx) override {
    impl_ = factory_(ctx.arith, ctx.index_type);
    impl_->setup(ctx);
  }
  void warmup() override { impl().warmup(); }
  void run() override { impl().run(); }
  Cost cost() const override { return impl().cost(); }
  result_view_t result() const override { return impl().result(); }
  std::map<std::string, std::string> metadata() const override {
    return impl().metadata();
  }

 private:
  Kernel& impl() const {
    if (!impl_) throw std::logic_error("slako: kernel used before setup(): " + name_);
    return *impl_;
  }
  std::string name_;
  TypedKernelFactory factory_;
  std::unique_ptr<Kernel> impl_;
};

}  // namespace slako
