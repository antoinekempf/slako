// SPDX-License-Identifier: CeCILL-B
#include <slako/kernels/SpmvKernel.hpp>

#include <memory>

#include <slako/kernels/TypeDispatch.hpp>

namespace slako {

namespace {
struct SpmvFactory {
  template <class S, class I, class V>
  static std::unique_ptr<Kernel> make() {
    return std::make_unique<SpmvKernel<S, I, V>>();
  }
};
}  // namespace

SLAKO_REGISTER(KernelRegistry, "spmv", "y <- A*x", [] {
  return std::unique_ptr<Kernel>(
      new TypeDispatchedKernel("spmv", &make_typed_kernel<SpmvFactory>));
})

}  // namespace slako