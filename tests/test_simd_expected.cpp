// SPDX-License-Identifier: CeCILL-B
// Is the SIMD path really vectorised? The SIMD kernels give right answers at any width,
// including 1 (a Kokkos built for no architecture), so every other test passes whether
// the vector code ran or not. A job that builds Kokkos for a vector ISA states the width
// it expects (-DSLAKO_EXPECT_SIMD_WIDTH=<lanes of a double>), and this test checks that
// the build really has it: a configuration that silently fell back to scalar fails here.
#include <cassert>
#include <iostream>

#include <Kokkos_Core.hpp>
#include <slako/kernels/SimdUtil.hpp>

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  const int d = slako::simd_width<double>();
  const int f = slako::simd_width<float>();
  assert(d >= 1 && f >= d);  // a float is never fewer lanes than a double
#ifdef SLAKO_EXPECT_SIMD_WIDTH
  if (d != SLAKO_EXPECT_SIMD_WIDTH || f != 2 * SLAKO_EXPECT_SIMD_WIDTH) {
    std::cerr << "simd_expected: expected " << SLAKO_EXPECT_SIMD_WIDTH
              << " double lanes and " << 2 * SLAKO_EXPECT_SIMD_WIDTH
              << " float lanes, the build has " << d << " and " << f << "\n";
    return 1;
  }
  std::cout << "simd_expected: ok (" << d << " double lanes, " << f << " float lanes)\n";
#else
  std::cout << "simd_expected: no width expected (" << d << " double lanes, " << f
            << " float lanes)\n";
#endif
  return 0;
}
