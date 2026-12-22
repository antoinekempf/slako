// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <iostream>
#include <slako/core/Types.hpp>

int main() {
  for (auto f : {slako::Format::Csr, slako::Format::Bsr, slako::Format::Sell,
                 slako::Format::Ell, slako::Format::Bell}) {
    slako::Format back;
    assert(slako::from_string(slako::to_string(f), back) && back == f);
  }
  slako::Format f;
  assert(!slako::from_string("ellpack", f));
  assert(slako::accepted_values("format").size() == 5);
  std::cout << "types: ok\n";
  return 0;
}
