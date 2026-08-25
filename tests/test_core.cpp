// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <cmath>
#include <iostream>

#include <slako/core/Registry.hpp>
#include <slako/core/Samples.hpp>

namespace {
struct Dummy {
  virtual ~Dummy() = default;
  virtual int v() const = 0;
};
struct A final : Dummy {
  int v() const override { return 1; }
};
using DummyRegistry = slako::Registry<Dummy>;
SLAKO_REGISTER(DummyRegistry, "a", "test", [] { return std::unique_ptr<Dummy>(new A()); })
}  // namespace

int main() {
  slako::Samples s{{1.0, 2.0, 3.0, 100.0}};
  assert(s.median() == 2.5);
  assert(s.min() == 1.0);
  assert(s.mad() < 2.0);

  assert(DummyRegistry::instance().has("a"));
  assert(DummyRegistry::instance().create("a")->v() == 1);
  bool threw = false;
  try {
    DummyRegistry::instance().create("absent");
  } catch (...) {
    threw = true;
  }
  assert(threw);

  std::cout << "core: ok\n";
  return 0;
}