// SPDX-License-Identifier: CeCILL-B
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
struct B final : Dummy {
  int v() const override { return 2; }
};
using DummyRegistry = slako::Registry<Dummy>;
SLAKO_REGISTER(DummyRegistry, "a", "test", [] { return std::unique_ptr<Dummy>(new A()); })
SLAKO_REGISTER(DummyRegistry, "b", "test", [] { return std::unique_ptr<Dummy>(new B()); })
}  // namespace

int main() {
  slako::Samples s{{1.0, 2.0, 3.0, 100.0}};
  assert(s.median() == 2.5);
  assert(s.min() == 1.0);
  assert(s.mad() < 2.0);

  assert(DummyRegistry::instance().has("a"));
  assert(DummyRegistry::instance().create("a")->v() == 1);
  // Two registrations in one file stay two: see SLAKO_REGISTER.
  assert(DummyRegistry::instance().create("b")->v() == 2);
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