// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <iostream>

#include <slako/engine/Expander.hpp>

int main() {
  slako::ExperimentSpec spec;
  spec.name = "t";
  spec.matrices = {{"m1", "matrix_market", {}, {}}};
  spec.kernels = {"spmv"};
  spec.axes = {{"format", {"csr", "bsr"}}, {"block_size", {"1", "4"}}};
  spec.constraints = {{{{"format", "csr"}}, {{"block_size", "1"}}}};
  spec.verify.reference = {{"format", "csr"}, {"block_size", "1"}};

  const auto sweep = slako::expand(spec);
  assert(sweep.size() == 3);
  assert(sweep[0].run_id("t") == sweep[0].run_id("t"));
  assert(sweep[0].run_id("t") != sweep[1].run_id("t"));

  const auto refs = slako::reference_indices(spec, sweep);
  assert(refs.at("m1") >= 0);
  spec.validate();

  auto bad = spec;
  bad.verify.reference = {{"format", "csr"}, {"block_size", "4"}};
  bool threw = false;
  try {
    bad.validate();
  } catch (...) {
    threw = true;
  }
  assert(threw);

  auto typo = spec;
  typo.axes["fromat"] = {"csr"};
  threw = false;
  try {
    typo.validate();
  } catch (...) {
    threw = true;
  }
  assert(threw);

  const auto parsed = slako::ExperimentSpec::from_string(R"(
schema: slako/experiment/v1
name: p
matrices: [{id: m, source: matrix_market, params: {path: a.mtx}}]
kernels: [spmv]
axes: {format: [csr, bsr], block_size: [1, 4]}
constraints: [{when: {format: csr}, require: {block_size: 1}}]
verify: {enabled: true, reference: {format: csr, block_size: 1}}
)");
  parsed.validate();
  assert(slako::expand(parsed).size() == 3);
  // 4 non quoté dans le YAML doit donner la chaîne "4".
  assert(parsed.axes.at("block_size")[1] == "4");

  std::cout << "expander: ok\n";
  return 0;
}