// SPDX-License-Identifier: BSD-3-Clause
#include <cassert>
#include <iostream>

#include <slako/engine/Expander.hpp>

int main() {
  slako::ExperimentSpec spec;
  spec.name = "t";
  spec.matrices = {{"m1", "matrix_market", {}, {}}};
  spec.kernels = {{"spmv", {}}};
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
  assert(parsed.axes.at("block_size")[1] == "4");
  // Short form (`kernels: [spmv]`) is a name with empty params.
  assert(parsed.kernels.size() == 1);
  assert(parsed.kernels[0].name == "spmv");
  assert(parsed.kernels[0].params.empty());

  // Long form: a kernel entry can carry its own free-form params, read back
  // from RunContext::options and never inspected by ExperimentSpec/Expander
  // themselves -- same pattern as matrices[].params.
  const auto with_params = slako::ExperimentSpec::from_string(R"(
schema: slako/experiment/v1
name: p2
matrices: [{id: m, source: matrix_market, params: {path: a.mtx}}]
kernels: [{name: spmv, params: {tile: "8", unroll: "4"}}]
axes: {format: [csr], block_size: [1]}
verify: {enabled: true, reference: {format: csr, block_size: 1}}
)");
  with_params.validate();
  assert(with_params.kernels[0].name == "spmv");
  assert(with_params.kernels[0].params.at("tile") == "8");
  assert(with_params.kernels[0].params.at("unroll") == "4");

  auto dup = with_params;
  dup.kernels.push_back({"spmv", {}});
  threw = false;
  try {
    dup.validate();
  } catch (...) {
    threw = true;
  }
  assert(threw);

  std::cout << "expander: ok\n";
  return 0;
}