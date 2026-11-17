// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <cctype>
#include <iostream>
#include <stdexcept>
#include <string>

#include <slako/engine/Expander.hpp>
#include <slako/engine/Runner.hpp>

int main() {
  slako::ExperimentSpec spec;
  spec.name = "t";
  spec.matrices = {{"m1", "matrix_market", {}, {}}};
  spec.kernels = {{"spmv", {}}};
  spec.axes = {{"format", {"csr", "bsr"}}, {"block_size", {"1", "4"}}};
  spec.constraints = {{{{"format", {"csr"}}}, {{"block_size", {"1"}}}}};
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

  // run_id is always 16 hex digits: it is the key two sites join their result
  // files on, so it must not depend on how many leading zeros the hash has.
  for (const auto& rs : sweep) {
    const auto id = rs.run_id("t");
    assert(id.size() == 16);
    for (unsigned char c : id) assert(std::isxdigit(c));
  }
  for (int i = 0; i < 400; ++i) {  // enough variety to hit a leading zero
    slako::RunSpec rs;
    rs.matrix_id = "m" + std::to_string(i);
    rs.kernel = "spmv";
    assert(rs.run_id("t").size() == 16);
  }

  // A key the parser does not know is an error, wherever it appears: a typo must
  // not silently run a different experiment.
  const std::string good = R"(
schema: slako/experiment/v1
name: strict
matrices: [{id: m, source: dg_structured, params: {nx: 2, ny: 2, nz: 2, p: 0}}]
kernels: [spmv]
axes: {format: [csr], block_size: [1]}
verify: {enabled: true, reference: {format: csr, block_size: 1}}
)";
  slako::ExperimentSpec::from_string(good).validate();
  auto must_reject = [&](const std::string& yaml, const std::string& mentions) {
    bool rejected = false;
    try {
      slako::ExperimentSpec::from_string(yaml).validate();
    } catch (const std::runtime_error& e) {
      rejected = std::string(e.what()).find(mentions) != std::string::npos;
    }
    assert(rejected);
  };
  must_reject(good + "measure: {repetitons: 3}\n", "repetitons");  // misspelt measure key
  must_reject(good + "outptu: {dir: x}\n", "outptu");              // misspelt section
  must_reject(R"(
schema: slako/experiment/v1
name: x
matrices: [{id: m, source: dg_structured}]
kernels: [spmv]
verify: {enabled: true, tolerance: 1.0e-9}
)",
              "tolerance");  // misspelt verify key
  must_reject(R"(
schema: slako/experiment/v1
name: x
matrices: [{id: m, sauce: dg_structured}]
kernels: [spmv]
)",
              "sauce");  // misspelt matrix key
  must_reject(R"(
schema: slako/experiment/v1
name: x
matrices: [{id: m, source: dg_structured}]
kernels: [{name: spmv, parms: {a: b}}]
)",
              "parms");  // misspelt kernel key

  // Unknown kernel / matrix source: caught by check_registered(), with what is
  // available listed. Registration is by static initialisation in libslako, so
  // the real kernels are visible here.
  {
    auto s = slako::ExperimentSpec::from_string(good);
    slako::check_registered(s);  // spmv + dg_structured exist
    s.kernels[0].name = "spmw";
    bool threw_kernel = false;
    try {
      slako::check_registered(s);
    } catch (const std::runtime_error& e) {
      threw_kernel = std::string(e.what()).find("spmv") != std::string::npos;
    }
    assert(threw_kernel);
    s = slako::ExperimentSpec::from_string(good);
    s.matrices[0].source = "dg_structure";
    bool threw_source = false;
    try {
      slako::check_registered(s);
    } catch (const std::runtime_error& e) {
      threw_source = std::string(e.what()).find("dg_structured") != std::string::npos;
    }
    assert(threw_source);
  }

  // A constraint value may be a list: "any of these", on either side. Scalars keep
  // their meaning.
  {
    // 3 kernels x 3 formats; a kernel runs the formats it knows.
    const auto sweep_of = [](const std::string& constraints) {
      const auto s = slako::ExperimentSpec::from_string(R"(
schema: slako/experiment/v1
name: any
matrices: [{id: m, source: matrix_market, params: {path: a.mtx}}]
kernels: [a, b, c]
axes: {format: [csr, bsr, sell]}
constraints: )" + constraints + R"(
verify: {enabled: false}
)");
      std::vector<std::string> out;
      for (const auto& rs : slako::expand(s))
        out.push_back(rs.kernel + ":" + rs.config.at("format"));
      return out;
    };
    using V = std::vector<std::string>;
    // a scalar require, as before
    assert((sweep_of("[{when: {kernel: a}, require: {format: csr}}]") ==
            V{"a:csr", "b:csr", "b:bsr", "b:sell", "c:csr", "c:bsr", "c:sell"}));
    // a list on require: a is allowed csr or bsr
    assert((sweep_of("[{when: {kernel: a}, require: {format: [csr, bsr]}}]") ==
            V{"a:csr", "a:bsr", "b:csr", "b:bsr", "b:sell", "c:csr", "c:bsr", "c:sell"}));
    // a list on when: the constraint applies to b and to c
    assert((sweep_of("[{when: {kernel: [b, c]}, require: {format: sell}}]") ==
            V{"a:csr", "a:bsr", "a:sell", "b:sell", "c:sell"}));
    // the use that motivated it: sell only on the kernels that can run it
    assert((sweep_of("[{when: {format: sell}, require: {kernel: [b, c]}},"
                     " {when: {kernel: [b, c]}, require: {format: sell}}]") ==
            V{"a:csr", "a:bsr", "b:sell", "c:sell"}));
    // an empty list is a typo
    bool empty_list = false;
    try {
      sweep_of("[{when: {kernel: a}, require: {format: []}}]");
    } catch (...) {
      empty_list = true;
    }
    assert(empty_list);
  }

  std::cout << "expander: ok\n";
  return 0;
}