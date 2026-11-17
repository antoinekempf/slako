// SPDX-License-Identifier: CeCILL-B
// The order points run in and how many times: measure.order and measure.rounds.
// A sweep in axis order lines any drift of the machine up with the last axis; a
// shuffled one, repeated in rounds, does not.
#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Runner.hpp>

namespace {

std::vector<slako::RunRecord> run_sweep(const slako::ExperimentSpec& spec) {
  std::vector<slako::RunRecord> out;
  slako::Runner runner(spec, [&](const slako::RunRecord& r) { out.push_back(r); });
  runner.on_begin = nullptr;
  runner.run(slako::expand(spec));
  return out;
}

std::vector<std::string> ids(const std::vector<slako::RunRecord>& recs, int round = -1) {
  std::vector<std::string> v;
  for (const auto& r : recs)
    if (round < 0 || r.round == round) v.push_back(r.run_id);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  {
    // The generator.
    const auto a = slako::shuffled_indices(50, 1);
    const auto b = slako::shuffled_indices(50, 1);
    const auto c = slako::shuffled_indices(50, 2);
    assert(a == b && a != c);
    std::vector<std::size_t> sorted = a;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t i = 0; i < 50; ++i) assert(sorted[i] == i);  // a permutation
    assert(slako::shuffled_indices(0, 1).empty());
    assert(slako::shuffled_indices(1, 1) == std::vector<std::size_t>{0});
    // Pinned: it must not depend on the standard library (only the raw output of
    // std::mt19937_64 is used). If this fails, a shuffled sweep is no longer the
    // same order on another machine.
    const std::vector<std::size_t> expect = {4, 6, 3, 5, 1, 7, 2, 0};
    const std::vector<std::size_t> expect_default = {3, 2, 4, 5, 6, 1, 7, 0};
    assert((slako::shuffled_indices(8, 20260825) == expect_default));
    assert((slako::shuffled_indices(8, 1) == expect));

    // Two matrices, eight points each.
    const char* p1 = "tiny_order_a.mtx";
    const char* p2 = "tiny_order_b.mtx";
    for (const char* p : {p1, p2}) {
      std::ofstream f(p);
      f << "%%MatrixMarket matrix coordinate real general\n16 16 16\n";
      for (int i = 1; i <= 16; ++i) f << i << ' ' << i << " 1.0\n";
    }
    auto yaml = [&](const std::string& measure) {
      return std::string(R"(
schema: slako/experiment/v1
name: t
matrices:
  - {id: a, source: matrix_market, params: {path: )") +
             p1 + R"(}}
  - {id: b, source: matrix_market, params: {path: )" +
             p2 + R"(}}
kernels: [spmv]
axes: {arith: [fp64, fp32], index_type: [int32, int64], num_vectors: [1, 2]}
measure: {warmup: 0, repetitions: 1, )" +
             measure + R"(}
verify: {enabled: true, reference: {arith: fp64, index_type: int32, num_vectors: 1}}
)";
    };
    auto load = [&](const std::string& measure) {
      auto spec = slako::ExperimentSpec::from_string(yaml(measure));
      spec.validate();
      return spec;
    };

    // sequential: exactly the order of the axes, as before.
    const auto seq_spec = load("order: sequential");
    const auto expanded = slako::expand(seq_spec);
    assert(expanded.size() == 16);
    const auto seq = run_sweep(seq_spec);
    assert(seq.size() == 16);
    for (std::size_t i = 0; i < 16; ++i)
      assert(seq[i].run_id == expanded[i].run_id(seq_spec.name));

    // shuffled (the default): the same points, another order, the same every time.
    const auto shuf_spec = load("order: shuffled");
    const auto default_spec = load("warmup: 0");
    assert(default_spec.measure.order == "shuffled" && default_spec.measure.rounds == 1);
    const auto s1 = run_sweep(shuf_spec);
    const auto s2 = run_sweep(shuf_spec);
    assert(ids(s1) == ids(s2));
    assert(ids(s1) != ids(seq));
    auto sorted_ids = [](std::vector<std::string> v) {
      std::sort(v.begin(), v.end());
      return v;
    };
    assert(sorted_ids(ids(s1)) == sorted_ids(ids(seq)));
    // another seed, another order
    assert(ids(run_sweep(load("order_seed: 7"))) != ids(s1));
    // Matrices stay grouped: all of `a` first, then all of `b`.
    for (std::size_t i = 0; i < 16; ++i) assert(s1[i].matrix_id == (i < 8 ? "a" : "b"));
    // Whatever the order, every point is verified against its matrix's reference.
    for (const auto& r : s1)
      assert(r.ok && r.verification.performed && r.verification.passed);

    // rounds: the whole sweep again, each time in its own order.
    const auto rounds = run_sweep(load("order: shuffled, rounds: 3"));
    assert(rounds.size() == 48);
    std::map<std::string, std::vector<int>> seen;
    for (const auto& r : rounds) seen[r.run_id].push_back(r.round);
    assert(seen.size() == 16);
    for (auto& kv : seen) {
      std::sort(kv.second.begin(), kv.second.end());
      assert((kv.second == std::vector<int>{0, 1, 2}));  // once per round
    }
    // rounds come one after the other, and differ in order
    for (std::size_t i = 1; i < rounds.size(); ++i)
      assert(rounds[i].round >= rounds[i - 1].round);
    assert(ids(rounds, 0) != ids(rounds, 1) || ids(rounds, 1) != ids(rounds, 2));
    for (const auto& r : rounds) assert(r.ok && r.verification.passed);

    // Every record is on the timeline of the run.
    double previous = -1.0;
    for (const auto& r : rounds) {
      assert(r.timestamp_utc.size() == 20 && r.timestamp_utc.back() == 'Z');
      assert(r.sweep_elapsed_s >= previous);
      previous = r.sweep_elapsed_s;
    }
    assert(previous > 0.0);

    // Bad values are typos, rejected before anything runs.
    for (const char* bad : {"order: random", "rounds: 0", "rounds: -2"}) {
      bool threw = false;
      try {
        load(bad);
      } catch (...) {
        threw = true;
      }
      assert(threw);
    }
  }
  slako::clear_matrix_cache();
  std::cout << "sweep_order: ok\n";
  return 0;
}
