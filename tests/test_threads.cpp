// SPDX-License-Identifier: CeCILL-B
// The pieces of `slako_engine run --threads ...` that are not process handling.
#include <algorithm>
#include <cassert>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <slako/engine/ThreadSweep.hpp>

namespace {

bool rejects(const std::string& list, const std::string& must_mention = "") {
  try {
    slako::parse_thread_list(list);
  } catch (const std::exception& e) {
    return must_mention.empty() ||
           std::string(e.what()).find(must_mention) != std::string::npos;
  }
  return false;
}

}  // namespace

int main() {
  using V = std::vector<int>;

  // The list: in the order given, spaces tolerated.
  assert(slako::parse_thread_list("1,2,4,8") == (V{1, 2, 4, 8}));
  assert(slako::parse_thread_list("8,1,4") == (V{8, 1, 4}));  // the order is the user's
  assert(slako::parse_thread_list(" 2 , 16 ") == (V{2, 16}));
  assert(slako::parse_thread_list("1") == (V{1}));
  assert(slako::parse_thread_list("4096") == (V{4096}));
  // What is not a thread count, said clearly.
  assert(rejects("", "positive integers"));
  assert(rejects("1,,2"));
  assert(rejects("1,2,", "positive integers"));
  assert(rejects("two", "'two'"));
  assert(rejects("-1"));
  assert(rejects("1.5"));
  assert(rejects("0", "between 1 and 4096"));
  assert(rejects("4097", "between 1 and 4096"));
  assert(rejects("99999999999", "too large"));
  assert(rejects("2,4,2", "twice"));  // a repeat is --thread-rounds, not a repeated count

  // Passes: one keeps the order given.
  const V counts = {1, 2, 4, 8, 16};
  const auto one = slako::thread_passes(counts, 1);
  assert(one.size() == 1 && one[0] == counts);
  // Several: each pass visits every count once, in its own order, always the same.
  const auto several = slako::thread_passes(counts, 4);
  assert(several.size() == 4);
  for (const auto& pass : several) {
    V sorted = pass;
    std::sort(sorted.begin(), sorted.end());
    assert(sorted == counts);
  }
  assert(several == slako::thread_passes(counts, 4));
  bool any_differs = false, any_shuffled = false;
  for (std::size_t p = 1; p < several.size(); ++p)
    any_differs |= several[p] != several[0];
  for (const auto& pass : several) any_shuffled |= pass != counts;
  assert(any_differs &&
         any_shuffled);  // not the same order every time, not always ascending
  assert(slako::thread_passes(counts, 4, 7) != several);  // another seed
  bool bad_passes = false;
  try {
    slako::thread_passes(counts, 0);
  } catch (...) {
    bad_passes = true;
  }
  assert(bad_passes);

  // The environment: the thread count always, placement only if the user left it.
  auto env_of = [](int n, const std::map<std::string, std::string>& set) {
    std::map<std::string, std::string> out;
    for (const auto& kv : slako::thread_env(n, [&](const std::string& k) {
           const auto it = set.find(k);
           return it == set.end() ? std::string() : it->second;
         }))
      out[kv.first] = kv.second;
    return out;
  };
  const auto bare = env_of(4, {});
  assert(bare.size() == 3 && bare.at("OMP_NUM_THREADS") == "4" &&
         bare.at("OMP_PROC_BIND") == "spread" && bare.at("OMP_PLACES") == "threads");
  const auto bound = env_of(2, {{"OMP_PROC_BIND", "close"}});
  assert(bound.size() == 2 && bound.at("OMP_NUM_THREADS") == "2" &&
         bound.count("OMP_PROC_BIND") == 0 && bound.at("OMP_PLACES") == "threads");
  const auto both = env_of(8, {{"OMP_PROC_BIND", "false"}, {"OMP_PLACES", "cores"}});
  assert(both.size() == 1 &&
         both.at("OMP_NUM_THREADS") == "8");  // the user's choice wins

  std::cout << "threads: ok\n";
  return 0;
}
