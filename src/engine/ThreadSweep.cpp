// SPDX-License-Identifier: CeCILL-B
#include <slako/engine/ThreadSweep.hpp>

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>

#include <slako/engine/Expander.hpp>

namespace slako {

std::vector<int> parse_thread_list(const std::string& list) {
  std::vector<int> out;
  std::set<int> seen;
  std::size_t start = 0;
  while (true) {
    const auto comma = list.find(',', start);
    std::string token =
        list.substr(start, comma == std::string::npos ? comma : comma - start);
    // trim
    token.erase(0, token.find_first_not_of(" \t"));
    token.erase(token.find_last_not_of(" \t") + 1);

    if (token.empty() || !std::all_of(token.begin(), token.end(),
                                      [](unsigned char c) { return std::isdigit(c); }))
      throw std::runtime_error(
          "slako: --threads expects positive integers separated by "
          "commas (got '" +
          token + "' in '" + list + "')");
    if (token.size() > 5)
      throw std::runtime_error("slako: --threads count too large: '" + token + "'");
    const int n = std::stoi(token);
    if (n < 1 || n > 4096)
      throw std::runtime_error(
          "slako: --threads counts must be between 1 and 4096 (got " + token + ")");
    if (!seen.insert(n).second)
      throw std::runtime_error("slako: --threads lists " + token +
                               " twice (to repeat, use --thread-rounds)");
    out.push_back(n);

    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return out;
}

std::vector<std::vector<int>> thread_passes(const std::vector<int>& counts, int passes,
                                            unsigned long long seed) {
  if (passes < 1) throw std::runtime_error("slako: --thread-rounds must be >= 1");
  std::vector<std::vector<int>> out;
  for (int p = 0; p < passes; ++p) {
    if (passes == 1) {
      out.push_back(counts);
      continue;
    }
    const auto order = shuffled_indices(counts.size(), seed + 1000003ull * p);
    std::vector<int> pass;
    for (std::size_t i : order) pass.push_back(counts[i]);
    out.push_back(std::move(pass));
  }
  return out;
}

std::vector<std::pair<std::string, std::string>> thread_env(
    int threads, const std::function<std::string(const std::string&)>& lookup) {
  std::vector<std::pair<std::string, std::string>> env;
  env.emplace_back("OMP_NUM_THREADS", std::to_string(threads));
  if (lookup("OMP_PROC_BIND").empty()) env.emplace_back("OMP_PROC_BIND", "spread");
  if (lookup("OMP_PLACES").empty()) env.emplace_back("OMP_PLACES", "threads");
  return env;
}

}  // namespace slako
