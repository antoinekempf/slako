// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <slako/engine/ExperimentSpec.hpp>

namespace slako {

struct RunSpec {
  std::string matrix_id;
  std::string kernel;
  std::map<std::string, std::string> config;

  std::string run_id(const std::string& experiment_name) const;
  std::string describe() const;
};

std::vector<RunSpec> expand(const ExperimentSpec&);

// A permutation of 0..n-1: Fisher-Yates over the raw output of a std::mt19937_64
// seeded with `seed`. The standard fully specifies that engine's output, unlike
// std::shuffle and std::uniform_int_distribution, so the same seed gives the same
// order on every platform and standard library.
std::vector<std::size_t> shuffled_indices(std::size_t n, std::uint64_t seed);

std::map<std::string, int> reference_indices(const ExperimentSpec&,
                                             const std::vector<RunSpec>&);

}  // namespace slako