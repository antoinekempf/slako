// SPDX-License-Identifier: BSD-3-Clause
#pragma once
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

std::map<std::string, int> reference_indices(const ExperimentSpec&,
                                             const std::vector<RunSpec>&);

}  // namespace slako