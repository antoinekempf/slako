// SPDX-License-Identifier: BSD-3-Clause
#include <iostream>
#include <string>

#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: slako_engine <expand|validate> <experiment.yaml>\n";
    return 2;
  }
  const std::string cmd = argv[1];

  try {
    const auto spec = slako::ExperimentSpec::from_file(argv[2]);
    spec.validate();

    if (cmd == "validate") {
      std::cout << spec.name << " : ok, " << slako::expand(spec).size() << " points\n";
      return 0;
    }
    if (cmd == "expand") {
      for (const auto& rs : slako::expand(spec))
        std::cout << rs.run_id(spec.name) << "  " << rs.describe() << '\n';
      return 0;
    }
  } catch (const std::exception& e) {
    std::cerr << "slako: erreur : " << e.what() << '\n';
    return 1;
  }
  std::cerr << "commande inconnue : " << cmd << '\n';
  return 2;
}