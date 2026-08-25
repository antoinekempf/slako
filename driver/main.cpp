// SPDX-License-Identifier: BSD-3-Clause
#include <iostream>
#include <string>

#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Reporter.hpp>
#include <slako/engine/Runner.hpp>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: slako_engine <run|expand|validate> <experiment.yaml>\n";
    return 2;
  }
  const std::string cmd = argv[1];
  Kokkos::ScopeGuard guard(argc, argv);
  int rc = 2;

  try {
    const auto spec = slako::ExperimentSpec::from_file(argv[2]);
    spec.validate();
    const auto sweep = slako::expand(spec);

    if (cmd == "validate") {
      std::cout << spec.name << " : ok, " << sweep.size() << " points\n";
      rc = 0;
    } else if (cmd == "expand") {
      for (const auto& rs : sweep)
        std::cout << rs.run_id(spec.name) << "  " << rs.describe() << '\n';
      rc = 0;
    } else if (cmd == "run") {
      std::cerr << "[slako] " << spec.name << " : " << sweep.size() << " points\n";
      auto console = slako::make_console_reporter(std::cout);
      slako::Runner runner(spec, [&](const slako::RunRecord& r) { console->write(r); });
      runner.run(sweep);
      console->finish();
      rc = 0;
    } else {
      std::cerr << "commande inconnue : " << cmd << '\n';
    }
  } catch (const std::exception& e) {
    std::cerr << "slako: erreur : " << e.what() << '\n';
    rc = 1;
  }

  // Tout ce qui détient une View doit mourir avant que le ScopeGuard ne
  // finalise Kokkos.
  slako::clear_matrix_cache();
  slako::clear_flush_buffer();
  return rc;
}