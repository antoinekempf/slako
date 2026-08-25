// SPDX-License-Identifier: BSD-3-Clause
//
// slako_engine -- pilote d'expériences.
//
//   slako_engine env                                 provenance de l'environnement
//   slako_engine validate experiments/v0_spmv.yaml   vérifie le fichier
//   slako_engine expand   experiments/v0_spmv.yaml   affiche le sweep, n'alloue rien
//   slako_engine run      experiments/v0_spmv.yaml   mesure, écrit le JSONL
//
// `expand` existe pour qu'un sweep puisse être inspecté avant d'être soumis
// sur une machine partagée : il imprime exactement les points qui tourneront.

#include <filesystem>
#include <iostream>
#include <string>

#include <Kokkos_Core.hpp>

#include <slako/core/Provenance.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/engine/Reporter.hpp>
#include <slako/engine/Runner.hpp>

namespace {
int usage() {
  std::cerr << "usage: slako_engine <env|validate|expand|run> [experiment.yaml]\n";
  return 2;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  const std::string cmd = argv[1];

  Kokkos::ScopeGuard guard(argc, argv);
  int rc = 2;

  try {
    // env ne lit aucun YAML : c'est le moyen de vérifier l'environnement avant
    // de soumettre un sweep, et de coller la provenance dans une issue sans
    // avoir à lancer de mesure. Traité avant tout parsing, donc.
    if (cmd == "env") {
      slako::print_provenance(std::cout, slako::Provenance::capture());
      rc = 0;
    } else if (argc < 3) {
      rc = usage();
    } else {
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
        std::filesystem::create_directories(spec.output_dir);
        const std::string out = spec.output_dir + "/" + spec.name + ".jsonl";
        std::cerr << "[slako] " << spec.name << " : " << sweep.size()
                  << " points -> " << out << '\n';

        auto jsonl = slako::make_jsonl_reporter(out);
        auto console = slako::make_console_reporter(std::cout);
        slako::Runner runner(spec, [&](const slako::RunRecord& r) {
          jsonl->write(r);
          console->write(r);
        });
        runner.run(sweep);
        jsonl->finish();
        console->finish();
        rc = 0;
      } else {
        std::cerr << "commande inconnue : " << cmd << '\n';
        rc = usage();
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "slako: erreur : " << e.what() << '\n';
    rc = 1;
  }

  // Un seul point de sortie : tout ce qui détient une View doit mourir avant
  // que le ScopeGuard ne finalise Kokkos, y compris sur le chemin d'exception.
  // Un `return` prématuré dans une branche contournerait ce nettoyage.
  slako::clear_matrix_cache();
  slako::clear_flush_buffer();
  return rc;
}