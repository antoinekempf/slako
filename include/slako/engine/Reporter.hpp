// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <memory>
#include <ostream>

#include <slako/core/Result.hpp>

namespace slako {

// Métriques dérivées, calculées en un seul endroit pour que tous les
// consommateurs du jeu de données s'accordent sur ce que « GB/s » veut dire :
//
//   time_s   = statistique(échantillons)      médiane par défaut
//   gflops   = cost.flops   / time / 1e9      flops utiles, comparable entre formats
//   gbps_min = cost.bytes_min / time / 1e9    réutilisation parfaite de x
//   gbps_max = cost.bytes_max / time / 1e9    aucune réutilisation de x
//   rel_mad  = mad / médiane                  stabilité, pas une barre d'erreur
//
// Les deux bornes de bande passante sont toujours émises. N'en publier qu'une
// invite à choisir après coup celle qui flatte.
struct DerivedMetrics {
  double time_s = 0, gflops = 0, gbps_min = 0, gbps_max = 0, rel_mad = 0;
  static DerivedMetrics from(const RunRecord&, const std::string& statistic);
};

class Reporter {
 public:
  virtual ~Reporter() = default;
  virtual void write(const RunRecord&) = 0;
  virtual void finish() {}
};

std::unique_ptr<Reporter> make_console_reporter(std::ostream&);

// JSON Lines est l'artefact archivé de référence : un enregistrement complet
// par ligne, provenance incluse, ajout en fin de fichier, concaténable entre
// machines avec cat, lisible par pandas en un appel.
std::unique_ptr<Reporter> make_jsonl_reporter(const std::string& path);

}  // namespace slako