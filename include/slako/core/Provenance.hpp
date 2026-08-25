// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <map>
#include <ostream>
#include <string>

namespace slako {

// Tout ce qu'il faut à quelqu'un d'autre pour reproduire un enregistrement.
// C'est la différence entre « un chiffre posté dans une issue » et « un chiffre
// sur lequel un développeur Kokkos peut agir ».
//
// Capturée une fois par processus et intégrée à CHAQUE ligne de sortie, pas en
// en-tête : un fichier de résultats doit survivre à un `cat` avec celui d'une
// autre machine.
struct Provenance {
  std::string slako_version, git_sha, build_type;
  std::string cxx_compiler, cxx_flags;
  std::string kokkos_version, kokkos_kernels_version;
  std::string exec_space, cpu_model, hostname, timestamp_utc;
  int    concurrency = 0;      // threads vus par Kokkos
  double llc_bytes = 0;        // 0 si indéterminable
  double flush_bytes = 0;

  static const Provenance& capture();
  std::map<std::string, std::string> as_map() const;
};

void print_provenance(std::ostream&, const Provenance&);

}  // namespace slako