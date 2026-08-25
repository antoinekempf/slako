// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <map>
#include <memory>
#include <string>

#include <Kokkos_Core.hpp>

#include <slako/core/Registry.hpp>
#include <slako/core/Result.hpp>
#include <slako/core/Types.hpp>
#include <slako/io/MatrixBundle.hpp>

namespace slako {

// Point du sweep entièrement résolu : ce que le runner passe à un noyau.
struct RunContext {
  const MatrixBundle* matrix = nullptr;
  Format   format = Format::Csr;
  int      block_size = 1;
  Arith    arith = Arith::Fp64;
  Reorder  reorder = Reorder::Natural;
  SpmvAlgo algo = SpmvAlgo::Default;

  // Fixée et reportée dans l'enregistrement : un benchmark dont le vecteur
  // d'entrée change d'une exécution à l'autre n'est pas un benchmark.
  std::uint64_t seed = 20260825;

  std::map<std::string, std::string> options;
};

using result_view_t = Kokkos::View<scalar_t*, Kokkos::DefaultExecutionSpace>;

// La seule interface qu'un contributeur implémente.
//
// Contrat, et raison d'être de chaque méthode séparément :
//   setup()   non chronométré par contrat, mais mesuré et reporté. Conversion,
//             création du handle, allocation, premier accès. Une fois par
//             configuration.
//   warmup()  vaut run() par défaut. À redéfinir seulement si le premier appel
//             doit être exclu pour une autre raison (sonde d'autotuner, JIT).
//   run()     exactement une invocation. Aucun fence à l'intérieur : c'est le
//             runner qui fence, pour que ce coût soit compté à l'identique
//             pour tous les noyaux.
//   cost()    flops et octets analytiques, pour que les débits dérivés soient
//             calculés une seule fois par le framework et non ad hoc.
//   result()  sortie device, utilisée par le runner pour construire la
//             référence et comparer. Vide si le noyau n'a pas de sortie
//             vectorielle.
class Kernel {
 public:
  virtual ~Kernel() = default;

  virtual std::string name() const = 0;
  virtual void setup(const RunContext&) = 0;
  virtual void warmup() { run(); }
  virtual void run() = 0;
  virtual Cost cost() const = 0;
  virtual result_view_t result() const { return {}; }

  virtual std::map<std::string, std::string> metadata() const { return {}; }
};

using KernelRegistry = Registry<Kernel>;

// Écart relatif en norme 2, calculé sur device avec KokkosBlas. Aucune copie
// hôte : la vérification reste assez peu coûteuse pour tourner sur chaque
// point plutôt que d'être désactivée « pour la performance ».
Verification compare(const result_view_t& got, const result_view_t& reference);

}  // namespace slako