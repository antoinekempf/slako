// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <functional>
#include <vector>

#include <slako/core/Result.hpp>
#include <slako/engine/Expander.hpp>
#include <slako/engine/ExperimentSpec.hpp>
#include <slako/kernels/Kernel.hpp>

namespace slako {

// Exécute un sweep étendu. Pour chaque point :
//
//   1. résolution  registre du noyau, matrice depuis le cache
//   2. setup       non chronométré par contrat, mesuré, reporté
//   3. warmup      measure.warmup invocations, jetées
//   4. mesure      répéter jusqu'à satisfaire repetitions ET min_time_s ;
//                  fence après chaque invocation ; un échantillon par répétition
//   5. vérif       contre le point de référence de cette matrice
//   6. émission    un RunRecord, transmis immédiatement
//
// Les enregistrements sont transmis au fil de l'eau plutôt qu'accumulés : un
// sweep tué par une limite de temps laisse tout ce qui est déjà terminé. Un
// point qui lève est capté, enregistré avec ok=false et son message, et le
// sweep continue -- une combinaison non supportée ne doit pas coûter une heure
// de file d'attente.
class Runner {
 public:
  Runner(const ExperimentSpec&, std::function<void(const RunRecord&)> sink);

  void run(const std::vector<RunSpec>&);

  std::function<void(std::size_t idx, std::size_t total, const RunSpec&)> on_begin;

 private:
  RunRecord execute_one(const RunSpec&, const result_view_t& reference);

  const ExperimentSpec& spec_;
  std::function<void(const RunRecord&)> sink_;
};

// Traduit un RunSpec (chaînes) en RunContext (enums). Isolé du runner pour
// être testable, et parce que c'est ici que les valeurs YAML deviennent des
// types -- avec un message clair si une valeur n'a pas de correspondance.
RunContext build_context(const ExperimentSpec&, const RunSpec&);

// Libère le buffer de vidage de cache. À appeler avant Kokkos::finalize, comme
// clear_matrix_cache : c'est un static détenant une View, donc détruit trop
// tard s'il est laissé au nettoyage de fin de processus.
void clear_flush_buffer();

// Taille du buffer de vidage de cache, reportée dans la provenance : un flush
// plus petit que le LLC donne l'illusion d'avoir purgé.
std::size_t flush_buffer_bytes();

}  // namespace slako