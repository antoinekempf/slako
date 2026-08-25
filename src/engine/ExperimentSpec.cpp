// SPDX-License-Identifier: BSD-3-Clause
#include <slako/engine/ExperimentSpec.hpp>

#include <algorithm>
#include <set>
#include <stdexcept>

#include <slako/core/Types.hpp>
#include <slako/engine/Expander.hpp>

namespace slako {
namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error("slako: expérience invalide : " + msg);
}

std::string join(const std::vector<std::string>& v) {
  std::string s;
  for (const auto& x : v) s += (s.empty() ? "" : ", ") + x;
  return s;
}

bool axis_value_ok(const std::string& axis, const std::string& value) {
  if (axis == "block_size") {
    if (value.empty()) return false;
    return std::all_of(value.begin(), value.end(),
                       [](unsigned char c) { return std::isdigit(c); }) && value != "0";
  }
  const auto accepted = accepted_values(axis);
  return std::find(accepted.begin(), accepted.end(), value) != accepted.end();
}

}  // namespace

void ExperimentSpec::validate() const {
  if (schema != "slako/experiment/v1") fail("schéma inconnu : " + schema);
  if (name.empty()) fail("champ 'name' vide");
  if (matrices.empty()) fail("aucune matrice");
  if (kernels.empty()) fail("aucun noyau");

  std::set<std::string> seen;
  for (const auto& m : matrices) {
    if (m.id.empty()) fail("une matrice sans 'id'");
    if (!seen.insert(m.id).second) fail("identifiant de matrice dupliqué : " + m.id);
    if (m.source.empty()) fail("matrice '" + m.id + "' sans 'source'");
  }

  static const std::set<std::string> known_axes{"format", "block_size", "arith",
                                                "reorder", "spmv_algorithm"};
  for (const auto& axis : axes) {
    if (!known_axes.count(axis.first))
      fail("axe inconnu '" + axis.first + "' (connus : format, block_size, arith, "
           "reorder, spmv_algorithm)");
    if (axis.second.empty()) fail("axe '" + axis.first + "' sans valeur");
    for (const auto& v : axis.second)
      if (!axis_value_ok(axis.first, v)) {
        const auto acc = accepted_values(axis.first);
        fail("valeur '" + v + "' invalide pour l'axe '" + axis.first + "'" +
             (acc.empty() ? "" : " (acceptées : " + join(acc) + ")"));
      }
  }

  if (measure.repetitions <= 0) fail("measure.repetitions doit être > 0");
  if (measure.warmup < 0) fail("measure.warmup doit être >= 0");
  if (measure.statistic != "median" && measure.statistic != "min")
    fail("measure.statistic doit valoir 'median' ou 'min'");

  if (!verify.enabled) return;
  if (verify.reference.empty()) fail("verify.enabled sans verify.reference");

  const auto refs = reference_indices(*this, expand(*this));
  for (const auto& kv : refs)
    if (kv.second < 0)
      fail("la configuration de référence n'appartient pas au sweep pour la matrice '" +
           kv.first + "' (élaguée par une contrainte, ou valeur absente d'un axe)");
}

}  // namespace slako