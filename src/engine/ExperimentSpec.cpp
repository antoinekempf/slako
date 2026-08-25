// SPDX-License-Identifier: BSD-3-Clause
#include <slako/engine/ExperimentSpec.hpp>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <fstream>
#include <sstream>

#include <slako/core/Types.hpp>
#include <slako/engine/Expander.hpp>

#include <yaml-cpp/yaml.h>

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

std::string scalar(const YAML::Node& n, const std::string& where) {
  if (!n || !n.IsScalar()) fail("valeur scalaire attendue en " + where);
  return n.as<std::string>();
}

std::map<std::string, std::string> string_map(const YAML::Node& n,
                                              const std::string& where) {
  std::map<std::string, std::string> m;
  if (!n) return m;
  if (!n.IsMap()) fail("table attendue en " + where);
  for (const auto& kv : n) m[kv.first.as<std::string>()] = scalar(kv.second, where);
  return m;
}

}  // namespace

ExperimentSpec ExperimentSpec::from_string(const std::string& text) {
  YAML::Node root;
  try {
    root = YAML::Load(text);
  } catch (const YAML::Exception& e) {
    fail(std::string("YAML mal formé : ") + e.what());
  }

  ExperimentSpec s;
  if (root["schema"]) s.schema = scalar(root["schema"], "schema");
  if (root["name"]) s.name = scalar(root["name"], "name");
  if (root["description"]) s.description = scalar(root["description"], "description");

  for (const auto& m : root["matrices"]) {
    MatrixEntry e;
    e.id     = scalar(m["id"], "matrices[].id");
    e.source = scalar(m["source"], "matrices[].source");
    e.params = string_map(m["params"], "matrices[].params");
    e.tags   = string_map(m["tags"], "matrices[].tags");
    s.matrices.push_back(std::move(e));
  }

  for (const auto& k : root["kernels"]) s.kernels.push_back(k.as<std::string>());

  for (const auto& axis : root["axes"]) {
    const auto name = axis.first.as<std::string>();
    if (!axis.second.IsSequence()) fail("l'axe '" + name + "' doit être une liste");
    for (const auto& v : axis.second) s.axes[name].push_back(scalar(v, "axes." + name));
  }

  for (const auto& c : root["constraints"]) {
    Constraint con;
    con.when    = string_map(c["when"], "constraints[].when");
    con.require = string_map(c["require"], "constraints[].require");
    if (con.when.empty() || con.require.empty())
      fail("une contrainte exige à la fois 'when' et 'require'");
    s.constraints.push_back(std::move(con));
  }

  if (const auto m = root["measure"]) {
    if (m["warmup"])      s.measure.warmup      = m["warmup"].as<int>();
    if (m["repetitions"]) s.measure.repetitions = m["repetitions"].as<int>();
    if (m["min_time_s"])  s.measure.min_time_s  = m["min_time_s"].as<double>();
    if (m["timeout_s"])   s.measure.timeout_s   = m["timeout_s"].as<double>();
    if (m["statistic"])   s.measure.statistic   = scalar(m["statistic"], "measure.statistic");
    if (m["flush_cache"]) s.measure.flush_cache = m["flush_cache"].as<bool>();
  }

  if (const auto v = root["verify"]) {
    if (v["enabled"])       s.verify.enabled       = v["enabled"].as<bool>();
    if (v["rel_2norm_tol"]) s.verify.rel_2norm_tol = v["rel_2norm_tol"].as<double>();
    s.verify.reference = string_map(v["reference"], "verify.reference");
  }

  if (const auto o = root["output"])
    if (o["dir"]) s.output_dir = scalar(o["dir"], "output.dir");

  return s;
}

ExperimentSpec ExperimentSpec::from_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) fail("impossible d'ouvrir " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return from_string(ss.str());
}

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