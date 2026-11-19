// SPDX-License-Identifier: CeCILL-B
#include <slako/engine/ExperimentSpec.hpp>

#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <slako/core/Types.hpp>
#include <slako/engine/Expander.hpp>

#include <yaml-cpp/yaml.h>

namespace slako {
namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw std::runtime_error("slako: invalid experiment: " + msg);
}

std::string join(const std::vector<std::string>& v) {
  std::string s;
  for (const auto& x : v) s += (s.empty() ? "" : ", ") + x;
  return s;
}

bool axis_value_ok(const std::string& axis, const std::string& value) {
  if (axis == "block_size" || axis == "num_vectors" || axis == "sell_c" ||
      axis == "sell_sigma") {
    if (value.empty()) return false;
    return std::all_of(value.begin(), value.end(),
                       [](unsigned char c) { return std::isdigit(c); }) &&
           value != "0";
  }
  const auto accepted = accepted_values(axis);
  return std::find(accepted.begin(), accepted.end(), value) != accepted.end();
}

std::string scalar(const YAML::Node& n, const std::string& where) {
  if (!n || !n.IsScalar()) fail("expected a scalar at " + where);
  return n.as<std::string>();
}

// A key the parser does not know is a typo, not an extension: ignoring it would
// run a different experiment from the one written (`repetitons: 300` silently
// measuring with the default), which is the same failure the axis table below
// guards against.
void only_keys(const YAML::Node& n, const std::set<std::string>& allowed,
               const std::string& where) {
  if (!n || n.IsNull()) return;
  if (!n.IsMap()) fail("expected a map at " + where);
  for (const auto& kv : n) {
    const auto key = kv.first.as<std::string>();
    if (!allowed.count(key)) {
      std::string known;
      for (const auto& a : allowed) known += (known.empty() ? "" : ", ") + a;
      fail("unknown key '" + key + "' in " + where + " (known: " + known + ")");
    }
  }
}

std::map<std::string, std::string> string_map(const YAML::Node& n,
                                              const std::string& where) {
  std::map<std::string, std::string> m;
  if (!n) return m;
  if (!n.IsMap()) fail("expected a map at " + where);
  for (const auto& kv : n) m[kv.first.as<std::string>()] = scalar(kv.second, where);
  return m;
}

// A constraint's map: each value is a scalar (the one accepted value) or a list
// of scalars (any of them).
std::map<std::string, std::vector<std::string>> constraint_map(const YAML::Node& n,
                                                               const std::string& where) {
  std::map<std::string, std::vector<std::string>> m;
  if (!n) return m;
  if (!n.IsMap()) fail("expected a map at " + where);
  for (const auto& kv : n) {
    const auto key = kv.first.as<std::string>();
    auto& values = m[key];
    if (kv.second.IsSequence()) {
      for (const auto& v : kv.second) values.push_back(scalar(v, where + "." + key));
      if (values.empty()) fail(where + "." + key + " is an empty list");
    } else {
      values.push_back(scalar(kv.second, where + "." + key));
    }
  }
  return m;
}

}  // namespace

ExperimentSpec ExperimentSpec::from_string(const std::string& text) {
  YAML::Node root;
  try {
    root = YAML::Load(text);
  } catch (const YAML::Exception& e) {
    // yaml-cpp reports line and column; propagate its message verbatim rather
    // than replacing it with a generic one.
    fail(std::string("malformed YAML: ") + e.what());
  }

  only_keys(root,
            {"schema", "name", "description", "matrices", "kernels", "axes",
             "constraints", "measure", "verify", "output"},
            "the experiment");

  ExperimentSpec s;
  if (root["schema"]) s.schema = scalar(root["schema"], "schema");
  if (root["name"]) s.name = scalar(root["name"], "name");
  if (root["description"]) s.description = scalar(root["description"], "description");

  for (const auto& m : root["matrices"]) {
    only_keys(m, {"id", "source", "params", "tags"}, "matrices[]");
    MatrixEntry e;
    e.id = scalar(m["id"], "matrices[].id");
    e.source = scalar(m["source"], "matrices[].source");
    e.params = string_map(m["params"], "matrices[].params");
    e.tags = string_map(m["tags"], "matrices[].tags");
    s.matrices.push_back(std::move(e));
  }

  for (const auto& k : root["kernels"]) {
    KernelEntry e;
    if (k.IsScalar()) {
      e.name = k.as<std::string>();
    } else if (k.IsMap()) {
      only_keys(k, {"name", "params"}, "kernels[]");
      e.name = scalar(k["name"], "kernels[].name");
      e.params = string_map(k["params"], "kernels[].params");
    } else {
      fail("kernels[] entries must be a scalar name or a map with 'name'");
    }
    s.kernels.push_back(std::move(e));
  }

  // Axis values are read as strings, never as integers: the string that goes
  // into the run_id is then exactly the one that comes back out in the record,
  // without which a result becomes unreplayable. Intended corollary:
  // `block_size: [4]` and `["4"]` are equivalent on the YAML side.
  for (const auto& axis : root["axes"]) {
    const auto name = axis.first.as<std::string>();
    if (!axis.second.IsSequence()) fail("axis '" + name + "' must be a list");
    for (const auto& v : axis.second) s.axes[name].push_back(scalar(v, "axes." + name));
  }

  for (const auto& c : root["constraints"]) {
    only_keys(c, {"when", "require"}, "constraints[]");
    Constraint con;
    con.when = constraint_map(c["when"], "constraints[].when");
    con.require = constraint_map(c["require"], "constraints[].require");
    if (con.when.empty() || con.require.empty())
      fail("a constraint requires both 'when' and 'require'");
    s.constraints.push_back(std::move(con));
  }

  if (const auto m = root["measure"]) {
    only_keys(m,
              {"warmup", "repetitions", "min_time_s", "timeout_s", "statistic",
               "flush_cache", "order", "order_seed", "rounds", "bandwidth",
               "bandwidth_array_mib", "target_ci", "max_repetitions", "batch"},
              "measure");
    if (m["warmup"]) s.measure.warmup = m["warmup"].as<int>();
    if (m["repetitions"]) s.measure.repetitions = m["repetitions"].as<int>();
    if (m["min_time_s"]) s.measure.min_time_s = m["min_time_s"].as<double>();
    if (m["timeout_s"]) s.measure.timeout_s = m["timeout_s"].as<double>();
    if (m["statistic"]) s.measure.statistic = scalar(m["statistic"], "measure.statistic");
    if (m["flush_cache"]) s.measure.flush_cache = m["flush_cache"].as<bool>();
    if (m["order"]) s.measure.order = scalar(m["order"], "measure.order");
    if (m["order_seed"]) s.measure.order_seed = m["order_seed"].as<std::uint64_t>();
    if (m["rounds"]) s.measure.rounds = m["rounds"].as<int>();
    if (m["batch"]) {
      const std::string v = scalar(m["batch"], "measure.batch");
      if (v == "auto") {
        s.measure.batch = 0;
      } else {
        try {
          s.measure.batch = std::stoi(v);
        } catch (...) {
          fail("measure.batch must be a positive integer or 'auto' (got '" + v + "')");
        }
      }
    }
    if (m["target_ci"]) s.measure.target_ci = m["target_ci"].as<double>();
    if (m["max_repetitions"]) s.measure.max_repetitions = m["max_repetitions"].as<int>();
    if (m["bandwidth"]) s.measure.bandwidth = m["bandwidth"].as<bool>();
    if (m["bandwidth_array_mib"])
      s.measure.bandwidth_array_mib = m["bandwidth_array_mib"].as<int>();
  }

  if (const auto v = root["verify"]) {
    only_keys(v, {"enabled", "reference", "rel_2norm_tol", "rel_2norm_tol_fp32"},
              "verify");
    if (v["enabled"]) s.verify.enabled = v["enabled"].as<bool>();
    if (v["rel_2norm_tol"]) s.verify.rel_2norm_tol = v["rel_2norm_tol"].as<double>();
    if (v["rel_2norm_tol_fp32"])
      s.verify.rel_2norm_tol_fp32 = v["rel_2norm_tol_fp32"].as<double>();
    s.verify.reference = string_map(v["reference"], "verify.reference");
  }

  if (const auto o = root["output"]) {
    only_keys(o, {"dir"}, "output");
    if (o["dir"]) s.output_dir = scalar(o["dir"], "output.dir");
  }

  return s;
}

ExperimentSpec ExperimentSpec::from_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) fail("cannot open " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return from_string(ss.str());
}

void ExperimentSpec::validate() const {
  if (schema != "slako/experiment/v1") fail("unknown schema: " + schema);
  if (name.empty()) fail("empty 'name' field");
  if (matrices.empty()) fail("no matrices");
  if (kernels.empty()) fail("no kernels");

  std::set<std::string> seen;
  for (const auto& m : matrices) {
    if (m.id.empty()) fail("a matrix entry has no 'id'");
    // Duplicate ids would break the runner's matrix-major grouping and the
    // construction of the reference point.
    if (!seen.insert(m.id).second) fail("duplicate matrix id: " + m.id);
    if (m.source.empty()) fail("matrix '" + m.id + "' has no 'source'");
  }

  std::set<std::string> seen_kernels;
  for (const auto& k : kernels) {
    if (k.name.empty()) fail("a kernel entry has no 'name'");
    // Duplicate names would make build_context()'s lookup ambiguous about
    // which entry's params apply.
    if (!seen_kernels.insert(k.name).second) fail("duplicate kernel name: " + k.name);
  }

  // An axis missing from this table is a typo, not an extension: accepting it
  // silently would produce a truncated sweep that nobody notices.
  static const std::set<std::string> known_axes{
      "format",   "block_size", "sell_c",        "sell_sigma",
      "arith",    "index_type", "num_vectors",   "vector_layout",
      "schedule", "reorder",    "spmv_algorithm"};
  for (const auto& axis : axes) {
    if (!known_axes.count(axis.first))
      fail("unknown axis '" + axis.first +
           "' (known: format, block_size, sell_c, sell_sigma, arith, index_type, "
           "num_vectors, vector_layout, schedule, reorder, spmv_algorithm)");
    if (axis.second.empty()) fail("axis '" + axis.first + "' has no values");
    for (const auto& v : axis.second)
      if (!axis_value_ok(axis.first, v)) {
        const auto acc = accepted_values(axis.first);
        fail("invalid value '" + v + "' for axis '" + axis.first + "'" +
             (acc.empty() ? "" : " (accepted: " + join(acc) + ")"));
      }
  }

  if (measure.repetitions <= 0) fail("measure.repetitions must be > 0");
  if (measure.warmup < 0) fail("measure.warmup must be >= 0");
  if (measure.order != "sequential" && measure.order != "shuffled")
    fail("measure.order must be 'sequential' or 'shuffled'");
  if (measure.rounds < 1) fail("measure.rounds must be >= 1");
  if (measure.batch < 0) fail("measure.batch must be a positive integer or 'auto'");
  if (measure.batch != 1 && measure.flush_cache)
    fail(
        "measure.batch cannot be combined with measure.flush_cache (it acts between "
        "runs)");
  if (!(measure.target_ci >= 0.0 && measure.target_ci < 1.0))
    fail("measure.target_ci must be in [0, 1) (0 turns it off)");
  if (measure.target_ci > 0.0 && measure.max_repetitions < measure.repetitions)
    fail("measure.max_repetitions must be >= measure.repetitions when target_ci is set");
  if (measure.bandwidth_array_mib < 0) fail("measure.bandwidth_array_mib must be >= 0");
  if (measure.statistic != "median" && measure.statistic != "min")
    fail("measure.statistic must be 'median' or 'min'");

  if (!verify.enabled) return;
  if (verify.reference.empty()) fail("verify.enabled without verify.reference");

  // The reference must survive both the cartesian product and the constraints.
  // Checked here, before a single matrix is read: otherwise the whole sweep
  // runs unverified and only finds out at the end.
  const auto refs = reference_indices(*this, expand(*this));
  for (const auto& kv : refs)
    if (kv.second < 0)
      fail("the reference configuration is not part of the sweep for matrix '" +
           kv.first + "' (pruned by a constraint, or a value is missing from an axis)");
}

}  // namespace slako