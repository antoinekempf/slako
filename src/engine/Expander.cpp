// SPDX-License-Identifier: CeCILL-B
#include <slako/engine/Expander.hpp>

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <random>
#include <sstream>

namespace slako {
namespace {

// Whether `cfg` has `key` set to one of `accepted`.
bool has_one_of(const std::map<std::string, std::string>& cfg, const std::string& key,
                const std::vector<std::string>& accepted) {
  const auto it = cfg.find(key);
  return it != cfg.end() &&
         std::find(accepted.begin(), accepted.end(), it->second) != accepted.end();
}

bool satisfies(const std::map<std::string, std::string>& cfg,
               const ExperimentSpec::Constraint& c) {
  for (const auto& kv : c.when)
    if (!has_one_of(cfg, kv.first, kv.second)) return true;  // does not apply
  for (const auto& kv : c.require)
    if (!has_one_of(cfg, kv.first, kv.second)) return false;
  return true;
}

}  // namespace

std::string RunSpec::describe() const {
  std::ostringstream os;
  os << matrix_id << " / " << kernel;
  for (const auto& kv : config) os << ' ' << kv.first << '=' << kv.second;
  return os.str();
}

std::string RunSpec::run_id(const std::string& experiment) const {
  std::ostringstream os;
  os << experiment << '|' << matrix_id << '|' << kernel;
  for (const auto& kv : config) os << '|' << kv.first << '=' << kv.second;
  const std::string s = os.str();

  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }

  std::ostringstream hex;
  hex << std::hex << std::setw(16) << std::setfill('0') << h;
  return hex.str();
}

std::vector<RunSpec> expand(const ExperimentSpec& spec) {
  std::vector<std::map<std::string, std::string>> configs{{}};
  for (const auto& axis : spec.axes) {
    std::vector<std::map<std::string, std::string>> next;
    next.reserve(configs.size() * axis.second.size());
    for (const auto& base : configs)
      for (const auto& value : axis.second) {
        auto c = base;
        c[axis.first] = value;
        next.push_back(std::move(c));
      }
    configs.swap(next);
  }

  // Constraints are checked per kernel, with the kernel's name visible under the
  // key `kernel`: a format only one kernel can run (`format: sell` and
  // `spmv_sell`) is pruned for the others instead of failing at run time. Likewise the
  // matrix's id under `matrix`: the block size to use is a property of the matrix.
  auto allowed = [&](const std::map<std::string, std::string>& c,
                     const std::string& kernel, const std::string& matrix) {
    auto with_kernel = c;
    with_kernel["kernel"] = kernel;
    with_kernel["matrix"] = matrix;
    for (const auto& con : spec.constraints)
      if (!satisfies(with_kernel, con)) return false;
    return true;
  };

  std::vector<RunSpec> out;
  out.reserve(spec.matrices.size() * spec.kernels.size() * configs.size());
  for (const auto& m : spec.matrices)
    for (const auto& k : spec.kernels)
      for (const auto& c : configs)
        if (allowed(c, k.name, m.id)) out.push_back(RunSpec{m.id, k.name, c});
  return out;
}

std::vector<std::size_t> shuffled_indices(std::size_t n, std::uint64_t seed) {
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::mt19937_64 rng(seed);
  // The modulo bias is below 2^-40 for any sweep that fits in memory.
  for (std::size_t i = n; i > 1; --i) std::swap(order[i - 1], order[rng() % i]);
  return order;
}

std::map<std::string, int> reference_indices(const ExperimentSpec& spec,
                                             const std::vector<RunSpec>& sweep) {
  std::map<std::string, int> refs;
  for (const auto& m : spec.matrices) refs[m.id] = -1;

  for (std::size_t i = 0; i < sweep.size(); ++i) {
    bool match = true;
    for (const auto& kv : spec.verify.reference) {
      // `kernel` is not an axis but, as in the constraints, it can be named: with
      // several kernels the reference is otherwise "the first point that
      // matches", which depends on the order they are listed in.
      if (kv.first == "kernel") {
        if (sweep[i].kernel != kv.second) {
          match = false;
          break;
        }
        continue;
      }
      auto it = sweep[i].config.find(kv.first);
      if (it == sweep[i].config.end() || it->second != kv.second) {
        match = false;
        break;
      }
    }
    if (match && refs[sweep[i].matrix_id] < 0)
      refs[sweep[i].matrix_id] = static_cast<int>(i);
  }
  return refs;
}

}  // namespace slako