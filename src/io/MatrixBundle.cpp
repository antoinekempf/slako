// SPDX-License-Identifier: BSD-3-Clause
#include <slako/io/MatrixBundle.hpp>

#include <algorithm>
#include <sstream>
#include <limits>
#include <cstdlib>

namespace slako {

void MatrixBundle::compute_stats() {
  rows = A.numRows();
  cols = A.numCols();
  nnz  = static_cast<size_type>(A.nnz());

  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;

  nnz_per_row_min = std::numeric_limits<ordinal_t>::max();
  nnz_per_row_max = 0;
  profile_bandwidth = 0;

  // Parcours hôte séquentiel : fait une fois par matrice, hors de toute zone
  // chronométrée. Le paralléliser compliquerait le calcul de la bande profil
  // pour gagner un temps qui n'apparaît dans aucune mesure.
  for (ordinal_t i = 0; i < rows; ++i) {
    const auto begin = row_map(i);
    const auto end = row_map(i + 1);
    const auto count = static_cast<ordinal_t>(end - begin);
    nnz_per_row_min = std::min(nnz_per_row_min, count);
    nnz_per_row_max = std::max(nnz_per_row_max, count);
    for (auto k = begin; k < end; ++k)
      profile_bandwidth = std::max(profile_bandwidth,
                                   static_cast<ordinal_t>(std::abs(i - entries(k))));
  }
  if (rows == 0) nnz_per_row_min = 0;
  nnz_per_row_mean = rows ? static_cast<double>(nnz) / rows : 0.0;

  // Modèle CSR : valeurs + indices colonne + rowmap + écriture y + lecture x.
  working_set_bytes = static_cast<double>(nnz) * (sizeof(scalar_t) + sizeof(ordinal_t)) +
                      static_cast<double>(rows + 1) * sizeof(size_type) +
                      static_cast<double>(rows) * sizeof(scalar_t) +
                      static_cast<double>(cols) * sizeof(scalar_t);
}

std::map<std::string, double> MatrixBundle::stats_map() const {
  return {{"rows", static_cast<double>(rows)},
          {"cols", static_cast<double>(cols)},
          {"nnz", static_cast<double>(nnz)},
          {"nnz_per_row_mean", nnz_per_row_mean},
          {"nnz_per_row_min", static_cast<double>(nnz_per_row_min)},
          {"nnz_per_row_max", static_cast<double>(nnz_per_row_max)},
          {"profile_bandwidth", static_cast<double>(profile_bandwidth)},
          {"working_set_bytes", working_set_bytes}};
}

namespace {
// Le cache doit être vidable AVANT Kokkos::finalize() : il détient des
// Kokkos::View, et une View détruite après finalize fait avorter le
// programme. Un static local à load_matrix_cached serait détruit à la sortie
// du processus, donc trop tard -- d'où cet accesseur explicite.
std::map<std::string, MatrixBundle>& cache() {
  static std::map<std::string, MatrixBundle> c;
  return c;
}
} 

void clear_matrix_cache() { cache().clear(); }


const MatrixBundle& load_matrix_cached(const std::string& id, const std::string& source,
                                       const std::map<std::string, std::string>& params) {
  std::ostringstream key;
  key << source << '|' << id;
  for (const auto& kv : params) key << '|' << kv.first << '=' << kv.second;

  auto it = cache().find(key.str());
  if (it != cache().end()) return it->second;

  auto src = MatrixSourceRegistry::instance().create(source);
  auto bundle = src->load(id, params);
  bundle.compute_stats();
  return cache().emplace(key.str(), std::move(bundle)).first->second;
}

}  // namespace slako