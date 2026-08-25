// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <map>
#include <string>

#include <Kokkos_Core.hpp>
#include <KokkosSparse_CrsMatrix.hpp>

#include <slako/core/Registry.hpp>
#include <slako/core/Types.hpp>

namespace slako {

struct MatrixBundle {
  using host_crs_t = KokkosSparse::CrsMatrix<scalar_t, ordinal_t, Kokkos::HostSpace,
                                             void, size_type>;

  std::string id;
  std::map<std::string, std::string> tags;  // physics, discretization, origin...

  host_crs_t A;

  ordinal_t rows = 0, cols = 0;
  size_type nnz = 0;

  double    nnz_per_row_mean = 0.0;
  ordinal_t nnz_per_row_min = 0, nnz_per_row_max = 0;

  // Max |i - j| sur les non-zéros. Caractérise la localité avant qu'aucun
  // réordonnancement n'existe, pour que le jour où RCM arrive la comparaison
  // avant/après soit déjà disponible sur les runs archivés aujourd'hui.
  ordinal_t profile_bandwidth = 0;

  // Octets touchés par un parcours CSR complet. Comparé à la taille du LLC :
  // si l'ensemble de travail tient en cache, les GB/s décrivent le cache et
  // pas le système mémoire, et le lecteur doit pouvoir le voir.
  double working_set_bytes = 0.0;

  void compute_stats();
  std::map<std::string, double> stats_map() const;
};

// Transforme une strophe YAML de matrice en MatrixBundle.
class MatrixSource {
 public:
  virtual ~MatrixSource() = default;
  virtual MatrixBundle load(const std::string& id,
                            const std::map<std::string, std::string>& params) = 0;
};

using MatrixSourceRegistry = Registry<MatrixSource>;

// Cache à l'échelle du processus, clé = source + paramètres. Une matrice
// utilisée par 12 points du sweep est lue une seule fois.
const MatrixBundle& load_matrix_cached(const std::string& id, const std::string& source,
                                       const std::map<std::string, std::string>& params);

void clear_matrix_cache();

}  // namespace slako