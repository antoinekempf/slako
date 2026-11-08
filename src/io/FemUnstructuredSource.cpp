// SPDX-License-Identifier: CeCILL-B
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include <slako/io/Delaunay.hpp>
#include <slako/io/MatrixBundle.hpp>
#include <slako/io/Permutation.hpp>

namespace slako {
namespace {

std::int64_t param_int(const std::map<std::string, std::string>& p, const char* key,
                       const std::string& id, bool required, std::int64_t dflt = 0) {
  auto it = p.find(key);
  if (it == p.end()) {
    if (required)
      throw std::runtime_error("slako: matrix '" + id + "': missing '" + key +
                               "' parameter");
    return dflt;
  }
  return std::stoll(it->second);
}

// P1 (linear tetrahedra) finite-element stiffness matrix of the Laplacian on an
// unstructured tetrahedral mesh: n random points in the unit cube,
// tetrahedralized by Delaunay (see Delaunay.hpp), one degree of freedom per
// node.
//
// Why this exists: SpMV and reordering behaviour depend on the connectivity
// graph. A structured grid has a constant stencil and, numbered
// lexicographically, an almost optimal bandwidth; a real FEM mesh has a spread
// of node degrees (about 15 on average in 3D, from ~6 to ~40) and an arbitrary
// numbering. This is the case a reordering exists for.
//
// Reproducible from its parameters alone, like `dg_structured`: points come
// from std::mt19937_64's raw output (specified by the standard, unlike
// std::uniform_real_distribution), so the same YAML gives the same matrix on
// libstdc++ and libc++.
//
// params:
//   n          number of nodes (>= 8)
//   seed       point-set seed, default 1
//   numbering  random (default): node ids follow point generation order, i.e.
//                an arbitrary numbering as a mesh generator may leave it;
//              lexicographic: nodes sorted by (x, y, z), a sweep order with a
//                bandwidth of order n^(2/3).
//
// What it is NOT: the stiffness matrix is the pure-Neumann Laplacian, singular
// (constants are in its kernel), with no boundary conditions or mass term. That
// is irrelevant to SpMV timing and to ordering, and makes it unfit for a solver
// study. It has one scalar DOF per node, so it has no natural block structure:
// use it with format=csr (or bsr with block_size=1).
class FemUnstructuredSource final : public MatrixSource {
 public:
  MatrixBundle load(const std::string& id,
                    const std::map<std::string, std::string>& params) override {
    const std::int64_t n = param_int(params, "n", id, true);
    const std::uint64_t seed =
        static_cast<std::uint64_t>(param_int(params, "seed", id, false, 1));
    std::string numbering = "random";
    if (auto it = params.find("numbering"); it != params.end()) numbering = it->second;
    if (n < 8) throw std::runtime_error("slako: matrix '" + id + "': n must be >= 8");
    if (numbering != "random" && numbering != "lexicographic")
      throw std::runtime_error("slako: matrix '" + id +
                               "': numbering must be 'random' or 'lexicographic' (got '" +
                               numbering + "')");

    // --- points ---------------------------------------------------------
    std::mt19937_64 rng(seed);
    auto unit = [&rng] { return static_cast<double>(rng() >> 11) * 0x1.0p-53; };
    std::vector<Point3> pts(n);
    for (auto& q : pts) {
      q.x = unit();
      q.y = unit();
      q.z = unit();
    }

    const std::vector<Tet> tets = delaunay_3d(pts);

    // --- sparsity pattern: node adjacency from the tetrahedra -----------
    std::vector<std::vector<ordinal_t>> adj(n);
    for (const auto& t : tets)
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) adj[t[a]].push_back(t[b]);  // includes a == b
    std::vector<size_type> rowptr(n + 1, 0);
    for (std::int64_t i = 0; i < n; ++i) {
      auto& r = adj[i];
      std::sort(r.begin(), r.end());
      r.erase(std::unique(r.begin(), r.end()), r.end());
      rowptr[i + 1] = rowptr[i] + static_cast<size_type>(r.size());
    }
    const size_type nnz = rowptr[n];

    using graph_t = typename MatrixBundle::host_crs_t::staticcrsgraph_type;
    typename graph_t::row_map_type::non_const_type row_map(
        Kokkos::view_alloc("slako::fem_rowmap", Kokkos::WithoutInitializing), n + 1);
    typename graph_t::entries_type::non_const_type entries(
        Kokkos::view_alloc("slako::fem_entries", Kokkos::WithoutInitializing), nnz);
    typename MatrixBundle::host_crs_t::values_type::non_const_type values(
        Kokkos::view_alloc("slako::fem_values", Kokkos::WithoutInitializing), nnz);
    for (std::int64_t i = 0; i <= n; ++i) row_map(i) = rowptr[i];
    for (std::int64_t i = 0; i < n; ++i)
      std::copy(adj[i].begin(), adj[i].end(), entries.data() + rowptr[i]);
    for (size_type k = 0; k < nnz; ++k) values(k) = 0.0;
    adj.clear();
    adj.shrink_to_fit();

    // --- assembly: K_ab += vol * grad(l_a) . grad(l_b) -------------------
    auto add = [&](ordinal_t i, ordinal_t j, double v) {
      const auto* b = entries.data() + rowptr[i];
      const auto* e = entries.data() + rowptr[i + 1];
      values(rowptr[i] + (std::lower_bound(b, e, j) - b)) += v;
    };
    for (const auto& t : tets) {
      const Point3& p0 = pts[t[0]];
      // E rows: p1-p0, p2-p0, p3-p0. grad(l_k), k=1..3, is column k-1 of E^-1;
      // grad(l_0) = -(g1+g2+g3).
      double E[3][3];
      for (int k = 0; k < 3; ++k) {
        const Point3& q = pts[t[k + 1]];
        E[k][0] = q.x - p0.x;
        E[k][1] = q.y - p0.y;
        E[k][2] = q.z - p0.z;
      }
      const double c00 = E[1][1] * E[2][2] - E[1][2] * E[2][1];
      const double c01 = E[1][2] * E[2][0] - E[1][0] * E[2][2];
      const double c02 = E[1][0] * E[2][1] - E[1][1] * E[2][0];
      const double det = E[0][0] * c00 + E[0][1] * c01 + E[0][2] * c02;
      const double inv[3][3] = {{c00 / det, (E[0][2] * E[2][1] - E[0][1] * E[2][2]) / det,
                                 (E[0][1] * E[1][2] - E[0][2] * E[1][1]) / det},
                                {c01 / det, (E[0][0] * E[2][2] - E[0][2] * E[2][0]) / det,
                                 (E[0][2] * E[1][0] - E[0][0] * E[1][2]) / det},
                                {c02 / det, (E[0][1] * E[2][0] - E[0][0] * E[2][1]) / det,
                                 (E[0][0] * E[1][1] - E[0][1] * E[1][0]) / det}};
      std::array<std::array<double, 3>, 4> g{};
      for (int k = 1; k < 4; ++k)
        for (int d = 0; d < 3; ++d) {
          g[k][d] = inv[d][k - 1];
          g[0][d] -= g[k][d];
        }
      const double vol = std::abs(det) / 6.0;
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
          add(t[a], t[b],
              vol * (g[a][0] * g[b][0] + g[a][1] * g[b][1] + g[a][2] * g[b][2]));
    }

    MatrixBundle bundle;
    bundle.id = id;
    bundle.A = MatrixBundle::host_crs_t("slako::fem_unstructured", n, n, nnz, values,
                                        row_map, entries);

    if (numbering == "lexicographic") {
      std::vector<ordinal_t> order(n);
      std::iota(order.begin(), order.end(), ordinal_t{0});
      std::sort(order.begin(), order.end(), [&](ordinal_t a, ordinal_t b) {
        return std::array{pts[a].x, pts[a].y, pts[a].z} <
               std::array{pts[b].x, pts[b].y, pts[b].z};
      });
      perm_t new_of_old(Kokkos::view_alloc("slako::fem_lex", Kokkos::WithoutInitializing),
                        n);
      for (std::int64_t rank = 0; rank < n; ++rank) new_of_old(order[rank]) = rank;
      bundle.A = permute_symmetric(bundle.A, new_of_old);
    }
    return bundle;
  }
};

}  // namespace

SLAKO_REGISTER(MatrixSourceRegistry, "fem_unstructured",
               "P1 FEM Laplacian on a random Delaunay tetrahedral mesh, params: n [seed] "
               "[numbering=random|lexicographic]",
               [] { return std::unique_ptr<MatrixSource>(new FemUnstructuredSource()); })

}  // namespace slako
