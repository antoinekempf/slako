// SPDX-License-Identifier: CeCILL-B
// Generated matrices of three families that push the sparse formats in opposite
// directions, reproducible from a line of YAML (no file, no download):
//
//   stencil       a regular grid: every row has the same few entries. The most regular
//                 structure there is, where ELLPACK loses almost nothing.
//   rmat          a power-law graph (R-MAT, as in Graph500): a few rows hold most of the
//                 entries and some are empty. The most irregular, where padding and the
//                 balance of work between threads are what matters.
//   block_random  dense blocks at random block columns: a block matrix with the x reuse
//                 of a scattered structure, to study BSR without the grid structure of
//                 the DG operator.
//
// As with dg_structured, what is reproduced is the STRUCTURE; the values are arbitrary
// but deterministic and shaped like a diagonally dominant operator.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include <slako/io/MatrixBundle.hpp>

namespace slako {
namespace {

using Params = std::map<std::string, std::string>;

std::int64_t param_int(const Params& p, const std::string& key, const std::string& id,
                       bool required, std::int64_t dflt = 0) {
  const auto it = p.find(key);
  if (it == p.end()) {
    if (required)
      throw std::runtime_error("slako: matrix '" + id + "': missing '" + key +
                               "' parameter");
    return dflt;
  }
  try {
    return std::stoll(it->second);
  } catch (...) {
    throw std::runtime_error("slako: matrix '" + id + "': '" + key +
                             "' must be an integer (got '" + it->second + "')");
  }
}

double param_double(const Params& p, const std::string& key, const std::string& id,
                    double dflt) {
  const auto it = p.find(key);
  if (it == p.end()) return dflt;
  try {
    return std::stod(it->second);
  } catch (...) {
    throw std::runtime_error("slako: matrix '" + id + "': '" + key +
                             "' must be a number (got '" + it->second + "')");
  }
}

bool param_bool(const Params& p, const std::string& key, const std::string& id,
                bool dflt) {
  const auto it = p.find(key);
  if (it == p.end()) return dflt;
  if (it->second == "1" || it->second == "true") return true;
  if (it->second == "0" || it->second == "false") return false;
  throw std::runtime_error("slako: matrix '" + id + "': '" + key +
                           "' must be true or false (got '" + it->second + "')");
}

// A value that depends on the unordered pair {i, j} only, so that a symmetric pattern
// gets a symmetric matrix, and on nothing else (reproducible on any platform).
double pair_value(std::uint64_t i, std::uint64_t j) {
  std::uint64_t lo = std::min(i, j), hi = std::max(i, j);
  std::uint64_t h =
      lo * 0x9E3779B97F4A7C15ull ^ (hi + 0xBF58476D1CE4E5B9ull) * 0x94D049BB133111EBull;
  h ^= h >> 31;
  h *= 0xD6E8FEB86659FD93ull;
  h ^= h >> 32;
  return 0.5 +
         static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);  // in [0.5, 1.5)
}

// The matrix whose row i holds the (sorted, distinct) columns rows[i], with
// value(i, j). Built on the host: the bundle is the host-side reference truth.
template <class ValueFn>
MatrixBundle from_rows(const std::string& id,
                       const std::vector<std::vector<ordinal_t>>& rows, ValueFn value) {
  using graph_t = typename MatrixBundle::host_crs_t::staticcrsgraph_type;
  using row_map_t = typename graph_t::row_map_type::non_const_type;
  using entries_t = typename graph_t::entries_type::non_const_type;
  using values_t = typename MatrixBundle::host_crs_t::values_type::non_const_type;

  const ordinal_t n = static_cast<ordinal_t>(rows.size());
  row_map_t row_map(
      Kokkos::view_alloc(std::string("slako::syn_rowmap"), Kokkos::WithoutInitializing),
      n + 1);
  row_map(0) = 0;
  for (ordinal_t i = 0; i < n; ++i)
    row_map(i + 1) = row_map(i) + static_cast<size_type>(rows[i].size());
  const size_type nnz = row_map(n);
  entries_t entries(
      Kokkos::view_alloc(std::string("slako::syn_entries"), Kokkos::WithoutInitializing),
      nnz);
  values_t values(
      Kokkos::view_alloc(std::string("slako::syn_values"), Kokkos::WithoutInitializing),
      nnz);
  for (ordinal_t i = 0; i < n; ++i) {
    size_type pos = row_map(i);
    for (ordinal_t j : rows[i]) {
      entries(pos) = j;
      values(pos) = value(i, j);
      ++pos;
    }
  }
  MatrixBundle bundle;
  bundle.id = id;
  bundle.A =
      MatrixBundle::host_crs_t("slako::generated", n, n, nnz, values, row_map, entries);
  return bundle;
}

// ---------------------------------------------------------------------------
// stencil
// ---------------------------------------------------------------------------
//
// params: nx [ny nz]  (default 1: a 2D or 1D grid), stencil = face | box (default face)
//   face  the node and its neighbours along each axis: 7 points in 3D, 5 in 2D, 3 in 1D
//   box   the node and every neighbour of the surrounding box: 27 in 3D, 9 in 2D, 3 in 1D
// Nodes are numbered lexicographically (x fastest). The values are the discrete Laplacian
// with Dirichlet boundaries: the same diagonal at every row (2 per dimension for face,
// 3^dims - 1 for box) and -1 off it, so boundary rows are shorter but not different.
class StencilSource final : public MatrixSource {
 public:
  MatrixBundle load(const std::string& id, const Params& params) override {
    const std::int64_t nx = param_int(params, "nx", id, true);
    const std::int64_t ny = param_int(params, "ny", id, false, 1);
    const std::int64_t nz = param_int(params, "nz", id, false, 1);
    if (nx < 1 || ny < 1 || nz < 1)
      throw std::runtime_error("slako: matrix '" + id + "': nx, ny, nz must be >= 1");
    const auto st = params.find("stencil");
    const std::string stencil = st == params.end() ? "face" : st->second;
    if (stencil != "face" && stencil != "box")
      throw std::runtime_error("slako: matrix '" + id +
                               "': stencil must be 'face' or 'box' (got '" + stencil +
                               "')");
    const std::int64_t n64 = nx * ny * nz;
    if (n64 > std::numeric_limits<ordinal_t>::max())
      throw std::runtime_error("slako: matrix '" + id +
                               "': too many rows for 32-bit indices");

    const int dims = (nx > 1) + (ny > 1) + (nz > 1);
    const bool box = stencil == "box";
    double diag = 0.0;
    if (box) {
      diag = 1.0;
      for (int d = 0; d < std::max(dims, 1); ++d) diag *= 3.0;
      diag -= 1.0;
    } else {
      diag = 2.0 * std::max(dims, 1);
    }

    std::vector<std::vector<ordinal_t>> rows(static_cast<std::size_t>(n64));
    for (std::int64_t k = 0; k < nz; ++k)
      for (std::int64_t j = 0; j < ny; ++j)
        for (std::int64_t i = 0; i < nx; ++i) {
          auto& row = rows[static_cast<std::size_t>(i + nx * (j + ny * k))];
          // dk, dj, di ascending, so the columns come out sorted.
          for (int dk = -1; dk <= 1; ++dk)
            for (int dj = -1; dj <= 1; ++dj)
              for (int di = -1; di <= 1; ++di) {
                const int moved = (di != 0) + (dj != 0) + (dk != 0);
                if (!box && moved > 1) continue;  // face: along one axis at a time
                const std::int64_t ii = i + di, jj = j + dj, kk = k + dk;
                if (ii < 0 || ii >= nx || jj < 0 || jj >= ny || kk < 0 || kk >= nz)
                  continue;
                row.push_back(static_cast<ordinal_t>(ii + nx * (jj + ny * kk)));
              }
        }
    return from_rows(id, rows,
                     [diag](ordinal_t i, ordinal_t j) { return i == j ? diag : -1.0; });
  }
};

// ---------------------------------------------------------------------------
// rmat
// ---------------------------------------------------------------------------
//
// params: scale (n = 2^scale rows, 1..26), edge_factor (edges generated per vertex,
// default 8), a b c (the probabilities of the three first quadrants, default 0.57 0.19
// 0.19; the fourth is what is left), seed (default 1), symmetric (default true: an
// undirected graph, as the reorderings expect), scramble (default true: the vertex labels
// are shuffled, which spreads the hubs over the rows; false leaves them in the first
// rows).
//
// Each edge descends `scale` levels of the recursive 2x2 partition of the adjacency
// matrix, taking quadrant a, b, c or d with those probabilities: that is what makes a few
// vertices very popular. Self-loops are dropped and repeated edges merged, so the matrix
// has fewer entries than 2 * edge_factor * n. Some vertices end up with no edge at all
// (empty rows): the formats have to cope, and that is part of what this is for.
class RmatSource final : public MatrixSource {
 public:
  MatrixBundle load(const std::string& id, const Params& params) override {
    const std::int64_t scale = param_int(params, "scale", id, true);
    const std::int64_t edge_factor = param_int(params, "edge_factor", id, false, 8);
    const double a = param_double(params, "a", id, 0.57);
    const double b = param_double(params, "b", id, 0.19);
    const double c = param_double(params, "c", id, 0.19);
    const std::uint64_t seed =
        static_cast<std::uint64_t>(param_int(params, "seed", id, false, 1));
    const bool symmetric = param_bool(params, "symmetric", id, true);
    const bool scramble = param_bool(params, "scramble", id, true);
    if (scale < 1 || scale > 26)
      throw std::runtime_error("slako: matrix '" + id +
                               "': scale must be between 1 and 26");
    if (edge_factor < 1)
      throw std::runtime_error("slako: matrix '" + id + "': edge_factor must be >= 1");
    if (a < 0 || b < 0 || c < 0 || a + b + c >= 1.0)
      throw std::runtime_error("slako: matrix '" + id +
                               "': a, b, c must be >= 0 and sum to less than 1");

    const std::int64_t n = std::int64_t(1) << scale;
    const std::int64_t m = edge_factor * n;

    // Vertex labels: the identity, or a seeded shuffle (Fisher-Yates over the raw output
    // of mt19937_64, which the standard fully specifies: the same on every platform).
    std::mt19937_64 rng(seed);
    std::vector<ordinal_t> label(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) label[i] = static_cast<ordinal_t>(i);
    if (scramble)
      for (std::int64_t i = n - 1; i > 0; --i)
        std::swap(
            label[i],
            label[static_cast<std::size_t>(rng() % static_cast<std::uint64_t>(i + 1))]);

    auto unit = [&rng]() {
      return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
    };
    std::vector<std::vector<ordinal_t>> rows(static_cast<std::size_t>(n));
    for (std::int64_t e = 0; e < m; ++e) {
      std::int64_t u = 0, v = 0;
      for (std::int64_t level = 0; level < scale; ++level) {
        const double r = unit();
        const int quadrant = r < a ? 0 : (r < a + b ? 1 : (r < a + b + c ? 2 : 3));
        u = (u << 1) | (quadrant >> 1);
        v = (v << 1) | (quadrant & 1);
      }
      const ordinal_t lu = label[static_cast<std::size_t>(u)];
      const ordinal_t lv = label[static_cast<std::size_t>(v)];
      if (lu == lv) continue;  // no self-loops
      rows[static_cast<std::size_t>(lu)].push_back(lv);
      if (symmetric) rows[static_cast<std::size_t>(lv)].push_back(lu);
    }
    for (auto& row : rows) {
      std::sort(row.begin(), row.end());
      row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    return from_rows(id, rows, [](ordinal_t i, ordinal_t j) {
      return pair_value(static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(j));
    });
  }
};

// ---------------------------------------------------------------------------
// block_random
// ---------------------------------------------------------------------------
//
// params: nb (block rows), b (block size), k (random block columns drawn per block row,
// default 4), seed (default 1).
// Block row I has its diagonal block and the blocks at k random block columns J; the
// pattern is then made symmetric, so a block row holds between 1 + k and 1 + 2k or so
// blocks. Every block is dense b x b. At block size b (or a divisor of it) BSR stores
// exactly the entries there are: fill_ratio 1.
class BlockRandomSource final : public MatrixSource {
 public:
  MatrixBundle load(const std::string& id, const Params& params) override {
    const std::int64_t nb = param_int(params, "nb", id, true);
    const std::int64_t b = param_int(params, "b", id, true);
    const std::int64_t k = param_int(params, "k", id, false, 4);
    const std::uint64_t seed =
        static_cast<std::uint64_t>(param_int(params, "seed", id, false, 1));
    if (nb < 1 || b < 1 || k < 0)
      throw std::runtime_error("slako: matrix '" + id +
                               "': nb and b must be >= 1, k >= 0");
    if (nb * b > std::numeric_limits<ordinal_t>::max())
      throw std::runtime_error("slako: matrix '" + id +
                               "': too many rows for 32-bit indices");

    std::mt19937_64 rng(seed);
    std::vector<std::vector<ordinal_t>> block_cols(static_cast<std::size_t>(nb));
    for (std::int64_t I = 0; I < nb; ++I) {
      block_cols[I].push_back(static_cast<ordinal_t>(I));
      for (std::int64_t t = 0; t < k && nb > 1; ++t) {
        const auto J = static_cast<ordinal_t>(rng() % static_cast<std::uint64_t>(nb));
        if (J == I) continue;
        block_cols[I].push_back(J);
        block_cols[J].push_back(static_cast<ordinal_t>(I));  // symmetric pattern
      }
    }
    for (auto& cols : block_cols) {
      std::sort(cols.begin(), cols.end());
      cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    }

    std::vector<std::vector<ordinal_t>> rows(static_cast<std::size_t>(nb * b));
    for (std::int64_t I = 0; I < nb; ++I)
      for (std::int64_t r = 0; r < b; ++r) {
        auto& row = rows[static_cast<std::size_t>(I * b + r)];
        for (ordinal_t J : block_cols[I])
          for (std::int64_t c = 0; c < b; ++c)
            row.push_back(static_cast<ordinal_t>(J * b + c));
      }
    const double diag = static_cast<double>(b) * (2.0 * static_cast<double>(k) + 2.0);
    return from_rows(id, rows, [diag](ordinal_t i, ordinal_t j) {
      return i == j ? diag
                    : -pair_value(static_cast<std::uint64_t>(i),
                                  static_cast<std::uint64_t>(j)) /
                          4.0;
    });
  }
};

}  // namespace

SLAKO_REGISTER(MatrixSourceRegistry, "stencil",
               "regular grid stencil, params: nx [ny nz] stencil=face|box",
               [] { return std::unique_ptr<MatrixSource>(new StencilSource()); })
SLAKO_REGISTER(
    MatrixSourceRegistry, "rmat",
    "power-law graph (R-MAT), params: scale edge_factor a b c seed symmetric scramble",
    [] { return std::unique_ptr<MatrixSource>(new RmatSource()); })
SLAKO_REGISTER(MatrixSourceRegistry, "block_random",
               "dense blocks at random block columns, params: nb b k seed",
               [] { return std::unique_ptr<MatrixSource>(new BlockRandomSource()); })

}  // namespace slako
