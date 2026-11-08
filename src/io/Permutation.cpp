// SPDX-License-Identifier: CeCILL-B
#include <slako/io/Permutation.hpp>

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <KokkosGraph_RCM.hpp>

namespace slako {

MatrixBundle::host_crs_t permute_symmetric(const MatrixBundle::host_crs_t& A,
                                           const perm_t& new_of_old) {
  using crs_t = MatrixBundle::host_crs_t;
  const ordinal_t n = A.numRows();
  if (A.numCols() != n)
    throw std::runtime_error("slako: permute_symmetric needs a square matrix");
  if (static_cast<ordinal_t>(new_of_old.extent(0)) != n)
    throw std::runtime_error("slako: permutation length " +
                             std::to_string(new_of_old.extent(0)) +
                             " does not match matrix size " + std::to_string(n));

  std::vector<char> seen(n, 0);
  for (ordinal_t i = 0; i < n; ++i) {
    const ordinal_t p = new_of_old(i);
    if (p < 0 || p >= n || seen[p])
      throw std::runtime_error("slako: not a permutation (vertex " + std::to_string(i) +
                               " maps to " + std::to_string(p) + ")");
    seen[p] = 1;
  }

  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;
  const auto values = A.values;

  typename crs_t::row_map_type::non_const_type new_row_map(
      Kokkos::view_alloc("slako::perm_rowmap", Kokkos::WithoutInitializing), n + 1);
  new_row_map(0) = 0;
  // Row new_of_old[i] of B is row i of A: lengths first, then prefix sum.
  std::vector<size_type> len(n);
  for (ordinal_t i = 0; i < n; ++i) len[new_of_old(i)] = row_map(i + 1) - row_map(i);
  for (ordinal_t r = 0; r < n; ++r) new_row_map(r + 1) = new_row_map(r) + len[r];

  const size_type nnz = new_row_map(n);
  typename crs_t::index_type::non_const_type new_entries(
      Kokkos::view_alloc("slako::perm_entries", Kokkos::WithoutInitializing), nnz);
  typename crs_t::values_type::non_const_type new_values(
      Kokkos::view_alloc("slako::perm_values", Kokkos::WithoutInitializing), nnz);

  std::vector<std::pair<ordinal_t, scalar_t>> row;
  for (ordinal_t i = 0; i < n; ++i) {
    row.clear();
    for (size_type k = row_map(i); k < row_map(i + 1); ++k)
      row.emplace_back(new_of_old(entries(k)), values(k));
    std::sort(row.begin(), row.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    size_type dst = new_row_map(new_of_old(i));
    for (const auto& [col, val] : row) {
      new_entries(dst) = col;
      new_values(dst) = val;
      ++dst;
    }
  }
  Kokkos::fence();

  return crs_t("slako::permuted", n, n, nnz, new_values, new_row_map, new_entries);
}

namespace {

// Graph of blocks of A on the host: row I lists, sorted and without
// duplicates, every J such that A has an entry in block (I, J).
struct BlockGraph {
  Kokkos::View<size_type*, Kokkos::HostSpace> row_map;
  Kokkos::View<ordinal_t*, Kokkos::HostSpace> entries;
};

BlockGraph block_graph(const MatrixBundle::host_crs_t& A, int b) {
  const ordinal_t n_blocks = A.numRows() / b;
  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;

  std::vector<std::vector<ordinal_t>> adj(n_blocks);
  std::vector<ordinal_t> cols;
  for (ordinal_t I = 0; I < n_blocks; ++I) {
    cols.clear();
    for (ordinal_t i = I * b; i < (I + 1) * b; ++i)
      for (size_type k = row_map(i); k < row_map(i + 1); ++k)
        cols.push_back(entries(k) / b);
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    adj[I] = cols;
  }

  BlockGraph g;
  g.row_map = Kokkos::View<size_type*, Kokkos::HostSpace>(
      Kokkos::view_alloc("slako::bg_rowmap", Kokkos::WithoutInitializing), n_blocks + 1);
  g.row_map(0) = 0;
  for (ordinal_t I = 0; I < n_blocks; ++I)
    g.row_map(I + 1) = g.row_map(I) + static_cast<size_type>(adj[I].size());
  g.entries = Kokkos::View<ordinal_t*, Kokkos::HostSpace>(
      Kokkos::view_alloc("slako::bg_entries", Kokkos::WithoutInitializing),
      g.row_map(n_blocks));
  for (ordinal_t I = 0; I < n_blocks; ++I)
    std::copy(adj[I].begin(), adj[I].end(), g.entries.data() + g.row_map(I));
  return g;
}

}  // namespace

perm_t rcm_permutation(const MatrixBundle::host_crs_t& A, int block_size) {
  if (block_size <= 0 || A.numRows() % block_size != 0)
    throw std::runtime_error("slako: rcm block_size=" + std::to_string(block_size) +
                             " does not divide the row count (" +
                             std::to_string(A.numRows()) + ")");

  // KokkosKernels returns label[vertex] = new position, already reversed (the
  // "R" of RCM). It knows nothing about blocks: it orders whatever graph it is
  // given, so for block_size > 1 that graph is the graph of blocks.
  using host_exec = Kokkos::DefaultHostExecutionSpace;
  Kokkos::View<ordinal_t*, Kokkos::HostSpace> labels;
  if (block_size == 1) {
    labels =
        KokkosGraph::Experimental::graph_rcm<host_exec>(A.graph.row_map, A.graph.entries);
  } else {
    const BlockGraph g = block_graph(A, block_size);
    labels = KokkosGraph::Experimental::graph_rcm<host_exec>(g.row_map, g.entries);
  }

  perm_t p(Kokkos::view_alloc("slako::rcm", Kokkos::WithoutInitializing), A.numRows());
  const ordinal_t n_blocks = A.numRows() / block_size;
  for (ordinal_t I = 0; I < n_blocks; ++I)
    for (int k = 0; k < block_size; ++k)
      p(I * block_size + k) = labels(I) * block_size + k;
  return p;
}

perm_t shuffled_cell_permutation(ordinal_t n_cells, ordinal_t dofs_per_cell,
                                 std::uint64_t seed) {
  std::vector<ordinal_t> cell(n_cells);
  std::iota(cell.begin(), cell.end(), ordinal_t{0});
  std::mt19937_64 rng(seed);
  for (ordinal_t i = n_cells - 1; i > 0; --i) {
    const auto j = static_cast<ordinal_t>(rng() % static_cast<std::uint64_t>(i + 1));
    std::swap(cell[i], cell[j]);
  }

  perm_t p(Kokkos::view_alloc("slako::shuffle", Kokkos::WithoutInitializing),
           static_cast<std::size_t>(n_cells) * dofs_per_cell);
  for (ordinal_t ic = 0; ic < n_cells; ++ic)
    for (ordinal_t a = 0; a < dofs_per_cell; ++a)
      p(ic * dofs_per_cell + a) = cell[ic] * dofs_per_cell + a;
  return p;
}

ordinal_t profile_bandwidth(const MatrixBundle::host_crs_t& A) {
  const auto row_map = A.graph.row_map;
  const auto entries = A.graph.entries;
  ordinal_t bw = 0;
  for (ordinal_t i = 0; i < A.numRows(); ++i)
    for (auto k = row_map(i); k < row_map(i + 1); ++k)
      bw = std::max(bw, static_cast<ordinal_t>(std::abs(i - entries(k))));
  return bw;
}

}  // namespace slako
