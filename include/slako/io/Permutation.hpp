// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <cstdint>

#include <Kokkos_Core.hpp>

#include <slako/io/MatrixBundle.hpp>

namespace slako {

// A permutation as `new_of_old[i]`: the position vertex i moves to. Host-side,
// because it is built once per matrix, during setup.
using perm_t = Kokkos::View<ordinal_t*, Kokkos::HostSpace>;

// B = P A P^T, i.e. B(new_of_old[i], new_of_old[j]) = A(i, j). Column indices
// of every row of B come out sorted. Throws if `new_of_old` is not a
// permutation of 0..n-1 or if A is not square.
MatrixBundle::host_crs_t permute_symmetric(const MatrixBundle::host_crs_t& A,
                                           const perm_t& new_of_old);

// Reverse Cuthill-McKee ordering of A's sparsity pattern, from
// KokkosGraph::Experimental::graph_rcm, returned as new_of_old.
//
// The ordering is computed on the graph of blocks of size `block_size` (vertex
// I stands for rows I*b .. I*b+b-1; an edge I-J exists when some entry of A
// falls in block (I, J)) and expanded to rows as i*b+k -> pi(i)*b+k. Blocks
// therefore move whole and stay aligned. block_size = 1 is the plain row graph.
// `block_size` must divide the row count.
//
// KokkosKernels documents the graph as needing to be symmetric. A non-symmetric
// pattern still yields a valid permutation (so the SpMV result stays correct and
// verifiable), only a poorer one.
perm_t rcm_permutation(const MatrixBundle::host_crs_t& A, int block_size = 1);

// A uniformly random permutation of the blocks (Fisher-Yates over a
// std::mt19937_64 seeded with `seed`), expanded to rows like rcm_permutation.
// Only the raw output of mt19937_64 is used, which the standard fully
// specifies: the same seed gives the same permutation on every platform.
// (std::shuffle and std::uniform_int_distribution are implementation-defined.)
perm_t random_permutation(const MatrixBundle::host_crs_t& A, int block_size,
                          std::uint64_t seed);

// Blocks sorted by increasing degree in the graph of blocks (number of distinct
// block columns of the block row), ties kept in their original order, expanded
// to rows like rcm_permutation. Locality is left to chance: this only groups
// block rows of similar length.
perm_t degree_permutation(const MatrixBundle::host_crs_t& A, int block_size = 1);

// Max |i - j| over the nonzeros of A.
ordinal_t profile_bandwidth(const MatrixBundle::host_crs_t& A);

}  // namespace slako
