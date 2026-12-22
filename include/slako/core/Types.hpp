// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <string>
#include <vector>

namespace slako {

// Host-side ground truth and default device types. A sweep point can run on
// other widths (see Arith and IndexType), but the matrix every point is built
// from is always held as fp64 with 32-bit indices.
using ordinal_t = int;
using size_type = int;
using scalar_t = double;

// csr and bsr: KokkosKernels' matrices. sell: sliced ELLPACK (SELL-C-sigma),
// SLAKO's own storage -- KokkosKernels 5.2.2 has only a one-slice ELLPACK -- and
// run by the `spmv_sell` kernel.
//
// ell: ELLPACK, every row padded to the longest row of the whole matrix, stored
// column by column. It is KokkosKernels' own SellMatrix (which holds a single
// slice) and runs on KokkosKernels' `spmv`; it is the one-slice limit of sell, and
// the reason that one is SLAKO's own.
//
// bell: block ELLPACK, SLAKO's own storage (KokkosKernels has none), run by the
// `spmv_bell` kernel: dense blocks as in bsr, every block row padded to the longest one,
// and the values stored column by column over the whole matrix as in ell.
enum class Format { Csr, Bsr, Sell, Ell, Bell };

// Parameters of Format::Sell. c: rows per slice (the SIMD-friendly height; 1 to
// kSellMaxC). sigma: rows are sorted by decreasing length inside windows of
// sigma consecutive rows before slicing, to cut the padding; 1 means no sorting.
inline constexpr int kSellMaxC = 64;
// spmv_simd SpMM keeps one SIMD accumulator per vector, in registers or close to
// them, so that the matrix is read once: that many vectors at most.
inline constexpr int kSimdMaxVectors = 16;
// SELL SpMM keeps one partial sum per (row of the slice, vector) in a local array
// so that the matrix is read once whatever the vector count: sell_c times
// num_vectors must fit.
inline constexpr int kSellMaxAccumulators = 1024;
struct SellParams {
  int c = 8;
  int sigma = 1;
};

// Precision of the stored matrix values and of the vectors:
//   Fp64   everything in double
//   Fp32   everything in float: values, x, y and the accumulation
//   Mixed  the matrix values in float, x, y and the accumulation in double. The matrix
//          is what an SpMV mostly reads, so this cuts most of the traffic of fp64 while
//          keeping the vectors and the sums as accurate as fp64 (only the matrix entries
//          are rounded, once).
enum class Arith { Fp64, Fp32, Mixed };

// Width of the column indices AND of the row offsets (one axis for both, so a
// point is either "32-bit indices" or "64-bit indices").
enum class IndexType { Int32, Int64 };

// Memory layout of the multi-vectors X and Y when num_vectors > 1. Left is
// column-major (each vector contiguous, KokkosKernels' native layout), Right is
// row-major (the num_vectors entries of one row contiguous). Irrelevant, and
// the same thing, for a single vector.
enum class VectorLayout { Left, Right };

// How the rows (or slices) of a hand-rolled kernel are shared between threads:
//   Static    equal numbers of rows to every thread, in contiguous blocks (what a plain
//             parallel loop does): fine when rows have alike lengths, a few threads hold
//             most of the work when they do not (a power-law graph)
//   Dynamic   threads take small chunks of rows as they finish the previous one
//   Balanced  contiguous parts of about equal numbers of stored entries, handed out
//             dynamically: the work is balanced by what a row costs, not by how many rows
// KokkosKernels' `spmv` chooses its own schedule and takes no say in it.
enum class Schedule { Static, Dynamic, Balanced };

// Symmetric reordering of the matrix, P A P^T, always computed on the graph of
// BLOCKS so a BSR operator keeps its dense blocks:
//   Natural  the matrix as generated or read
//   Rcm      reverse Cuthill-McKee, to bring the bandwidth down
//   Random   a seeded random permutation: the worst numbering, a baseline
//   Degree   blocks by increasing number of neighbouring blocks (stable), which
//            groups rows of similar length and does nothing for locality
enum class Reorder { Natural, Rcm, Random, Degree };

enum class SpmvAlgo { Default, FastSetup, Native, NativeMergePath };

std::string to_string(Format);
std::string to_string(Arith);
std::string to_string(IndexType);
std::string to_string(VectorLayout);
std::string to_string(Schedule);
std::string to_string(Reorder);
std::string to_string(SpmvAlgo);

bool from_string(const std::string&, Format&);
bool from_string(const std::string&, Arith&);
bool from_string(const std::string&, IndexType&);
bool from_string(const std::string&, VectorLayout&);
bool from_string(const std::string&, Schedule&);
bool from_string(const std::string&, Reorder&);
bool from_string(const std::string&, SpmvAlgo&);

std::vector<std::string> accepted_values(const std::string& axis);

}  // namespace slako