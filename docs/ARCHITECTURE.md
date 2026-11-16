# Architecture notes

Rationale for decisions that are not obvious from the headers, including the
ones that were deliberately *not* taken.

## Lean on KokkosKernels; own only the protocol

SLAKO writes no sparse container and no sparse kernel. `KokkosSparse::spmv`
dispatches on matrix type, so the CSR and BSR paths in `SpmvKernel` share one
body. What SLAKO owns is everything *around* the call: sweep expansion, the
timing protocol, cost models, verification, provenance, serialization.

The consequence: results are expressed in terms of a named upstream version,
which is what makes them actionable in an upstream issue. A framework with its
own hand-rolled SpMV can only report on itself.

## Block size is runtime, not a template parameter

`KokkosSparse::Experimental::BsrMatrix` carries its block dimension at runtime.
Templating on it would multiply instantiations and build time for no gain.
Together with fp64-only scope, this removes the need for compile-time dispatch
machinery entirely: the format branch is taken once per `run()`, around a full
SpMV, and is unmeasurable.

When reduced precision arrives, the extension point is an *arithmetic policy*
(`storage_t` / `compute_t` / `accum_t` / `slices`) rather than a scalar type.
Ozaki splitting is not a scalar: it is fp64 storage, lower-precision products
and a slice count. Modelling it as a scalar type forces every kernel to fork;
modelling it as a policy keeps one kernel body and lets the cost model count
`slices²` products honestly.

## Setup is measured, and reported separately

Format conversion and handle creation are excluded from kernel timing but not
discarded. Folding conversion into a single SpMV buries BSR; ignoring it
flatters BSR. Reporting both lets the reader apply the amortization model that
matches their application — for an iterative solver, a conversion amortizes
over hundreds of SpMVs.

Handles are built in `setup()` for the same reason: creating one inside `run()`
would put handle construction in the timed region. This is a common and very
misleading benchmark bug.

## Verification is not optional

Every point is compared against a reference configuration in the same sweep,
using a device-side relative 2-norm, and the reference must itself be part of
the sweep or `validate()` refuses the file. The failure mode being defended
against is a fast wrong kernel — the most damaging thing to publish.

## Reordering: kernels keep the natural numbering at the edges

Reordering is the only axis that breaks direct vector comparison: a kernel
running on `P A P^T` produces `y` in the permuted numbering. The axis was
present in the schema and in `run_id` before any non-trivial value existed, so
enabling `rcm` left earlier result files joinable.

Design, as implemented for `rcm` (CSR and BSR):

- `Operator::build(..., Reorder::Rcm)` computes the ordering on the host with
  `KokkosGraph::Experimental::graph_rcm` (a sequential algorithm), applies it
  to the matrix, and reports its cost as `reorder_time_s`, separately from the
  rest of setup.
- The ordering is computed on the graph of **blocks** (one vertex per block row
  of `block_size` rows) and expanded to rows, so a BSR block moves whole and
  stays dense and aligned: `fill_ratio` is unchanged by the reordering. For CSR
  `block_size` is 1 and this is the plain row graph. `graph_rcm` knows nothing
  about blocks -- it orders whatever symmetric graph it is handed -- so the
  block structure is entirely SLAKO's to supply. A per-row ordering of a block
  matrix would scatter the rows of each block and defeat the format; that is
  what this avoids.
- Kernels keep `x` and `y` in the **natural** numbering. In `setup()` they
  permute `x` once; `run()` works entirely on the permuted vectors; `result()`
  maps `y` back. So nothing about the permutation is inside the timed region
  (an application that reorders pays for it once, not per SpMV), and a
  reordered point verifies against the natural reference with no special case.
- The record carries `profile_bandwidth` (natural, in `matrix_stats`) and
  `profile_bandwidth_reordered`, so the before/after sits in one line.

A reordering only pays off when the input vector no longer fits in cache and
the numbering scatters its accesses. On a lexicographically numbered structured
grid the natural order is already near-optimal, so `dg_structured` cannot show
it. `fem_unstructured` exists for this: the P1 stiffness matrix of the Laplacian
on a random Delaunay tetrahedral mesh (own Bowyer-Watson implementation in
`io/Delaunay.cpp`, no mesh-generation dependency), with a real FEM spread of node
degrees (about 16 on average, 5 to 60 in practice) and a `numbering` parameter
(`random` or `lexicographic`). `experiments/rcm_reordering.yaml` uses it, sized
so that `x` exceeds the cache; on an M2 at 2 million nodes RCM gains 37-57 %,
and 15 % at 500 000 where `x` still nearly fits.

Limits of `fem_unstructured`, stated so they are not rediscovered: the operator
is the pure-Neumann Laplacian (singular, no boundary conditions or mass term),
fine for SpMV and ordering and unfit for a solver study; it carries one scalar
DOF per node, hence no natural blocks (the block-level ordering of BSR is
exercised on `dg_structured` in the tests); and the mesh covers the points'
region only approximately near the boundary, because the Delaunay construction
uses a finite super-tetrahedron (see `Delaunay.hpp`).

## JSON Lines, provenance on every line

Result files must survive being concatenated across machines with `cat`.
Per-line provenance is redundant but makes each record self-contained; a
header-based format loses its meaning the moment two files are joined.

`run_id` is FNV-1a over the canonical, sorted description of (experiment,
matrix, kernel, config) — deterministic across machines. It is what lets two
sites join their result files, and what lets CI diff a new run against a
reference run point by point.

## The cache flush that was removed

A software flush (write, then read-reduce over a buffer sized at 4× the LLC)
was implemented and left the SpMV time *lower* than without it, on a Xeon Gold
6226R. Neither variant could be shown to evict anything without external
instrumentation. Rather than keep a mechanism that measurably perturbs results
in an unexplained direction, the option defaults to off and the cache regime is
controlled by matrix size, with `working_set_bytes` and `llc_bytes` in every
record.

This is recorded here so the technique is not reintroduced without a
`perf stat` validation showing an actual change in LLC miss rate.

## Generated operators

`dg_structured` builds the sparsity pattern of a DG operator on a structured
grid from `(nx, ny, nz, p)` alone. It exists because a MatrixMarket export of a
realistic operator runs to gigabytes of text, cannot be committed, and costs
minutes of parsing per run.

Validated two ways against an exported `small_q1` (10x10x10, Q1): the five
structural statistics match exactly (rows, nnz, mean/min/max nnz per row,
profile bandwidth), and SpMV timings agree to within the measurement noise
across every block size tested.

It does not replace the real matrices for anything sensitive to coefficients --
a solver's iteration count is a property of the physics, not of the sparsity
pattern.

## Known open points

- The MatrixMarket reader lives in `KokkosSparse::Impl` — not a stable API. It
  is worth using rather than reimplementing, but it is isolated behind
  `MatrixSource` so a breakage touches one file.
- `BsrMatrix` is in `KokkosSparse::Experimental` as of 5.2.2: the API may move.
  The alias is confined to `Operator.hpp`.
- `BsrMatrix::nnz()` returns the number of *blocks*, not stored scalars.
  `Operator::build` multiplies by `b²`; a unit test asserts `fill_ratio == 1.0`
  on a block-diagonal fixture to catch a regression here.
- `SPMV_NATIVE_MERGE_PATH` is rejected by KokkosKernels for BsrMatrix; the V0
  experiment prunes that combination by constraint.
- The git SHA in provenance is resolved at *build* time (`cmake/GitSha.cmake`,
  run by the `slako_git_sha` target on every build). The generated header is
  rewritten only when it changes, so only `Provenance.cpp` is recompiled. The
  `-dirty` suffix covers tracked files (staged or not) against `HEAD`;
  untracked files are ignored, and `unknown` means no git was available.
- `_SC_LEVEL3_CACHE_SIZE` (`Provenance.cpp`, `Runner.cpp`) is a glibc extension,
  absent on other libcs (macOS's, for one). Guarded behind `#ifdef`; on a libc
  where it is missing, `llc_bytes` reports 0 (already the documented value for
  "undeterminable") and the flush buffer falls back to its fixed 256 MiB
  default. Linux (x86_64 and aarch64) is the target platform; macOS is
  supported for development only, so this keeps a non-Linux build compiling
  rather than promising cache-size detection it cannot deliver there.

## Extension points not yet used

`KokkosSparse::spmv` has an overload taking an explicit `ExecutionSpace`
alongside the handle. V0 uses the default space only, but that overload is the
entry point for concurrent streams or multiple execution spaces.