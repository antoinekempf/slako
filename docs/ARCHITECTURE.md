# Architecture notes

Rationale for decisions that are not obvious from the headers, including the
ones that were deliberately *not* taken.

## Lean on KokkosKernels; own only the protocol

SLAKO writes a sparse container or kernel only where KokkosKernels has none to compare with
(the sections below say which and why). `KokkosSparse::spmv`
dispatches on matrix type, so the CSR and BSR paths in `SpmvKernel` share one
body. What SLAKO owns is everything *around* the call: sweep expansion, the
timing protocol, cost models, verification, provenance, serialization.

The consequence: results are expressed in terms of a named upstream version,
which is what makes them actionable in an upstream issue. A framework with its
own hand-rolled SpMV can only report on itself.

## Block size is runtime; value and index widths are compile-time

`KokkosSparse::Experimental::BsrMatrix` carries its block dimension at runtime.
Templating on it would multiply instantiations and build time for no gain: the
format branch is taken once per `run()`, around a full SpMV, and is
unmeasurable.

The value type and the index type are different: KokkosKernels' matrix and
handle types carry them, so `arith` (fp64, fp32) and `index_type` (int32, int64)
are template parameters. `OperatorT<Scalar, Index>` (and, for mixed precision, a `Value` type) and the kernels
(`SpmvKernel<Scalar, Index, Value>`, `SimdSpmvKernel<...>`) are templates, the
four combinations are instantiated explicitly (`Operator.cpp`), and
`Operator` remains the fp64/int32 alias. Because the registry creates a kernel
by name before the point's configuration is known, what it registers is a
`TypeDispatchedKernel` that picks the instantiation in `setup()` and forwards
the rest: one extra virtual call per `run()`, around a full SpMV.

Three decisions follow from the host ground truth staying fp64 with 32-bit
indices (`MatrixBundle`):

- `Operator::build` converts values and indices, and that is counted in
  `conversion_time_s`.
- `x` is drawn in fp64 and converted, and `Kernel::result()` is always fp64, so
  every point is compared with the same reference in the same type.
- Index width is a traffic study, not a capacity feature: sources still build
  32-bit-indexed matrices.

## SELL-C-sigma is SLAKO's own, on its own kernel

KokkosKernels 5.2.2 has a `SellMatrix`, but it holds a single slice (its
constructor rejects `rows_per_slice < nrows`, with a comment saying proper
slicing is not supported yet): it is plain ELLPACK, padded to the longest row of
the whole matrix, with no sorting and a generic CPU loop. So there is no
multi-slice SELL SpMV to wrap, and `format=sell` is built by SLAKO
(`OperatorT::sell_t`) and run by its own `spmv_sell` kernel. `spmv` refuses
`sell` explicitly rather than treat it as BSR.

What KokkosKernels does have is the one-slice limit, plain ELLPACK, and SLAKO
exposes it as `format: ell` on `spmv` (through `KokkosSparse::Experimental::spmv`,
which takes no handle and no algorithm and only rank-1 vectors: the format refuses
`num_vectors` > 1 and any `spmv_algorithm` but `default` instead of ignoring them).
It uses KokkosKernels' conventions: column by column, padding with an index of
-1 and a value of 0. It is the point on the way from CSR to SELL where nothing is
sorted and the whole matrix is one slice, so on a matrix with uneven rows it shows
what the slicing and the sorting are for.

Layout: slice `s` holds `C` rows column by column (entry `j` of slice row `r` at
`slice_offsets(s) + j*C + r`), so for each column the `C` values are contiguous
and the matching `x` entries are a gather. A slice is padded to its longest
row; the padding is explicit zeros whose column is the row's last real column,
so the kernel needs no branch and a padded entry touches no new part of `x`. The
last slice is padded to `C` rows. `sigma` sorts rows by length inside windows
before slicing; the kernel then writes `y(row_of_slot(slot))`, so the indirect
write is part of the timed kernel, as in any SELL-C-sigma SpMV that returns `y`
in the matrix's own numbering.

The cost model counts padding as traffic (`stored_values` includes it) and not
as work (`flops` stays `2 * nnz`), so a padded format is penalised the way a
padded BSR block is. The row permutation is counted only when `sigma` > 1.
`spmv_sell` takes one vector and `block_size` 1, and composes with the
symmetric `reorder` axis (SELL is built from the reordered matrix).

`spmv_sell_simd` is the same loop with explicit `Kokkos::simd`: a slice is
`C / width` SIMD accumulators; per column of the slice each group is one load of
contiguous values and one gather of `x`, as in `spmv_simd`, and the row sums are
placed through the permutation (with `sigma` > 1) at the end. It needs `C` to be a
multiple of the SIMD width and takes one vector. It shares the SIMD helpers
(`kernels/SimdUtil.hpp`) with `spmv_simd`, including the emulated gather for fp32.
Its `simd_width` record says what the build actually gave: **1 on a Kokkos built
without an architecture flag**, which is what the default installs here are, and
then it is a scalar loop under another name.

`C` is limited to 64 (a fixed array of partial sums per slice). The kernel is
plain Kokkos and gives the right answer on a GPU, but one thread there takes a whole
slice, which is a layout for SIMD units: its GPU timings say little.

## The SIMD BSR kernel repacks its blocks

KokkosKernels stores a BSR block row-major. Vectorising that across a block row
means a horizontal reduction per block, or a gather. `spmv_bsr_simd` instead
repacks every block column-major once, in `setup()`, so that one block column is
a contiguous SIMD load and the product is `acc[c] += column_c * broadcast(x_c)`:
one accumulator per block column, independent FMA chains, summed once per block
row. With 8x8 fp64 blocks on a 512-bit machine one column is one register. The
repack is part of the optimisation, so it is measured (`repack_time_s`) but never
timed with the SpMV, and it runs over the same static split as the SpMV so that
pages are first touched by the thread that reads them. The loop lives in
`kernels/BsrSimdCore.hpp`, shared with the CG kernels. `abi: scalar` instantiates
it with Kokkos' 1-lane SIMD type: same layout, same loop, no SIMD, which isolates
what the width brings.

## Block ELLPACK is a GPU layout

BSR saves the column indices but stores its values block after block, so on a GPU with
one thread per row neighbouring threads read values a block row apart. ELLPACK has the
regular access but one index per value. `format: bell` (`OperatorT::bell_t`) has both: one
index per block, and the values column by column over the whole matrix, entry (r, c) at
`r + c * num_rows`. KokkosKernels 5.2.2 has no such format, so it is SLAKO's own, with
its own kernels; `spmv` refuses it.

- `spmv_bell` gives each row to one thread. One thread per block row was tried first,
  outside SLAKO: on an MI250X it was 2.4 times slower for blocks of 10.
- `spmv_bell_team` lets a team of block rows copy the `x` entries it needs to scratch
  memory once, since the rows of a block row read the same ones. The best team size
  depends on the device, hence a parameter; it is a separate name because an experiment
  takes each kernel once.
- The loop over a block's columns has a compile-time bound for the usual DG blocks and a
  runtime one otherwise, reported as `block_unrolled`. This is the one place where the block
  size is a template parameter: here SLAKO owns the inner loop.

It pads every block row to the longest one: right for a DG operator on a grid, where only
boundary cells pad, wrong for an irregular matrix.

## Registration goes through a named function

`SLAKO_REGISTER` wraps the lambda it is given in a function named after the line. Handing
the lambda itself to the registry is wrong when compiling for HIP: clang (17 and ROCm 6.4)
gives every lambda written at namespace scope in one file the same symbol, so every name
registered in that file created the last class, with no error and records labelled with a
kernel that had not run. `test_core` registers two classes in one file for that reason.

## SpmvKernel is one file per type combination

`SpmvKernel` instantiates all of KokkosKernels' SpMV for six combinations of types, which
took more than ten minutes in one file with a GPU compiler. `SpmvKernelImpl.hpp` holds the
implementation, and CMake generates one source file per combination from
`SpmvKernelInst.cpp.in`. A new combination goes in the list in `CMakeLists.txt` **and** in
the `extern template` declarations of `SpmvKernel.hpp`.

## CG compares SpMVs, not solvers

`cg_csr`, `cg_bsr`, `cg_bsr_simd` and `cg_bsr_scalar` are one class
(`CgKernel`) parametrised by an SpMV policy; the BLAS-1 part (`kernels/CgBlas.hpp`)
is the same plain Kokkos loops for all, unfused, so the four differ by the SpMV
only. The iteration count is fixed and there is no convergence test, so every
run does the same work, which is what a timing needs. It is not a solver study:
no preconditioner, no restart, and the iterate is verified against `cg_csr`'s.

## SpMM is a path of each kernel, not a kernel

`num_vectors` > 1 makes `spmv` hand KokkosKernels rank-2 views, and `spmv_simd`
and `spmv_sell` run their own multi-vector loops. A single vector keeps the
rank-1 path every kernel always had, so results recorded before the axis existed
stay comparable. The layout of the views is a runtime choice (`vector_layout`)
over a compile-time view type, hence the small `MultiVectorPath` interface with
one implementation per layout, and `MultiVectorBuffers`, which owns X and Y (and
their permuted copies), draws column `j` from `seed + j` and does the column
checks for all three.

The two hand-rolled kernels make **one pass** over the matrix, like KokkosKernels'
CSR SpMM, so the cost model's "matrix once" holds for them. That is what bounds
them: `spmv_sell` keeps one partial sum per (row of a slice, vector), hence
`sell_c * num_vectors <= 1024`; `spmv_simd` keeps one SIMD accumulator per vector,
hence at most 16, and its gather indexes X as one flat array (`col * num_vectors`
row-major, `col + q * ncols` column-major), so that product has to fit the index
type. A bound is refused at `setup()`, not overrun.

Two conventions to keep in mind when reading SpMM numbers. First, the cost
model counts the matrix once and x and y `num_vectors` times (`flops` scale with
the count), so `GFLOP/s` is useful work per second and `GB/s` stays comparable
with the single-vector figures. Second, verification: the reference has one
column, so column 0 of Y is compared with it and the other columns are checked
inside the kernel, untimed, against that kernel's own single-vector path on the
same operator (on the operator's own numbering, so a reordered point is covered
too).

Mixed precision (`arith: mixed`) is what did not fit a single scalar type: the matrix
values in float, `x`, `y` and the sums in double. It is a third type parameter, the
type of the matrix **values**, next to the scalar of the vectors (and so of the
accumulation) and the index: `OperatorT<Scalar, Index, Value = Scalar>`, and the kernels
likewise. The kernels' loops multiply a float value by a double `x` and accumulate in
double without being written differently; the SIMD kernels convert a SIMD block of values
to the vectors' precision when they load it (`load_values`). The dispatch is a small
factory per kernel, one `make<S, I, V>()` for the three precisions, which avoids a
template-template parameter with defaults that older compilers reject. The cost model
counts the matrix values and the vectors separately (4 and 8 bytes).

KokkosKernels accepts a float matrix with double vectors for its CSR, ELLPACK and rank-1
BSR SpMV (checked by running them against an fp64 reference), but not for its BSR SpMM:
its block GEMM instantiates one value type. That combination is refused with the reason.

Ozaki splitting, still planned, is not a scalar either: it is fp64 storage,
lower-precision products and a slice count. The next step there is an *arithmetic policy*
(`storage_t` / `compute_t` / `accum_t` / `slices`) rather than another type parameter, so
that the cost model can count `slices²` products honestly.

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

Design, as implemented for `rcm`, `random` and `degree` (CSR and BSR):

- `Operator::build(..., reorder)` computes the ordering on the host, applies it
  to the matrix, and reports its cost as `reorder_time_s`, separately from the
  rest of setup. `rcm` uses `KokkosGraph::Experimental::graph_rcm` (a sequential
  algorithm). `random` is a Fisher-Yates shuffle seeded with the sweep point's
  `seed` (reported as `reorder_seed`), built only on the raw output of
  `std::mt19937_64`, which the standard specifies, so the permutation is the
  same on every platform; `std::shuffle` and `std::uniform_int_distribution`
  are implementation-defined and are not used. `degree` is a stable sort of the
  block rows by their number of neighbouring blocks.
- The three do different jobs. `rcm` is the one meant to help: it lowers the
  bandwidth. `random` is the worst numbering and a baseline to measure `rcm`
  against, whatever the natural one happens to be. `degree` leaves locality to
  chance and groups block rows of similar length: it is for what depends on row
  length (SIMD, padded formats), not for the cache.
- The ordering is computed on the graph of **blocks** (one vertex per block row
  of `block_size` rows) and expanded to rows, so a BSR block moves whole and
  stays dense and aligned: `fill_ratio` is unchanged by the reordering. For CSR
  `block_size` is 1 and this is the plain row graph. `graph_rcm` knows nothing
  about blocks -- it orders whatever symmetric graph it is handed -- so the
  block structure is entirely SLAKO's to supply, and `random` and `degree` do
  the same. A per-row ordering of a block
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