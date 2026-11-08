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

## Why the reordering axis is frozen rather than absent

Reordering is the only axis that breaks direct vector comparison: `y` comes
back permuted, so verification must carry the permutation and undo it. That is
the first real complication of the pipeline, and it belongs after the
measurement loop is known to be correct. The axis is nevertheless present in
the schema and in `run_id`, so enabling `rcm` later leaves earlier result files
joinable. `profile_bandwidth` is computed today for the same reason: when RCM
lands, the before/after comparison already exists on archived runs.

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
- The git SHA in provenance is captured at *configure* time, not build time, so
  it goes stale after a few commits without reconfiguring.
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