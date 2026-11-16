# Changelog

All notable changes are listed here, newest first. The result format
(`slako/result/v1`) and the experiment format (`slako/experiment/v1`) are
versioned separately from the code: a change to either that is not backward
compatible bumps its schema, not just the release number.

## Unreleased

**Fixed**
- The git commit in the provenance is now resolved when building, not when
  CMake configures, so it no longer goes stale after a commit. `-dirty` now also
  covers staged changes; `unknown` is reported when git is unavailable.

## 0.1.0 -- first release

A single-node SpMV benchmark platform on Kokkos and KokkosKernels.

**Measurement**
- Sweeps over `format` (CSR, BSR), `block_size`, `spmv_algorithm`, `arith`
  (fp64) and `reorder` (`natural`, `rcm`), from a YAML file, with constraints.
- One timed sample per repetition, median and MAD, `setup` measured and
  reported apart, two bandwidth bounds always emitted, useful-flops convention
  identical across formats.
- Every point verified on the device against a reference point of the sweep.
- JSON Lines output with the provenance (versions, compiler, flags, execution
  space, threads and placement, CPU, SLURM context) on every line. The hostname
  is deliberately not recorded.

**Kernels**
- `spmv`: KokkosKernels, CSR and BSR.
- `spmv_simd`: a hand-rolled `Kokkos::simd` CSR SpMV, to compare against it.
  Reports the SIMD width it ran with.

**Reordering**
- Reverse Cuthill-McKee, on the graph of blocks for BSR so blocks stay dense
  and aligned. Kernels keep vectors in the natural numbering, so a reordered
  point verifies against a natural one.

**Matrix sources**
- `dg_structured`: generated discontinuous-Galerkin operator on a structured
  grid.
- `fem_unstructured`: generated P1 finite-element Laplacian on a random
  Delaunay tetrahedral mesh (own Bowyer-Watson, no mesh dependency).
- `matrix_market`: any square MatrixMarket coordinate file (general or
  symmetric, real or pattern).

**Tooling**
- `slako_engine env | validate | expand | run`. `validate` rejects unknown keys,
  axes, axis values, kernels and matrix sources before anything is queued.
- Optional Python package `slako` to load result files and compute speedups.
- CI: Linux, gcc, Serial and OpenMP; formatting check; Python tests.

**Known limitations**
- Execution spaces validated: Serial and OpenMP. GPU backends are untested.
- Single node; no MPI.
- `fem_unstructured` is the pure-Neumann Laplacian (singular): for SpMV and
  ordering, not for solver studies. The mesh is Delaunay of the points plus a
  finite super-tetrahedron, so near the boundary it covers the point set's
  region only approximately.
- Reverse Cuthill-McKee runs sequentially on the host.
- `cpu_model` and `llc_bytes` can be unknown on platforms other than Linux and
  macOS.

Licence: CeCILL-B. Contributions require a `Signed-off-by` line.
