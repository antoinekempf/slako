# Changelog

All notable changes are listed here, newest first. The result format
(`slako/result/v1`) and the experiment format (`slako/experiment/v1`) are
versioned separately from the code: a change to either that is not backward
compatible bumps its schema, not just the release number.

## Unreleased

**Added**
- HIP is a validated execution space (AMD MI250X and MI300A). Records carry `gpu_model` and
  `hsa_xnack`; `--threads` is refused on a GPU build.
- `format: bell`, block ELLPACK, with two kernels: `spmv_bell` (one thread per row) and
  `spmv_bell_team` (teams of `params: {team_cells: N}` block rows sharing their `x` entries
  through scratch memory). `experiments/gpu_block_ell_dg.yaml`.
- `dg_structured` takes `basis: pk`, the full-degree basis: blocks of 4 (P1), 10 (P2).
- Constraints can name the matrix, under the key `matrix`.

**Fixed**
- Compiled for HIP, every kernel or matrix source registered in one file created the last
  one of that file: records could be labelled with a kernel that did not run. Host builds
  were not affected.
- Bandwidth fractions (`bw%`) are over the larger of the read and triad bandwidths, not
  the read one alone, which a GPU reduction measures well below what an SpMV reaches.
- KokkosKernels' BSR SpMV in mixed precision does not compile on a GPU: that point is
  refused there, with the reason.

**Changed**
- `SpmvKernel` is compiled as one file per type combination, in parallel.

**Added (host kernels and measurement)**
- `spmv_bsr_simd`: a hand-rolled BSR SpMV with explicit `Kokkos::simd`. `setup()` repacks
  every block column-major (timed, reported as `repack_time_s`, never inside `run()`), so
  that one block column is a contiguous SIMD load multiplied by one broadcast entry of `x`:
  SIMD across the rows of a block, one accumulator per block column, no gather and no
  horizontal reduction per block. Block sizes 2, 4, 8 and 16, with a SIMD width that
  divides the block size; `fp64`, `fp32` and `mixed`; the `schedule` axis.
  `params: {abi: scalar}` runs the same layout and loop on one lane, to separate what the
  SIMD width brings from what the layout brings. Records `block_layout`, `simd_abi`,
  `simd_width`. `experiments/v1_*.yaml`, `experiments/v3_*.yaml`.
- Unpreconditioned conjugate gradient with a fixed iteration count (`params: {iters: N}`,
  20 by default, no early exit), from `x = 0` on every run, as four kernels that differ
  by their SpMV only: `cg_csr` and `cg_bsr` (KokkosKernels), `cg_bsr_simd` and
  `cg_bsr_scalar` (the loop of `spmv_bsr_simd`, native and scalar ABI). The BLAS-1
  operations are shared and deliberately unfused (`cg_blas1: unfused`). The cost model
  is the SpMV's plus 12 vector passes per iteration. Records `cg_iters` and
  `cg_rel_residual` (the recursive residual after the last run). CG needs an SPD
  operator, such as `dg_structured`; verify it against `cg_csr`, not `spmv`.
  `experiments/v4_*.yaml` to `v8_*.yaml`.
- `schedule` axis (`static`, `dynamic`, `balanced`) for the hand-rolled kernels (`spmv_simd`,
  `spmv_sell`, `spmv_sell_simd`): how rows (or slices) are shared between threads. A plain
  parallel loop gives every thread the same number of rows, so on a matrix with a few enormous
  rows (a power-law graph) a few threads hold most of the work; `balanced` cuts contiguous parts
  of about equal stored entries, eight per thread, and hands them out dynamically. Every record
  reports `static_imbalance`, how unbalanced the equal-rows split is on this matrix at this
  thread count, a structural figure readable without any timing. KokkosKernels' `spmv` chooses
  its own schedule and refuses anything but `static`. `experiments/load_balance.yaml`.
- The cost of timing a run (a timer read and a fence) is measured once per run, recorded
  (`timing.timer_overhead_s`) and compared with every sample: a point where it is over 5% is
  `notes.short_kernel`, marked `!` in the table and counted in a warning at the end of the run.
  `measure.batch` times several back-to-back runs per sample to amortise it, and `batch: auto`
  picks the count per point so the timing is at most 2% of a sample. Off by default: one run
  per sample, as before.
- `arith: mixed`: the matrix values stored in float, `x`, `y` and the sums in double. An
  SpMV mostly reads the matrix, so this cuts most of fp64's traffic while rounding only
  the matrix entries, once; unlike fp32 it keeps the vectors and the accumulation at full
  precision. On every kernel and format; the cost model counts 4 bytes per matrix value
  and 8 per vector entry. The one combination refused is KokkosKernels' BSR SpMM (several
  vectors), whose block GEMM cannot mix types. Verified against fp64 with the fp32
  tolerance. The matrix type is a third template parameter (`Value`), the kernels are
  dispatched through a factory per kernel, and the SIMD kernels convert values on load.
- Three generated matrix families that push the sparse formats in opposite directions:
  `stencil` (a regular 3D/2D/1D grid, face or box, 7 to 27 entries a row), `rmat` (a
  power-law graph with hubs and empty rows) and `block_random` (dense blocks at random
  block columns, for BSR without the DG grid structure). Reproducible from the YAML,
  nothing to download; `experiments/matrix_families.yaml` compares the formats on them.
- ELLPACK and SELL storage is refused, with the numbers, when it would take more than 80%
  of the physical memory (`SLAKO_MAX_STORAGE_BYTES` overrides). ELLPACK on a power-law
  graph asks for hundreds of times the matrix: an R-MAT of scale 17 needed 15.6 GB on a
  17 GB machine, which ran, swapping, until this check.
- A 95% confidence interval of the median time in every record (`derived.time_ci95_lo_s`,
  `_hi_s`, `ci95_rel_halfwidth`, `ci95_coverage`, and a `ci95%` console column): the
  interval between two order statistics, which assumes nothing about the skewed
  distribution of the times and whose coverage is exact (checked empirically on an
  exponential distribution). With fewer than six samples it says it is short of 95%.
- `measure.target_ci` and `measure.max_repetitions`: keep measuring past `repetitions`
  until the median is known to a chosen fraction (`0.02` for +-2%), or until the maximum
  or the timeout. `notes.stop_reason` records which one ended the measurement. Off by
  default: nothing changes unless an experiment asks.
- A memory-bandwidth ceiling, measured at the start of every run at the run's thread
  count and recorded in every point (`bandwidth`: `read_gbps`, `triad_gbps` as STREAM
  counts it, the array size and the threads), with `derived.read_bw_fraction_lo/hi`,
  the share of it that a point's two traffic models reach, and a `bw%` column in the
  console table. Measured again at the end, with a warning if the machine moved by
  more than 10%. `measure.bandwidth` and `measure.bandwidth_array_mib` control it;
  `slako_engine bandwidth` prints it. The read figure uses blocks of independent
  additions: a plain running sum is limited by the latency of one addition and
  measured 5 GB/s on a core that moves 49.
- `slako_engine run exp.yaml --threads 1,2,4,8`: the experiment once per thread count,
  each in a process of its own (Kokkos fixes its thread count at start-up), all
  appending to the same result file, told apart by `provenance.concurrency`.
  `OMP_NUM_THREADS` is set and, unless the user chose, `OMP_PROC_BIND=spread` and
  `OMP_PLACES=threads`. `--thread-rounds N` makes N passes over the list in seeded
  random orders so that a thread count does not always run at the same moment of the
  machine's life. A Serial build accepts only `--threads 1`.
- `slako.aggregate.strong_scaling`: speedup and parallel efficiency per point and
  thread count, from medians over the passes, per machine.

## 0.2.0 -- 2026-11-17

A wider space to sweep (value and index widths, several right-hand sides, two more
sparse formats, more orderings), a measurement protocol that no longer lets the
order of the axes or a drifting machine pass for an effect, and a verification that
cannot pass by omission.

**Compatibility.** `slako/result/v1` and `slako/experiment/v1` are unchanged:
records gain fields and experiments gain optional keys, so a 0.1.0 result file
reads as before and a 0.1.0 experiment runs as before. Two behaviours do change:
points now run in a shuffled order by default (`order: sequential` gives the old
one back), and a result whose size differs from the reference's fails its point
instead of being recorded as verified. The public C++ headers changed too: `Operator`
is now an alias of `OperatorT<double, int>`, `RunContext` gained fields, and a
kernel asked for a non-default `arith`, `index_type` or `num_vectors` must report it
or refuse it (see `CONTRIBUTING.md`).

**Fixed**
- Verification could not fail by omission, but it could pass by it: a result whose
  size differed from the reference's was compared as nothing and recorded as
  `performed: false, passed: true`. A wrong size now fails the point, and `passed`
  is true only when the comparison was made and within tolerance.
- `verify.reference` can name the `kernel`, so the reference of an experiment with
  several kernels no longer depends on the order they are listed in.
- The git commit in the provenance is now resolved when building, not when
  CMake configures, so it no longer goes stale after a commit. `-dirty` now also
  covers staged changes; `unknown` is reported when git is unavailable.

**Changed**
- Points now run in a seeded random order by default (`measure.order: shuffled`,
  `measure.order_seed`), matrices staying grouped; `order: sequential` gives the
  order of the axes back. Run in axis order, a drift of the machine over time is
  indistinguishable from an effect of the last axis. The records are the same,
  only their order in the file differs. The shuffle uses only the raw output of
  `std::mt19937_64`, so it is the same order on every platform.

**Added**
- Every record carries an `environment` block describing the CPU's actual speed
  over the point's measurement. A **measured** clock probe (a fixed, dependent,
  single-threaded piece of work, timed before the warmup and after the last
  repetition) gives `clock_probe_before`, `clock_probe_after` and
  `clock_probe_drift_pct`: it follows the effective clock whatever slowed it,
  on every platform. The OS-reported power source, low-power mode, Linux
  cpufreq governor and macOS thermal speed limit sit beside it as context.
  `slako_engine run` warns before a sweep if the OS reports a power-saving
  state, and after it if the probe rates spread more than 10%; `slako_engine
  env` prints the current state. `slako.aggregate.flag_unsteady` marks, in
  Python, the points measured on a machine that was not steady, with a reason.
- `measure.rounds`: run the whole sweep N times, each in its own order. Every
  record carries its `round`, and every record its `timestamp_utc` and
  `sweep_elapsed_s`, to put it on the timeline of the run.
- `arith` axis: `fp32` next to `fp64`. The matrix is still read or generated in
  fp64 and converted when the operator is built; `x` is drawn in fp64 and
  converted so an fp32 point and the fp64 reference see the same vector. fp32
  points are verified against `verify.rel_2norm_tol_fp32` (default `1e-4`).
- `index_type` axis: `int32` or `int64`, for the column indices and the row
  offsets together. It changes the traffic of the same matrix; it does not
  lift the 32-bit size limit of the matrix sources.
- The cost model follows the widths of the operator that ran, and `notes`
  carries `arith` and `index_type`. `spmv_simd` also reports `simd_gather`
  (`native` for fp64, `emulated` for fp32: Kokkos 5.2.2 has no usable fp32
  gather on AVX2).
- A kernel asked for a non-default `arith`, `index_type` or `num_vectors` that
  does not report it fails the point instead of mislabelling its numbers.
- `num_vectors` axis (SpMM, `Y = A X` with that many columns) and
  `vector_layout` (`left` column-major, `right` row-major) for `spmv`,
  `spmv_simd` and `spmv_sell`, the last two in one pass over the matrix like
  KokkosKernels' CSR SpMM (`sell_c * num_vectors` at most 1024 for SELL, at most
  16 vectors for `spmv_simd`). One vector keeps the previous rank-1 path. Column 0
  is compared with the single-vector reference; the other columns are checked
  against the kernel's own single-vector path on the same operator, and a wrong
  column fails the point. The cost model counts the matrix once and x and y per
  vector.
- `reorder` values `random` (a seeded random permutation, the same on every
  platform, a baseline for `rcm`) and `degree` (block rows by increasing
  degree, stable). Both work on the graph of blocks like `rcm`, for CSR and BSR;
  `random` reports its seed as `reorder_seed`.
- `spmv_sell_simd`: SELL-C-sigma walked with explicit `Kokkos::simd` (one SIMD
  accumulator per group of `width` rows of a slice; contiguous value loads and
  `x` gathers), to set against `spmv_sell`'s scalar loop. Needs `sell_c` to be a
  multiple of the SIMD width; one vector. Reports `simd_width` and `simd_gather`.
  The SIMD helpers are now shared with `spmv_simd`.
- `format: ell`, plain ELLPACK through KokkosKernels' own single-slice
  `SellMatrix`, run by `spmv`. Its SpMV is rank-1 only and has no algorithm
  choice, so `num_vectors` > 1 and any `spmv_algorithm` but `default` are
  refused rather than ignored. Reports `ell_width`.
- `format: sell`, SELL-C-sigma, with `sell_c` (slice height, 1 to 64) and
  `sell_sigma` (sorting window), run by a new hand-rolled `spmv_sell` kernel
  (KokkosKernels 5.2.2 only has a single-slice ELLPACK). Padding is counted in
  `stored_values` and `fill_ratio` and as traffic, not as flops. `spmv` refuses
  `sell`. Reports `sell_c`, `sell_sigma` and `sell_slices`.
- A constraint's `when` and `require` values may be lists ("any of these"), as in
  `require: {kernel: [spmv_sell, spmv_sell_simd]}`; a scalar keeps its meaning.
- Constraints can name the kernel (`when: {kernel: spmv_sell}`), so a format
  only one kernel can run is pruned for the others instead of failing at run
  time.
- Four example experiments: `experiments/precision_and_index_width.yaml`,
  `experiments/spmm_num_vectors.yaml`, `experiments/spmm_hand_rolled_kernels.yaml`
  and `experiments/sell_c_sigma.yaml`. Each was run at its real size to check that
  it completes and verifies; none was timed on a stable machine.
- The console table has `arith`, `index`, `nv`, `layout` and `sell` (C/sigma)
  columns.

**Known limitations**
- Execution spaces validated: Serial and OpenMP. GPU backends are untested.
- Single node; no MPI.
- The SIMD kernels (`spmv_simd`, `spmv_sell_simd`) are scalar loops on a Kokkos built
  without an architecture flag (`simd_width: 1` in the record). They were run on
  NEON and compiled, not run, for x86 AVX2.
- The clock probe is a relative figure and measures the core clock, not memory
  bandwidth; a core held down for a whole sweep shows no drift inside any point (the
  OS fields and `flag_unsteady` are what notice it).
- `index_type: int64` is a traffic study: the matrix sources still build matrices
  with 32-bit indices.
- `spmv_sell` takes `sell_c` up to 64; `spmv_sell_simd` takes one vector and a
  `sell_c` that is a multiple of the SIMD width; ELLPACK (`ell`) is rank-1 only and
  has no algorithm choice, being KokkosKernels' own.
- A BSR block size of 2 was seen much slower than its neighbours in Serial on Apple
  Silicon. The cause is not established (it was not re-measured on a machine with a
  steady clock), so no conclusion about KokkosKernels' BSR kernel is drawn here.
- `fem_unstructured` is the pure-Neumann Laplacian (singular): for SpMV and
  ordering, not for solver studies.
- Reverse Cuthill-McKee runs sequentially on the host.
- `cpu_model` and `llc_bytes` can be unknown on platforms other than Linux and
  macOS.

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
