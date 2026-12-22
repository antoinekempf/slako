# Writing an experiment

An experiment is one YAML file. It names the matrices, the kernels and the
**axes** to sweep; SLAKO measures the cartesian product of the axes, minus what
the constraints prune, and writes one record per point.

```bash
./build/slako_engine validate my.yaml   # parse and check; allocates nothing
./build/slako_engine expand   my.yaml   # print every point that would run
./build/slako_engine run      my.yaml   # measure
```

Run `validate` and `expand` before queuing a sweep on a shared machine: they
catch a wrong key, kernel or axis value, and show the exact points and their
`run_id`s, in order.

**The parser rejects what it does not recognise** -- an unknown key anywhere, an
unknown axis, an unknown axis value, a kernel or matrix source that is not
registered -- and says what it would have accepted. A typo must fail loudly
rather than run a different experiment from the one you wrote
(`repetitons: 300` silently measuring with the default).

## Shipped experiments

| file | what it answers |
|---|---|
| `experiments/v0_spmv.yaml` | CSR versus BSR, across block size, on a DG-Q3 operator |
| `experiments/precision_and_index_width.yaml` | what fp32 values and 32-bit indices buy, for CSR and BSR, against the bandwidth model |
| `experiments/spmm_num_vectors.yaml` | how throughput moves with the number of right-hand sides and the layout of the multi-vectors, for CSR and BSR |
| `experiments/load_balance.yaml` | static, dynamic and nnz-balanced sharing of rows between threads on a power-law graph with its hubs first, with `--threads` |
| `experiments/matrix_families.yaml` | what padding costs on a regular grid and on a power-law graph: CSR, ELLPACK and SELL-C-sigma on stencils and R-MAT |
| `experiments/sell_c_sigma.yaml` | what SELL-C-sigma padding costs and what sorting buys back, against CSR and plain ELLPACK, on an unstructured FEM operator |
| `experiments/spmm_hand_rolled_kernels.yaml` | SpMM on `spmv`, `spmv_simd` and `spmv_sell` across the vector count and the layout of X and Y, on an unstructured FEM operator |
| `experiments/v1_bsr_simd_dg_p1.yaml` | KokkosKernels' BSR 8x8 SpMV against the hand-rolled `spmv_bsr_simd`, on DG-Q1 operators across the cache regime |
| `experiments/v1_bsr_scalar_dg_p1.yaml` (and `_rounds`) | the same with `spmv_bsr_simd` on the scalar ABI: what the layout brings without SIMD |
| `experiments/v3_csr_simd_dg_p1.yaml` (and `_rounds`) | `spmv` on CSR and BSR, `spmv_simd` on CSR and `spmv_bsr_simd` on BSR, side by side on DG-Q1 |
| `experiments/v4_cg_dg_p1.yaml` | 20 CG iterations with the KokkosKernels SpMV, CSR against BSR 8x8 |
| `experiments/v5_cg_simd_dg_p1.yaml`, `v6_cg_simd_rounds.yaml` | the same with `cg_bsr_simd` added (V6: in three rounds) |
| `experiments/v8_cg_scalar_rounds.yaml` | `cg_csr`, `cg_bsr`, `cg_bsr_simd` and `cg_bsr_scalar` on the two largest DG-Q1 meshes, in rounds |
| `experiments/gpu_spmv_dg_q1.yaml` | the formats of KokkosKernels on a GPU: CSR, ELLPACK and BSR 8x8 on DG-Q1, in fp64, fp32 and mixed precision |
| `experiments/gpu_block_ell_dg.yaml` | block ELLPACK, flat and in teams, against CSR, ELLPACK and BSR (default and native algorithms) on a GPU, for blocks of 4, 8 and 10 |
| `experiments/rcm_reordering.yaml` | what a reverse Cuthill-McKee ordering buys, on an unstructured FEM operator, from a random and from a sweep numbering |

All are meant as templates. Read their comments: they explain the choice of
sizes, which matters (a result about the cache regime depends on whether the
vector fits in cache).

## Reference

```yaml
schema: slako/experiment/v1      # required; the only accepted value
name: my_experiment              # required; names the output file and is part of run_id
description: >                   # free text, not interpreted
  What this experiment is for.

matrices:                        # at least one
  - id: gen_q3_16                # unique; appears in every record and in run_id
    source: dg_structured        # a registered matrix source, see below
    params: {nx: 16, ny: 16, nz: 16, p: 3}   # interpreted by the source
    tags: {physics: diffusion}   # free labels, not interpreted

kernels:                         # at least one
  - spmv                         # a registered kernel, by name
  - name: spmv_simd              # or with its own parameters
    params: {}                   # interpreted by the kernel, never by the engine

axes:                            # the sweep; every axis is a list of values
  format: [csr, bsr]
  block_size: [1, 2, 4, 8]
  spmv_algorithm: [default]
  arith: [fp64]
  reorder: [natural, rcm]

constraints:                     # prune combinations that make no sense
  - when:    {format: csr}
    require: {block_size: 1}

measure:
  warmup: 10                     # discarded invocations before measuring
  repetitions: 50                # minimum number of timed samples
  min_time_s: 0.0                # ...and keep going until this much time has been spent
  timeout_s: 120                 # per point; the point is recorded as truncated
  statistic: median              # median (default) or min
  flush_cache: false             # software cache flush; see docs/ARCHITECTURE.md first
  order: shuffled                # shuffled (default) or sequential: see "Order and rounds"
  order_seed: 20260825           # seed of the shuffle
  rounds: 1                      # run the whole sweep this many times, each in its own order
  target_ci: 0.0                 # keep measuring until the 95% CI of the median is this tight (0.02 = +-2%); 0 = off
  max_repetitions: 1000          # ...but no more samples than this (only when target_ci is set)
  batch: 1                       # runs timed together per sample; `auto` keeps the timing under 2% of a sample
  bandwidth: true                # measure the machine's memory-bandwidth ceiling first (~1 s)
  bandwidth_array_mib: 0         # size of each array in MiB; 0 picks it from the cache size

verify:
  enabled: true
  reference: {format: csr, block_size: 1, spmv_algorithm: default,
              arith: fp64, reorder: natural}
  rel_2norm_tol: 1.0e-12         # used for fp64 points
  rel_2norm_tol_fp32: 1.0e-4     # used when the point or the reference is fp32 (optional)

output:
  dir: results                   # relative to where you run slako_engine
```

### Axes

Every axis value is read as a string; `block_size: [4]` and `["4"]` are the same.

| axis | values | notes |
|---|---|---|
| `format` | `csr`, `bsr`, `sell`, `ell`, `bell` | `sell` is SELL-C-sigma (sliced ELLPACK), run only by the `spmv_sell` kernel: KokkosKernels' `spmv` refuses it. `ell` is plain ELLPACK (every row padded to the longest row of the matrix), KokkosKernels' own single-slice `SellMatrix`, run by `spmv`; its SpMV has no algorithm choice and is rank-1 only, so it needs `spmv_algorithm: default` and `num_vectors: 1`. Both need `block_size` 1. `bell` is block ELLPACK, SLAKO's own storage: dense blocks with one column index each like `bsr`, every block row padded to the longest one, values stored column by column over the whole matrix like `ell`. It is run by `spmv_bell` and `spmv_bell_team` only. The padded formats are refused, with the numbers, if their storage would take more than 80% of the physical memory (ELLPACK on an irregular matrix can ask for hundreds of times the matrix); `SLAKO_MAX_STORAGE_BYTES` sets the limit yourself |
| `sell_c` | 1 to 64 | rows per slice, for `sell` (default 8). The slice is stored column by column, so a SIMD unit or a warp walks `C` rows in lockstep; every slice is padded to its longest row |
| `sell_sigma` | any positive integer | for `sell` (default 1): rows are sorted by decreasing length inside windows of `sigma` consecutive rows before slicing, to cut the padding. 1 is no sorting; a window of the whole matrix is the most a sort can do. With `sigma` > 1 the kernel writes `y` through the row permutation, and that indirect write is in the timed region |
| `block_size` | any positive integer | must be 1 for `csr`; must divide the row count for `bsr` and `bell` |
| `spmv_algorithm` | `default`, `fast_setup`, `native`, `native_merge_path` | KokkosKernels' SpMV algorithms. `native_merge_path` is rejected by KokkosKernels for BSR: prune it with a constraint |
| `arith` | `fp64`, `fp32`, `mixed` | precision of the stored values and of the vectors. `fp64`: everything in double. `fp32`: everything in float, including the sums. `mixed`: the matrix values in float, `x`, `y` and the sums in double: an SpMV mostly reads the matrix, so this cuts most of fp64's traffic while only rounding the matrix entries, once. The matrix is always generated or read in fp64 and converted when the operator is built; the conversion is part of `setup_time_s`. `x` is always drawn in fp64 and then converted, so a point and the fp64 reference see the same vector and differ only by rounding. Mixed has one limit, KokkosKernels': its BSR SpMM (several vectors) needs one precision, so `bsr` with `num_vectors` > 1 is refused under `mixed` (CSR, ELL and SELL, and BSR with one vector, work). On a GPU its BSR SpMV has the same limit, so `spmv` and `cg_bsr` refuse `bsr` under `mixed` there; `bell` works |
| `index_type` | `int32`, `int64` | width of the column indices **and** of the row offsets. 64-bit indices increase the traffic of the same matrix: this axis measures that cost, it does not lift the size limit (matrix sources still produce 32-bit-indexed matrices) |
| `num_vectors` | any positive integer | number of right-hand sides: 1 is SpMV, more is SpMM (`Y = A X`, X and Y with that many columns). Column `j` of X is drawn from `seed + j`, independently of the count, so column 0 is always the vector of the single-vector reference. Supported by `spmv`, `spmv_simd` (up to 16 vectors) and `spmv_sell` (`sell_c` * `num_vectors` at most 1024); each reads the matrix once whatever the count |
| `vector_layout` | `left`, `right` | layout of X and Y when `num_vectors` > 1: `left` is column-major (each vector contiguous, KokkosKernels' native layout), `right` is row-major (the values of one row contiguous). At one vector they are the same, so prune the duplicates with `when: {num_vectors: 1}` / `require: {vector_layout: left}` |
| `schedule` | `static`, `dynamic`, `balanced` | how the hand-rolled kernels (`spmv_simd`, `spmv_sell`, `spmv_sell_simd`) share rows (slices for SELL) between threads. `static`: the same number of rows to every thread, in contiguous blocks, what a plain parallel loop does and the default; `dynamic`: threads take small chunks as they finish; `balanced`: contiguous parts of about equal numbers of stored entries (eight per thread), handed out dynamically. They differ only on matrices whose rows differ in length, and only with more than one thread. KokkosKernels' `spmv` chooses its own schedule and refuses anything but `static`. The record's `notes.static_imbalance` says how unbalanced an equal-rows split is on this matrix at this thread count |
| `reorder` | `natural`, `rcm`, `random`, `degree` | symmetric reorderings `P A P^T`, all computed on the graph of blocks for `bsr` so blocks move whole. `rcm`: reverse Cuthill-McKee, lowers the bandwidth. `random`: a seeded random permutation (the sweep point's `seed`, reported as `reorder_seed`), the worst numbering and a baseline. `degree`: block rows by increasing number of neighbouring blocks, stable; groups rows of similar length and does nothing for locality |

An axis you leave out takes its first/default value (`csr`, 1, `default`,
`fp64`, `int32`, 1, `left`, `natural`; `sell_c` 8, `sell_sigma` 1).

`schedule` applies to the hand-rolled kernels (and to `cg_bsr_simd`, `cg_bsr_scalar`); `arith` and `index_type` apply to every kernel; `num_vectors` and
`vector_layout` to `spmv`, `spmv_simd` and `spmv_sell` (not `spmv_sell_simd`);
`sell_c` and `sell_sigma` to the two SELL kernels. `spmv_sell_simd` also needs
`sell_c` to be a multiple of the SIMD width. `spmv_bsr_simd` and the CG kernels
take one vector and the `default` algorithm, as do `spmv_bell` and `spmv_bell_team`, which
need `format: bell` and `schedule: static`; `spmv_bsr_simd`, `cg_bsr_simd` and
`cg_bsr_scalar` need `bsr` with `block_size` 2, 4, 8 or 16, and a SIMD width that
divides it (an 8-lane build refuses `block_size` 4). The CG kernels refuse `reorder`
other than `natural`. The cost model (`bytes_min`,
`bytes_max`) follows the widths of the operator that ran. A kernel you write
must honour `arith`, `index_type` and `num_vectors` and report them in `metadata()`, or refuse
them in `setup()`: asking for a value other than the default from a kernel that
does neither fails the point instead of labelling fp64 single-vector numbers as
fp32 or multi-vector ones.

### Kernel parameters

Passed as `kernels: [{name: ..., params: {...}}]`, read by the kernel only:

| kernel | param | values | meaning |
|---|---|---|---|
| `spmv_bsr_simd` | `abi` | `native` (default), `scalar` | `scalar` runs the same repacked layout and loop on a 1-lane SIMD type. Give the two variants two experiments (or two names): the parameter is not part of `run_id` |
| `spmv_bell_team` | `team_cells` | positive integer, default 64 | block rows per team. The team copies the `x` entries they read to scratch memory first, `team_cells * blocks per row * block_size` values, so a size that does not fit is refused. Not part of `run_id` either. `spmv_bell`, the flat kernel, refuses it |
| `cg_csr`, `cg_bsr`, `cg_bsr_simd`, `cg_bsr_scalar` | `iters` | positive integer, default 20 | CG iterations per run, always all of them (no convergence test). Only the time per iteration is meaningful; on an ill-conditioned operator the iterate is not a solution |

A CG point verifies its iterate, not `A x`: point `verify.reference` at a CG kernel
(`{kernel: cg_csr, format: csr, ...}`), as the shipped CG experiments do.

### Constraints

`when` is matched against a sweep point; if it matches, every key of `require`
must hold or the point is dropped. Use them to remove combinations that cannot
exist (CSR with a block size) instead of letting them fail at run time.

A value on either side may be a list, meaning "any of these", so a format that
two kernels can run does not need one constraint per kernel:
`{when: {format: sell}, require: {kernel: [spmv_sell, spmv_sell_simd]}}`. A scalar
is the one accepted value, as before; an empty list is an error.

The kernel's name is visible to constraints under the key `kernel`, so a format
only one kernel can run is pruned for the others in the same experiment:

```yaml
kernels: [spmv, spmv_sell]
axes: {format: [csr, sell], sell_c: [4, 8], sell_sigma: [1, 64]}
constraints:
  - {when: {kernel: spmv_sell}, require: {format: sell}}
  - {when: {format: sell},      require: {kernel: spmv_sell}}
  # CSR has no C or sigma: keep a single copy, at the first value of each.
  - {when: {format: csr},       require: {sell_c: 4, sell_sigma: 1}}
```

So is the matrix's id, under the key `matrix`, because the block size to use is a
property of the matrix:
`{when: {matrix: kaist_p1, format: bsr}, require: {block_size: 4}}`.

### Verification

Every point is compared with a **reference point** of the same matrix, using a
relative 2-norm computed on the device. The reference configuration must itself
be part of the sweep; `validate` refuses the file otherwise, because a sweep
that runs unverified and finds out at the end is worse than one that does not
start. Kernels return their result in the matrix's natural numbering, so a
reordered point verifies against a natural one without special handling. A
multi-vector point returns column 0 of Y for this comparison; its other columns
are checked inside the kernel against that kernel's own single-vector path on the
same operator (not against the reference, which has one column), and a wrong column fails the
point with a message naming it.

`verify.reference` may name the `kernel` (`reference: {kernel: spmv, format: csr}`),
which is worth doing as soon as there are several: otherwise the reference is the
first point that matches, and that depends on the order the kernels are listed in.
Otherwise it may only name axes that appear in `axes`; a reference that
mentions an axis you left out matches nothing, and `validate` says so.

fp32 cannot meet an fp64 tolerance, so a point whose `arith` is `fp32`, or
whose reference is, is held to `rel_2norm_tol_fp32` instead (default `1e-4`, and
never tighter than `rel_2norm_tol`). The error to expect is a few times 1e-7; a
wrong index or block is orders of magnitude above either bound. Keep the
reference in fp64.

A point whose result is outside its tolerance is recorded with
`verification.passed: false`. It is still written: a fast wrong kernel is
something to see, not to hide. `passed` is true only if the comparison was made
(`performed: true`) and within tolerance: a kernel with no vector output is
`performed: false, passed: false`, and one whose result has a different size from
the reference's fails the point with an error rather than being skipped.

### Matrix sources

| source | params | what it is |
|---|---|---|
| `dg_structured` | `nx ny nz p`, `basis` = `qk` (default) or `pk` | sparsity of a discontinuous-Galerkin operator on a structured hexahedral grid; `(p+1)^3` DOFs per cell for the tensor basis `qk`, `(p+1)(p+2)(p+3)/6` for the full-degree basis `pk` (4 for P1, 10 for P2), dense cell-to-cell blocks, 6 face neighbours. Generated, nothing to download |
| `fem_unstructured` | `n`, `seed` (default 1), `numbering` (`random` or `lexicographic`) | P1 finite-element Laplacian on a random Delaunay tetrahedral mesh of `n` nodes; about 16 neighbours per node on average. Pure-Neumann stiffness matrix (singular): for SpMV and ordering, not for solver studies. One scalar DOF per node, so use `csr` |
| `stencil` | `nx` (`ny`, `nz` default 1), `stencil` = `face` (default) or `box` | a regular grid, the discrete Laplacian with Dirichlet boundaries: 7, 5 or 3 entries a row for `face` in 3D, 2D, 1D, and 27, 9 or 3 for `box`. The most regular structure there is. Generated |
| `rmat` | `scale` (`2^scale` rows, 1 to 26), `edge_factor` (default 8), `a` `b` `c` (default 0.57 0.19 0.19), `seed` (default 1), `symmetric` (default true), `scramble` (default true) | a power-law graph (R-MAT, as in Graph500): a few rows hold most of the entries and some hold none. Self-loops dropped, repeated edges merged. `scramble: false` leaves the hubs in the first rows, the worst case for a static split of the rows between threads. Generated |
| `block_random` | `nb` (block rows), `b` (block size), `k` (random block columns per block row, default 4), `seed` | dense `b x b` blocks at random block columns, pattern symmetric: BSR at `b` (or a divisor) has fill ratio 1, with the poor `x` reuse of a scattered structure, which the grid-like DG operator does not have. Generated |
| `matrix_market` | `path` | any MatrixMarket coordinate file: `general` or `symmetric` (expanded), `real` or `pattern`. The matrix must be square. `path` is relative to where you run the engine -- prefer an absolute path |

The generated sources are reproducible from the YAML alone, on any machine, with
no data transfer. That is why the shipped experiments use them, and it is the
property to preserve if you add a source.

`dg_structured` can show how block size changes a block format, but not what a
reordering buys: lexicographically numbered, its natural order is already close
to optimal. Use `fem_unstructured` for that.

### Choosing sizes

- **A matrix that fits in the last-level cache measures the cache, not memory.**
  Every record carries `working_set_bytes` and `llc_bytes`: compare them. On a
  server part with a large L3 you may need a bigger matrix than the shipped ones.
- **A numbering only costs something once the input vector no longer fits in
  cache.** `rcm_reordering.yaml` is sized for a laptop; see its header.
- `repetitions` is a minimum and `min_time_s` another: both must be satisfied,
  so a very fast kernel still gets enough time and a slow one enough samples.

### How many repetitions

`repetitions` is a minimum, and so is `min_time_s`; both must be met. By default that
is also the maximum: every point gets the same count, whether it settled after five
or is still moving after fifty. `target_ci: 0.02` changes the question: **measure until
the median is known to +-2%**. After the minimum the measurement goes on until the 95%
confidence interval of the median (see "derived" in `RESULTS.md`) has a half-width of at
most that fraction of the median, or `max_repetitions` samples were taken, or
`timeout_s` ran out. A stable point stops early and costs little; a noisy one gets the
samples it needs, and if it never settles the record says so (`notes.stop_reason`:
`repetitions`, `target_ci`, `max_repetitions` or `timeout`) instead of passing a wide
interval off as a measurement.

The interval assumes nothing about the distribution of the times, which are skewed and
have outliers: it is the interval between two order statistics, whose coverage is
exact. At least six samples are needed to reach 95% (five give 93.75%, and the console
table marks such a row `*`), so a `target_ci` is not met before that.

### Very short kernels: `batch`

Every sample is a timer read around `run()` and a fence. For a kernel of a few microseconds that
cost (about a tenth of a microsecond on a laptop, more on a loaded or virtualised machine) is a
visible part of the sample, and a cache-resident point looks slower than it is. The run measures
it once, on the idle machine (`timing.timer_overhead_s`), and a point whose sample is over 5% of
it is marked `short_kernel` in the record and `!` after its time in the table, with a warning at
the end of the run.

`batch: N` times `N` back-to-back runs per sample and divides, amortising the cost; `batch:
auto` picks `N` per point from a short timing of the kernel so that it is at most 2% (up to
1000). The runs inside a sample are not fenced between, only the last one, and a sample is the
mean of its `N` runs: the confidence interval and `rel_mad` are over those means. It cannot be
combined with `flush_cache`, which acts between runs. The better fix is a larger matrix: a point
this short is not in the memory regime anyway.

### Order and rounds

Run in the order of the axes, the points of a sweep line anything that drifts
with time up with the last axis: a CPU that warms up over the sweep, a battery
that drains, a neighbour that starts a job. The last axis then *looks* like it
has an effect, and no per-point check can tell, because each point was fine when
it ran. So by default (`order: shuffled`) the points of each matrix run in a
seeded random order (`order_seed`; the same order on every platform). The
matrices stay grouped, since their data is loaded once. `order: sequential` gives
the order of the axes back.

`rounds: N` runs the whole sweep N times, each time in its own shuffled order. A
point then has N records, told apart by their `round`, and what a single run
cannot show becomes visible: a point whose records differ by much across rounds
was measured on a machine that was not steady, and the median across rounds is a
figure that does not depend on *when* the point ran. Records carry
`timestamp_utc` and `sweep_elapsed_s`, so a drift in the `environment` block can
be laid against the timeline. `slako.aggregate.collapse_rounds` does the median in
Python. Three rounds of a sweep that is cheap enough is a better use of the same
time than one round with more repetitions: repetitions inside a point share one
moment of the machine's life, rounds do not.

### Threads and placement

SLAKO runs on Kokkos' default execution space. With OpenMP, set the thread count
and placement yourself and keep them the same between points you intend to
compare:

```bash
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads ./build/slako_engine run my.yaml
```

They are recorded in every line (`provenance.omp_*`, `provenance.concurrency`).
An unpinned run and a pinned run at the same thread count can differ by a large
factor, and the archive will not let you confuse them.

#### Several thread counts at once

```bash
./build/slako_engine run my.yaml --threads 1,2,4,8
./build/slako_engine run my.yaml --threads 1,2,4,8 --thread-rounds 3
```

Kokkos takes its thread count when it starts, so each count is a process of its own:
the driver relaunches itself once per count, with `OMP_NUM_THREADS` set and, unless
you set them, `OMP_PROC_BIND=spread` and `OMP_PLACES=threads`, and every process
appends to the same result file. Records of different counts have the same `run_id`
and differ by `provenance.concurrency`. The counts run in the order given (one pass
reads best ascending); on a Serial build only `--threads 1` is accepted, a GPU
build refuses the option (the host's threads are not what it measures), and a count
above the machine's hardware threads is warned about as oversubscribed.

`--thread-rounds N` makes N passes over the list, each visiting the counts in its own
seeded random order, with the `round` of each pass numbered after the previous one's.
Without it a count always runs at the same moment of the sweep, so a drift of the
machine (thermal, battery) lines up with the thread count and looks like scaling,
the same reason the points of a sweep are shuffled. In Python,
`slako.aggregate.strong_scaling(df)` turns the file into speedup and parallel
efficiency per point and thread count (medians over the passes).

On a CPU with performance and efficiency cores (Apple silicon, recent Intel), counts
past the number of fast cores add slower ones: an efficiency that drops there is the
hardware, not the kernel. A machine with more than one NUMA node places the matrix
with the threads that first touch it (Kokkos copies host data in parallel), which has
not been validated on a multi-socket machine yet.
