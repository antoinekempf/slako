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
| `experiments/rcm_reordering.yaml` | what a reverse Cuthill-McKee ordering buys, on an unstructured FEM operator, from a random and from a sweep numbering |

Both are meant as templates. Read their comments: they explain the choice of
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

verify:
  enabled: true
  reference: {format: csr, block_size: 1, spmv_algorithm: default,
              arith: fp64, reorder: natural}
  rel_2norm_tol: 1.0e-12

output:
  dir: results                   # relative to where you run slako_engine
```

### Axes

Every axis value is read as a string; `block_size: [4]` and `["4"]` are the same.

| axis | values | notes |
|---|---|---|
| `format` | `csr`, `bsr` | |
| `block_size` | any positive integer | must be 1 for `csr`; must divide the row count for `bsr` |
| `spmv_algorithm` | `default`, `fast_setup`, `native`, `native_merge_path` | KokkosKernels' SpMV algorithms. `native_merge_path` is rejected by KokkosKernels for BSR: prune it with a constraint |
| `arith` | `fp64` | the only value today; kept so records stay joinable when others arrive |
| `reorder` | `natural`, `rcm` | `rcm` is reverse Cuthill-McKee; for `bsr` it is computed on the graph of blocks, so blocks move whole |

An axis you leave out takes its first/default value (`csr`, 1, `default`,
`fp64`, `natural`).

### Constraints

`when` is matched against a sweep point; if it matches, every key of `require`
must hold or the point is dropped. Use them to remove combinations that cannot
exist (CSR with a block size) instead of letting them fail at run time.

### Verification

Every point is compared with a **reference point** of the same matrix, using a
relative 2-norm computed on the device. The reference configuration must itself
be part of the sweep; `validate` refuses the file otherwise, because a sweep
that runs unverified and finds out at the end is worse than one that does not
start. Kernels return their result in the matrix's natural numbering, so a
reordered point verifies against a natural one without special handling.

`verify.reference` may only name axes that appear in `axes`; a reference that
mentions an axis you left out matches nothing, and `validate` says so.

A point whose result is outside `rel_2norm_tol` is recorded with
`verification.passed: false`. It is still written: a fast wrong kernel is
something to see, not to hide.

### Matrix sources

| source | params | what it is |
|---|---|---|
| `dg_structured` | `nx ny nz p` | sparsity of a discontinuous-Galerkin operator on a structured hexahedral grid; `(p+1)^3` DOFs per cell, dense cell-to-cell blocks, 6 face neighbours. Generated, nothing to download |
| `fem_unstructured` | `n`, `seed` (default 1), `numbering` (`random` or `lexicographic`) | P1 finite-element Laplacian on a random Delaunay tetrahedral mesh of `n` nodes; about 16 neighbours per node on average. Pure-Neumann stiffness matrix (singular): for SpMV and ordering, not for solver studies. One scalar DOF per node, so use `csr` |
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
