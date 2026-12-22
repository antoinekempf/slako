# Reading a result

`slako_engine run` writes **JSON Lines**: one self-contained record per measured
point, appended to `<output.dir>/<name>.jsonl`, and prints a table on stdout.
The table is a convenience; the JSONL is the artifact to archive and to share.

```bash
head -n1 results/v0_dg_diffusion_spmv.jsonl | python3 -m json.tool | less
```

## Appended, not overwritten

A second `run` of the same experiment adds records to the same file. That is
deliberate -- files from several machines can be concatenated with `cat` and
loaded as one -- but it means a re-run leaves two records for each point.
Delete the file before a fresh run, or keep one record per point when you load:

```python
df = df.sort_values("provenance.timestamp_utc").drop_duplicates(
    ["run_id", "provenance.cpu_model", "provenance.exec_space", "provenance.concurrency"],
    keep="last")
```

## A record

```jsonc
{
  "schema": "slako/result/v1",
  "experiment": "v0_dg_diffusion_spmv",
  "run_id": "f699ccae259a2aaa",
  "matrix_id": "gen_q3_16",
  "kernel": "spmv",
  "round": 0, "timestamp_utc": "2026-11-16T20:39:58Z", "sweep_elapsed_s": 412.7,
  "config": {"format": "csr", "block_size": "1", "reorder": "natural", ...},
  "matrix_stats": {"rows": 262144, "nnz": 111149056, "profile_bandwidth": 16447, ...},
  "notes": {"fill_ratio": "1.000000", "conversion_time_s": "0.45", ...},
  "environment": {"clock_probe_before": "0.6557", "clock_probe_after": "0.6551",
                  "clock_probe_drift_pct": "-0.1", "power_source": "ac", ...},
  "ok": true,
  "cost":   {"flops": 2.2e8, "bytes_min": 1.3e9, "bytes_max": 2.2e9},
  "timing": {"statistic": "median", "repetitions": 100, "setup_time_s": 0.9,
             "samples_s": [0.0306, 0.0306, ...]},
  "derived": {"time_s": 0.0310, "gflops": 7.17, "gbps_min": 43.2, "gbps_max": 71.8,
              "rel_mad": 0.014},
  "verification": {"performed": true, "passed": true, "rel_2norm": 0.0},
  "provenance": {"cpu_model": "...", "kokkos_version": "5.2.2", ...}
}
```

| field | meaning |
|---|---|
| `run_id` | 16 hex digits, FNV-1a of `experiment`, `matrix_id`, `kernel` and the sorted `config`. Deterministic across machines, so two sites can join their files on it. It does **not** cover the matrix parameters or the machine: change a matrix's `params`, give it a new `id`; separate machines by `provenance` |
| `round`, `timestamp_utc`, `sweep_elapsed_s` | which pass over the sweep the record belongs to (0-based, see `measure.rounds`), when it was written (UTC) and how many seconds into the sweep. A point has one record per round |
| `config` | the sweep point. Values are strings, as in the YAML |
| `matrix_stats` | rows, nnz, nnz per row (mean/min/max), `profile_bandwidth` (max `|i-j|` over the nonzeros, **before** any reordering), `working_set_bytes` (bytes touched by one CSR sweep) |
| `notes` | what the kernel reports about itself: see below |
| `ok`, `error` | a point that throws is recorded with `ok: false` and the message; the sweep continues. Check it before trusting the other fields |
| `cost` | analytic work for one SpMV: see "Conventions" |
| `timing.samples_s` | **one sample per repetition**, never a total divided by N. Re-derive any statistic you prefer from them |
| `timing.batch`, `timing.timer_overhead_s` | runs timed together per sample (`measure.batch`) and what a timer read plus a fence cost on this machine, measured at the start of the run; `derived.timer_overhead_fraction` is the second over a sample (`batch` runs). Above 5% the point is `notes.short_kernel` and marked `!` in the table: its time is mostly the cost of measuring it |
| `timing.setup_time_s` | conversion, handle creation, allocation, reordering: untimed by contract, reported so you can apply your own amortization |
| `derived` | computed in exactly one place (`DerivedMetrics`), from the samples and `cost`: `time_s` is the median (or min), `gflops = flops / time_s`, `gbps_min/max = bytes_min/max / time_s`, `rel_mad = MAD / median`, `time_ci95_lo_s` / `time_ci95_hi_s` / `ci95_rel_halfwidth` / `ci95_coverage` (the 95% confidence interval of the median time, see below); with a `bandwidth` block also `read_bw_fraction_lo/hi`, the two GB/s over the machine's measured bandwidth |
| `bandwidth` | the memory-bandwidth ceiling of the machine at this thread count, measured once at the start of the run (absent if `measure.bandwidth` is off): see below |
| `verification` | relative 2-norm against the sweep's reference point (see `docs/EXPERIMENTS.md`). `performed: false` if verification was off or the kernel has no vector output |
| `provenance` | everything needed to reproduce the number: see below |

### `notes`

| key | from | meaning |
|---|---|---|
| `conversion_time_s` | all kernels | host-to-device copy, CSR-to-BSR conversion and reordering |
| `fill_ratio` | `spmv`, `spmv_sell`, `spmv_bell`, `spmv_bell_team` | stored values / useful nonzeros. 1.0 for CSR; above 1 for a BSR block size that pads blocks with structural zeros, and for SELL and block ELLPACK padding |
| `stored_values` | `spmv`, `spmv_sell`, `spmv_bell`, `spmv_bell_team` | values actually stored, padding included |
| `sell_c`, `sell_sigma`, `sell_slices` | `spmv_sell` | slice height, sorting window and number of slices of the SELL operator |
| `num_vectors`, `vector_layout` | `spmv`, `spmv_simd`, `spmv_sell` | right-hand sides the point ran with and the layout of X and Y (the layout is meaningless for one vector) |
| `arith`, `index_type` | `spmv`, `spmv_simd` | the value and index widths the point actually ran with, as opposed to the ones the config asked for |
| `seed` | all kernels | seed of the random input vector, fixed so runs are comparable |
| `simd_width` | `spmv_simd`, `spmv_sell_simd`, `spmv_bsr_simd`, `cg_bsr_simd`, `cg_bsr_scalar` | lanes of the SIMD type this build chose. **1 means the kernel ran scalar**: Kokkos was built without an architecture flag, and a comparison against `spmv` is not a SIMD comparison |
| `simd_gather` | `spmv_simd`, `spmv_sell_simd` | `native` when `x` is fetched with Kokkos' gather (fp64), `emulated` when it is loaded lane by lane (fp32: Kokkos 5.2.2 has no usable fp32 gather on AVX2). Not the same kernel: keep it in mind when comparing fp32 and fp64 timings of `spmv_simd` |
| `schedule`, `static_imbalance`, `schedule_parts` | the hand-rolled kernels | how rows were shared between threads; how unbalanced an equal-rows split is on this matrix at this thread count (the busiest thread's entries over the mean: 1 is perfect, 3 means 3x its share), whatever schedule ran; and the parts handed out by `balanced`. `static_imbalance` is structural, so it is readable without any timing |
| `block_layout`, `simd_abi`, `repack_time_s` | `spmv_bsr_simd` (the first two also `cg_bsr_simd`, `cg_bsr_scalar`) | the blocks as the kernel reads them (`column_major`), the SIMD type (`native` or `scalar`), and the time `setup()` spent repacking them, which is not in the timed region |
| `bell_width`, `bell_variant`, `team_cells`, `block_unrolled` | `spmv_bell`, `spmv_bell_team` | blocks per block row, padding included; `flat` or `team`; block rows per team (0 for flat); whether the loop over a block's columns was unrolled at compile time (`yes` for blocks of 4, 8, 10, 20 and 27), without which a timing is not comparable |
| `cg_iters`, `cg_rel_residual`, `cg_blas1` | the CG kernels | iterations per run; the recursive residual `||r|| / ||b||` after the last run (a check that CG converged on this operator, not a timing); `unfused` BLAS-1 |
| `reorder_time_s` | when `reorder` is not `natural` | time to compute and apply the ordering |
| `reorder_seed` | when `reorder` is `random` | seed of the random permutation |
| `profile_bandwidth_reordered` | when `reorder` is not `natural` | profile bandwidth after reordering, to compare with `matrix_stats.profile_bandwidth` |
| `truncated` | any | the point hit `timeout_s` and has fewer repetitions than requested |

### The confidence interval of the median

`derived.time_ci95_lo_s` and `_hi_s` bound the median time with 95% confidence;
`ci95_rel_halfwidth` is half their width over the median (the `ci95%` column of the
console table), and `ci95_coverage` the coverage the interval really has. It is the
interval between two order statistics, `x(l)` and `x(n+1-l)`, with `l` the largest rank
whose binomial tail `P(Bin(n, 1/2) <= l-1)` is at most 2.5%: it assumes nothing about the
distribution of the times, and its coverage is exact, not approximate. With fewer than six
samples even `[min, max]` is short of 95% (five give 93.75%): `ci95_coverage` then says so
and the table marks the row with `*`. It is the interval of the **median**, not of the
statistic `measure.statistic: min` reports; `rel_mad` remains the spread of the samples.
`notes.stop_reason` says what ended the measurement (`repetitions`, `target_ci`,
`max_repetitions`, `timeout`): see "How many repetitions" in `EXPERIMENTS.md`.

### `bandwidth`

An SpMV is limited by memory, and `gbps_min` / `gbps_max` say little on their own:
40 GB/s is excellent on one laptop core and poor on a server socket. Each run
therefore measures, before its first point, what the machine can actually move **at
the run's thread count** (so every process of a `--threads` sweep has its own), and
every record carries it:

| key | meaning |
|---|---|
| `read_gbps` | a sum over one large array: pure reads, the closest to an SpMV (it reads the matrix and `x` and writes only `y`). Best of several repetitions, as STREAM reports it. On a GPU a reduction stays well below the speed of the memory (905 GB/s on an MI250X whose triad runs at 1289): `triad_gbps` is the one to read there |
| `triad_gbps` | `a = b + s*c`, STREAM's convention: 24 bytes per element (two reads, one write; the write-allocate read some CPUs add is not counted) |
| `array_bytes` | size of each array: at least 128 MiB and, when the machine reports its last-level cache, at least four times it (STREAM's rule) |
| `concurrency` | the threads it was measured with |

`derived.read_bw_fraction_lo` and `_hi` are `gbps_min` and `gbps_max` over
the larger of `read_gbps` and `triad_gbps`: **the share of the achievable bandwidth that the point's two
traffic models reach**, which is the figure comparable between machines and between
thread counts. Read it with care: a fraction above 1 means the data came from cache,
not memory (compare `working_set_bytes` with `llc_bytes`; on a GPU `llc_bytes` is the
host's and says nothing), and the fraction is only
as good as the traffic model behind `gbps_min`/`gbps_max`. The console table shows
it as `bw%` (`lo-hi`, in percent).

The ceiling is measured again when the run ends, and a warning is printed if it moved
by more than 10%: the first figure is what every record was compared with.
`slako_engine bandwidth` prints it on its own. It costs about a second per process.

### `environment`

How fast the CPU was actually running **over this point's measurement**. It is
read before the warmup and again after the last repetition, outside the timed
region, rather than once per process like `provenance`: the clock can drop
halfway through a sweep (thermal throttling, a power-saving state, frequency
scaling, a competing load) and that must show up on the points it affected.

The general detector is a **measured** one, so it does not depend on any
setting or platform API:

| key | meaning |
|---|---|
| `clock_probe_before`, `clock_probe_after` | rate of a fixed, dependent, single-threaded piece of work (about 5 ms, best of five) timed just before the warmup and just after the last repetition, in 1e9 iterations per second. It follows the core's effective clock whatever caused a change. It is a **relative** figure, not a frequency: compare it between points of the same machine, not between machines |
| `clock_probe_drift_pct` | `after` relative to `before`, in percent. Near 0 when the speed held; a large negative value means the machine slowed down during the point |

Beside it, what the OS reports, as context for diagnosing a drift. A value the
platform cannot tell is `"unknown"`, one it has no notion of is `"n/a"`, and a
field that changed between the two reads is `"before->after"`:

| key | values | meaning |
|---|---|---|
| `power_source` | `ac`, `battery`, `ups`, `unknown` | where the machine draws power from |
| `low_power_mode` | `on`, `off`, `unknown` | the OS power-saver mode: Low Power Mode on macOS, the ACPI platform profile on Linux |
| `cpu_governor` | e.g. `performance`, `powersave`, `n/a` | Linux cpufreq governor of CPU 0; `n/a` on macOS |
| `cpu_speed_limit` | percent, `unknown`, `n/a` | macOS thermal CPU speed limit when the OS reports one (100 is unthrottled); `n/a` on Linux |

What the probe cannot see: a core held at a reduced clock for the **whole**
sweep shows no drift inside any point, and a ratio against the rest of the file
is the only way to notice it. That is what the OS fields are for, and why a
machine that reports a power-saving state is worth fixing before a sweep rather
than diagnosing after. The probe also measures the core clock, not memory
bandwidth: a bandwidth-bound kernel can be slowed by something it does not see.

In Python, `slako.aggregate.flag_unsteady(df)` marks the points measured on a machine
that was not steady, with a reason: the probe drifted during the point
(`drift_pct`, default 5), it read slower than the best seen on the same machine in
the file (`slow_pct`, default 10: this is what catches a core held down for a whole
sweep, which shows no drift inside any point), something the OS reports changed
during the point (a `->` in the fields above), or the point's time spread across
rounds is large (`spread_pct`, default 10, from `collapse_rounds`). It adds
`unsteady` and `unsteady_reason` and drops nothing: what to do with a flagged
point is yours to decide.

`slako_engine run` says so on stderr at both ends of a sweep: before, if the OS
reports a power-saving state, `powersave` governor or speed limit; after, if the
probe rates read over the sweep spread too far (the slowest more than 10% below
the fastest). Both are warnings, not refusals. `slako_engine env` prints the
current state and probe rate.

### `provenance`

Captured once per process and written on **every** line, so a file stays
meaningful after being concatenated with another: SLAKO and Kokkos /
KokkosKernels versions, git commit of SLAKO (with `-dirty` if the tree had
uncommitted changes to tracked files when it was built; see below), compiler and flags, build
type, Kokkos execution space and `concurrency`, `cpu_model`, `gpu_model` (`none` on a host
build) and `HSA_XNACK`, `llc_bytes`,
`OMP_NUM_THREADS` / `OMP_PROC_BIND` / `OMP_PLACES`, and, under SLURM, the job id,
partition, tasks and CPUs per task. The machine's hostname is deliberately not
recorded.

`git_sha` is resolved at **build** time, so it matches the sources the binary was
built from. `-dirty` means tracked files differed from `HEAD`; untracked files
(local experiments, results) do not count. `unknown` means the build had no git
(a release tarball, for instance).

## Conventions

These are what make a number comparable between formats and machines.

- **Flops count useful work**: `2 * nnz` of the original matrix, identical for
  CSR and BSR. A BSR run that pads blocks with zeros is penalised, not credited
  for arithmetic on zeros.
- **Bytes count real traffic**: values actually stored (padding included), one
  column index per block for BSR, the row map, the output vector, and the input
  vector.
- **Two bandwidths, always**: `gbps_min` assumes the input vector is read once
  (perfect reuse), `gbps_max` that it is re-read for every stored entry (for every block, in BSR): no reuse.
  The truth is between them. A figure above what your memory system can deliver
  means the matrix fit in cache: compare `working_set_bytes` with `llc_bytes`.
- **Median and MAD**, not mean and standard deviation: one preempted repetition
  would dominate the latter, and on a shared machine there is always one.
  `rel_mad` is a stability indicator, not an error bar. A few percent is
  normal; ten or more says the machine was busy, or threads were unpinned.
- **The input vector is random from a fixed seed**, never constant, so reduced
  precision schemes added later cannot look better than they are.

## Comparing and joining

`python/` is a small optional package that loads a file into a pandas table and
computes speedups against a baseline. It never recomputes a metric: it only
flattens records, so it cannot disagree with the number that was published.

```bash
pip install -e python/
```

```python
from slako.aggregate import load, speedup

df = load("results/v0_dg_diffusion_spmv.jsonl")
df = df[df["ok"]]                      # drop points that failed
cols = ["matrix_id", "cfg.format", "cfg.block_size", "derived.gflops",
        "derived.rel_mad", "verification.passed"]
print(speedup(df, baseline={"cfg.format": "csr"})[cols + ["speedup"]])
```

Columns are the record's nested keys joined with `.` (`derived.gflops`,
`provenance.cpu_model`), except `config`, which becomes `cfg.` (`cfg.format`).
`speedup` matches each row to its baseline by `matrix_id`; pass `by=[...]` to
hold more axes fixed, or `value_col=` to compare something other than GFLOP/s.

A file from `rounds` > 1 has several records with the same `run_id`, one per round.
`slako.aggregate.collapse_rounds` reduces them to one row per point (median of the
timings), and keeps the spread across rounds, which is what tells you whether the
machine was steady.

To compare machines or builds, concatenate their files and group by
`provenance.*`; `run_id` is what lines the same point up across them.

## Before you quote a number

1. `ok` is true and `verification.passed` is true.
2. `rel_mad` is small. If not, re-run on a quieter machine, with pinned threads.
   And the clock held: `environment.clock_probe_drift_pct` is near 0, and the
   probe rates are close to each other across the points you compare. A CPU whose
   clock moves between points makes their timings incomparable, whatever the
   cause. `flag_unsteady` does this check for you. On Linux, a `performance`
   governor keeps it fixed.
3. `working_set_bytes` is well above `llc_bytes`, if you mean to say something
   about memory bandwidth.
4. For the SIMD kernels (`spmv_simd`, `spmv_sell_simd`, `spmv_bsr_simd`, `cg_bsr_simd`), `simd_width` is greater than 1: with 1 they
   are scalar loops, and a comparison against the other kernels is not a SIMD
   comparison. Kokkos has to be built for the machine (`-DKokkos_ARCH_NATIVE=ON`).
5. The Kokkos you measured against was built for this machine (see the README),
   and the record's `kokkos_version` is the one you name.
