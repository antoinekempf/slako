# Method: running a campaign you can trust

The rest of the documentation says what each key and field is. This says how to put them to
use: what to do before, during and after a sweep so that the numbers mean something, and, as
important, what you may and may not conclude when the machine is not in perfect condition.

A benchmark number is the product of the code **and** the state of the machine it ran on. Most of
what goes wrong is the second: a CPU that slows down halfway through, a thread count that always
runs at the same moment, a matrix that fits in cache, a Kokkos built without SIMD. SLAKO measures
those things and records them; this guide is the order in which to look.

## The safeguards, in one table

| What goes wrong | What SLAKO does | Where you see it |
|---|---|---|
| The clock moves during a sweep (thermal, battery, power-saving, a competing load) | A measured clock probe around every point, plus what the OS reports | `environment.*`, warnings on stderr, `flag_unsteady` |
| The last axis looks like it has an effect because time passed | Points run in a seeded random order; `rounds` repeats the sweep | `order`, `rounds`, `collapse_rounds` |
| A thread count always runs at the same moment | `--thread-rounds` visits the counts in a random order per pass | `strong_scaling` |
| GB/s with nothing to compare to | The machine's memory-bandwidth ceiling, measured at the run's thread count | `bandwidth`, `derived.read_bw_fraction_*`, the `bw%` column |
| A fixed repetition count: too many for stable points, too few for noisy ones | A 95% confidence interval of the median, and `target_ci` to measure until it is tight | `derived.time_ci95_*`, `ci95%`, `notes.stop_reason` |
| A kernel so short that timing it is part of what is timed | The cost of a timer read and a fence, measured and compared with every sample; `batch` to amortise it | `notes.short_kernel`, `!` in the table, `timing.timer_overhead_s` |
| A fast wrong kernel | Every point verified against a reference; a wrong size fails the point | `verification.passed`, `ok` |
| Padding hiding in a format | Padding counted as traffic, never as work | `fill_ratio`, `stored_values`, `bytes_min/max` |
| Results nobody can reproduce | Versions, compiler, flags, machine, SIMD width, threads and placement on every line | `provenance.*`, `notes.simd_width` |

## 1. Before you start

1. **Build Kokkos for this machine.** Without an architecture flag (`-DKokkos_ARCH_NATIVE=ON` or
   the specific one) the SIMD kernels are scalar loops: `simd_width` is 1 in their records, and a
   comparison against `spmv` is not a SIMD comparison. See the README.
2. **Look at the machine:** `slako_engine env`. It prints the provenance, the OS-reported power
   state and the clock probe rate. On a laptop, `power_source: ac` and `low_power_mode: off` are
   what you want; `cpu_governor: performance` on Linux. SLAKO warns about the rest when a run
   starts.
3. **Measure the ceiling:** `slako_engine bandwidth` (about a second). Run it a few times: if the
   figure moves by more than a few percent between runs, the machine is not steady and everything
   below inherits that.
4. **Set the thread count and placement yourself** (`OMP_NUM_THREADS`, `OMP_PROC_BIND=spread`,
   `OMP_PLACES=threads`), or let `--threads` do it. Close what you can; a competing process is the
   most common reason for an unsteady run, and the probe will tell you.
5. **Size the matrix against the cache.** A matrix that fits in the last-level cache measures the
   cache, not memory: compare `working_set_bytes` with `llc_bytes` in a first record. Remember that
   on macOS `llc_bytes` is 0 (unknown): size by hand.

## 2. Design the experiment

- **Move few things at once.** The cartesian product is cheap to write and expensive to read. One
  question per experiment; the shipped ones are templates.
- **Name the reference** (`verify.reference`) and, with several kernels, the kernel in it.
- **Several rounds** (`measure.rounds: 3`) are a better use of the same time than one round with
  three times the repetitions: repetitions inside a point share one moment of the machine's life,
  rounds do not. Keep the default shuffled order.
- **`target_ci: 0.02`** when you want "the median to +-2%" rather than a fixed count, with a
  sensible `max_repetitions` and `timeout_s`. Points that cannot settle say so in `stop_reason`.
- **Leave `bandwidth: true`.** It costs about a second per run and is what makes a GB/s figure
  readable.

## 3. Run it

```bash
# one thread count, three rounds in a shuffled order
./build/slako_engine run my.yaml

# the same at several thread counts, each in its own process, the counts visited in a random
# order in each of three passes
./build/slako_engine run my.yaml --threads 1,2,4,8 --thread-rounds 3
```

Delete the result file before a fresh run: `run` appends, which is what lets threads and passes
share a file, and also what makes a forgotten old run look like extra rounds.

## 4. Check the run before you look at the numbers

Read stderr first.

- *The OS reports a power-saving state* (before): the clock may vary. Fix it, or know that you will
  need `flag_unsteady`.
- *The CPU was not running at a steady speed* (after): the clock probe moved by more than 10% over
  the sweep. Some points are not comparable with others.
- *The machine moved less data per second at the end* (after): the bandwidth ceiling the fractions
  are relative to is no longer what the machine does.

Then in the table: `verif` all `ok`; `ci95%` small (a trailing `*` means fewer than six samples);
`bw%` plausible (above 100 means cache, not memory). In the records, `ok: true`, and
`notes.stop_reason`.

## 5. Analyse

```python
from slako.aggregate import collapse_rounds, flag_unsteady, load, strong_scaling

df = load("results/my_experiment.jsonl")

# 1. Only points that ran and were verified.
df = df[df["ok"] & df["verification.passed"]]

# 2. Which records were measured on a machine that was not steady, and why.
marked = flag_unsteady(df)
flagged = marked[marked["unsteady"]]
print(flagged[["run_id", "provenance.concurrency", "unsteady_reason"]]
      if len(flagged) else "nothing flagged")

# 3. Set the flagged records aside (they stay in the file), then reduce the rounds and passes
#    of each point to one row: the median, and how much it moved between them.
steady = marked[~marked["unsteady"]]
points = collapse_rounds(steady)
print(points[["cfg.format", "provenance.concurrency", "rounds",
              "derived.time_s", "time_spread_pct"]])

# 4. Scaling with the thread count, per point (medians over the rounds and passes).
scaling = strong_scaling(steady)

# 5. The share of the machine's memory bandwidth each point reaches, between the two traffic models.
print(points[["cfg.format", "derived.read_bw_fraction_lo", "derived.read_bw_fraction_hi",
              "bandwidth.read_gbps", "bandwidth.triad_gbps"]])
```

`flag_unsteady` marks and drops nothing; whether a flagged point is usable is your call. If every
round of a point is flagged, the point has no row after step 3: say so rather than letting it
silently disappear from a table. `time_spread_pct` is the spread of a point's time across its
rounds and passes: it is the honest error bar of a campaign, and usually wider than a single
`ci95%`, since it includes what the machine did between rounds, which one measurement cannot see.

## 6. What you can conclude, and what you cannot

| Claim | What it needs | On an unstable machine |
|---|---|---|
| Two kernels or formats give the same result | `verification.passed` | Valid anywhere |
| A format's padding (`fill_ratio`, `stored_values`), a matrix's structure, the traffic models | Nothing: they are structural | Valid anywhere, and reproducible on any machine |
| "A is faster than B", in the same campaign | Shuffled order, several rounds, flagged records removed, a spread across rounds smaller than the difference | Valid, **stating the spread**; do not quote the ratio if it is inside the spread |
| "A reaches X% of the machine's bandwidth" | `bandwidth` measured in the same run | Meaningful as a share of **that run's** ceiling; absolute only if the end-of-run bandwidth warning did not fire |
| How a point scales with threads | `--threads` with `--thread-rounds`, `strong_scaling` | Valid with care: throttling often hits the high thread counts first |
| An absolute GFLOP/s or GB/s to cite | `ac` power, normal mode, steady probe across the sweep, matrix beyond the cache | **Do not**: it describes the machine's state as much as the code |
| One machine against another | Each measured in good condition | **Do not** from an unsteady one |

When in doubt, the question is: *would this conclusion survive the machine having been 10% faster
or slower at a random moment?* Relative comparisons inside one shuffled, repeated campaign do;
absolute figures do not.

## 7. What to report with a number

The machine (`provenance.cpu_model`, threads, placement) and the state it was in
(`environment`: power, mode, probe drift); the build (`kokkos_version`, `cxx_compiler`, flags,
`git_sha` without `-dirty`) and, for SIMD kernels, `simd_width`; the matrix (generator and
parameters, `rows`, `nnz`, `working_set_bytes` against `llc_bytes`); the protocol (rounds, passes,
`target_ci`, how many points were set aside as unsteady); and the figure with its spread across
rounds, not a bare median.

## Known traps

- **A time marked `!`** is a point so short that the timing is over 5% of it: a cache-resident
  matrix, usually. Use a bigger one, or `batch: auto`; do not quote it.
- **A fraction of bandwidth above 100%** is cache, not memory. The matrix is too small.
- **`gbps_max` is a bound, not a measurement:** it assumes no reuse of `x`. Both bounds are
  always given for that reason; quoting one is picking.
- **The clock probe measures the core clock, not memory.** A bandwidth-bound kernel can be slowed
  by something it does not see, and a core held down for a whole sweep shows no drift inside any
  point: that is what comparing points against the best of the file (`flag_unsteady`) and the OS
  fields are for.
- **Rows of unequal length cost unequal time.** A static split gives every thread the same number
  of rows, and on a power-law graph a few threads then hold most of the entries: the scaling you
  measure is the matrix's imbalance, not the kernel's. `notes.static_imbalance` says how much
  (structurally, with no timing), and `schedule: balanced` or `dynamic` on the hand-rolled kernels
  is the remedy to compare against. KokkosKernels' `spmv` picks its own.
- **Performance and efficiency cores** (Apple silicon, recent Intel): counts past the number of
  fast cores add slower ones. An efficiency that falls there is the hardware, not the kernel.
- **NUMA on a multi-socket machine** is not validated: Kokkos copies host data in parallel so the
  threads that first touch a part place it, but this has not been checked on one.
- **Padding is traffic, not work:** a padded format moves more bytes for the same flops, which is
  its cost, and `GFLOP/s` stays comparable across formats because flops count only useful entries.
- **A reordering costs once** (`reorder_time_s`), not per SpMV: say which you are comparing.
- **The default algorithm is not always the fast one.** On a GPU, KokkosKernels' `default` BSR
  SpMV can be the vendor library's: on an MI250X and an MI300A it was the faster one for blocks
  of 4 and about twice slower than `native` for blocks of 10 in fp32. Measure both before
  comparing a hand-rolled kernel with "KokkosKernels".
- **On a GPU the clock is not watched.** `environment.*` samples the host's CPU: a steady record
  there says nothing about the device. Rounds and the confidence interval still do.
- **`flush_cache` is off** and unvalidated; the cache regime is set by the matrix size.
