# SLAKO -- Sparse Linear Algebra Kernel Optimization

A reproducible benchmark platform for sparse linear algebra kernels, built on
[Kokkos](https://github.com/kokkos/kokkos) and
[KokkosKernels](https://github.com/kokkos/kokkos-kernels).

SLAKO answers one question well: **for a given sparse operator, what does
changing the storage format, the block size, the arithmetic or the kernel
algorithm actually cost on this machine?** -- and produces an answer someone
else can reproduce, join with their own, and act on.

The driving test case is the discontinuous-Galerkin neutron diffusion operator
arising in Diffusion Synthetic Acceleration, but nothing in the framework is
specific to it: any MatrixMarket operator works.

## Scope

| Axis | Now | Planned |
|---|---|---|
| format | CSR, BSR, ELLPACK, SELL-C-sigma, block ELLPACK | hybrid |
| arithmetic | fp64, fp32, mixed (fp32 matrix, fp64 vectors) | Ozaki splitting |
| index width | int32, int64 | |
| ordering | natural, RCM, random, degree (all on the graph of blocks for BSR) | nested dissection |
| kernel | SpMV, SpMM (several right-hand sides), unpreconditioned CG | SpGEMM, preconditioners |
| parallelism | single node | MPI |

Kernels registered today:

- `spmv`: KokkosKernels, for CSR, BSR and ELLPACK (one or several vectors, except
  ELLPACK, whose KokkosKernels SpMV is rank-1 only).
- `spmv_simd`: a hand-rolled CSR SpMV with explicit `Kokkos::simd`, to compare
  against it.
- `spmv_sell`: a hand-rolled SELL-C-sigma SpMV. KokkosKernels 5.2.2 only has a
  single-slice ELLPACK, which is the `ell` format and the one-slice limit of `sell`.
- `spmv_sell_simd`: the same SELL loop with explicit `Kokkos::simd`, one vector.
- `spmv_bsr_simd`: a hand-rolled BSR SpMV with explicit `Kokkos::simd`, blocks
  repacked column-major so that SIMD runs across the rows of a block (block sizes
  2, 4, 8, 16; `params: {abi: scalar}` runs the same loop on one lane).
- `spmv_bell`, `spmv_bell_team`: a hand-rolled block ELLPACK SpMV written for GPUs, one
  thread per row, or teams of `params: {team_cells: N}` block rows that share their `x`
  entries through scratch memory.
- `cg_csr`, `cg_bsr`, `cg_bsr_simd`, `cg_bsr_scalar`: unpreconditioned CG with a
  fixed iteration count, the same BLAS-1 code around four SpMVs (KokkosKernels on
  CSR and on BSR, `spmv_bsr_simd`'s loop native and on the scalar ABI), so the
  variants differ by the SpMV only.

The SIMD kernels are scalar loops on a Kokkos built without an architecture flag
(`simd_width: 1` in the record): build Kokkos for the machine to compare them.

**Platforms.** Linux is the target (x86_64 and aarch64, workstation or
cluster). Validated execution spaces: Serial, OpenMP and HIP (AMD MI250X
and MI300A, ROCm 6.4). CUDA and SYCL are not tested. On a GPU the SIMD kernels run on one
lane and say nothing of interest. macOS builds
and runs but is a development platform: some provenance fields
(`cpu_model`, `llc_bytes`) may be reported as unknown there.

Axes frozen to a single value are still present in the schema, in the `run_id`
and in every record. Enabling a new value later does not change the result
format, so results archived today stay joinable with results produced next year.

## Requirements

- CMake >= 3.23 and a C++20 compiler (Kokkos 5.x requires C++20)
- Kokkos and KokkosKernels >= 5.2, **installed** (not only built) **externally**
- Python 3.9+ with pandas, only for the optional analysis package

yaml-cpp and nlohmann/json are fetched at configure time; they are
implementation details of the parser and the reporter and never appear in a
measurement. See "Offline machines" below if your build host has no network.

### Building Kokkos and KokkosKernels

SLAKO measures *your* Kokkos, so it does not ship one. These commands are the
ones used by the CI (Kokkos and KokkosKernels 5.2.2, Linux x86_64, gcc), plus an
architecture flag. Adapt the prefix and the backends:

```bash
PREFIX=$HOME/kokkos-install

git clone --depth 1 --branch 5.2.2 https://github.com/kokkos/kokkos.git
cmake -S kokkos -B kokkos-build \
  -DCMAKE_INSTALL_PREFIX=$PREFIX -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_STANDARD=20 -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DKokkos_ARCH_NATIVE=ON \
  -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=ON \
  -DKokkos_ENABLE_TESTS=OFF -DKokkos_ENABLE_EXAMPLES=OFF
cmake --build kokkos-build -j --target install

git clone --depth 1 --branch 5.2.2 https://github.com/kokkos/kokkos-kernels.git
cmake -S kokkos-kernels -B kokkos-kernels-build \
  -DCMAKE_INSTALL_PREFIX=$PREFIX -DCMAKE_PREFIX_PATH=$PREFIX \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DKokkosKernels_ENABLE_TESTS=OFF -DKokkosKernels_ENABLE_EXAMPLES=OFF \
  -DKokkosKernels_ENABLE_TPL_BLAS=OFF -DKokkosKernels_ENABLE_TPL_LAPACK=OFF \
  -DKokkosKernels_INST_DOUBLE=ON -DKokkosKernels_INST_FLOAT=OFF \
  -DKokkosKernels_INST_COMPLEX_DOUBLE=OFF -DKokkosKernels_INST_COMPLEX_FLOAT=OFF \
  -DKokkosKernels_INST_ORDINAL_INT=ON -DKokkosKernels_INST_ORDINAL_INT64_T=OFF \
  -DKokkosKernels_INST_OFFSET_INT=ON -DKokkosKernels_INST_OFFSET_SIZE_T=OFF
cmake --build kokkos-kernels-build -j --target install
```

The `KokkosKernels_INST_*` lines restrict the explicit instantiations to what
SLAKO uses (`double`, `int` ordinals, `int` offsets), which shortens the build
considerably; they change nothing about the results.

- **Position-independent code is required.** `libslako` is a shared library, so
  on Linux static Kokkos archives built without `-fPIC` fail to link with
  `relocation R_X86_64_TPOFF32 ... can not be used when making a shared object`.
  Use `-DCMAKE_POSITION_INDEPENDENT_CODE=ON` for both packages (or
  `-DBUILD_SHARED_LIBS=ON`).
- **Build for the machine you measure on.** `-DKokkos_ARCH_NATIVE=ON` (or the
  specific `Kokkos_ARCH_*` for your CPU). Without an architecture flag Kokkos
  still works and still verifies, but its numbers describe a generic build, and
  `spmv_simd` silently degrades to a scalar loop (`simd_width: 1` in the
  record), as do `spmv_sell_simd`, `spmv_bsr_simd` and `cg_bsr_simd`. Kokkos and KokkosKernels versions and the execution space are
  recorded on every line, so a result states what it was measured against.
- **No OpenMP in your compiler** (Apple clang, for one)? Build Serial only, or
  install `libomp` and add
  `-DOpenMP_ROOT=/opt/homebrew/opt/libomp -DOpenMP_CXX_FLAGS="-Xpreprocessor;-fopenmp;-I/opt/homebrew/opt/libomp/include" -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=/opt/homebrew/opt/libomp/lib/libomp.dylib`
  to the Kokkos configure (tested on an M2).
- **AMD GPU:** compile Kokkos, KokkosKernels and SLAKO with `-DCMAKE_CXX_COMPILER=hipcc`,
  Kokkos with `-DKokkos_ENABLE_HIP=ON` and the architecture (`-DKokkos_ARCH_AMD_GFX90A=ON`
  for MI250X, `-DKokkos_ARCH_AMD_GFX942_APU=ON` for MI300A, which also needs
  `HSA_XNACK=1` at run time).
- CUDA and SYCL are not tested.

### Offline machines (cluster login or compute nodes)

The two fetched dependencies need network access at configure time. Download
their release tarballs once (URLs and hashes are in `CMakeLists.txt`), then
point CMake at them:

```bash
cmake -S . -B build \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_YAML-CPP=/path/to/yaml-cpp-0.8.0 \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/path/to/json
```

or set `FETCHCONTENT_BASE_DIR` to a shared directory populated from a machine
that has network access.

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH=$HOME/kokkos-install
cmake --build build -j
ctest --test-dir build

./build/slako_engine env                               # environment provenance
./build/slako_engine validate experiments/v0_spmv.yaml # check the file
./build/slako_engine expand experiments/v0_spmv.yaml   # inspect the sweep
./build/slako_engine run    experiments/v0_spmv.yaml   # measure
./build/slako_engine bandwidth                         # the memory-bandwidth ceiling
```

With an OpenMP build, set the thread count and placement yourself, and keep
them the same between points you want to compare:

```bash
OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=threads \
  ./build/slako_engine run experiments/v0_spmv.yaml
```

To see how a sweep scales, let the driver do it: `--threads 1,2,4,8` runs the
experiment once per thread count (a process each, placement set for you unless you
set it) into the same result file; see "Several thread counts at once" in
`docs/EXPERIMENTS.md`.

Output is a table on stdout and **JSON Lines under `results/`, relative to where
you run the command**. The file is appended to, not overwritten: delete it
before a fresh run (see [docs/RESULTS.md](docs/RESULTS.md)). Each line is one
measured point, with the provenance needed to reproduce it.

The shipped experiments take about a minute (`v0_spmv`) to a few minutes
(`rcm_reordering`, which builds a 2-million-node mesh), on a laptop. To measure your own
matrix, write a small YAML around a MatrixMarket file: see
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Documentation

| | |
|---|---|
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | write an experiment: every key, axis and matrix source |
| [docs/METHOD.md](docs/METHOD.md) | run a campaign you can trust: before, during, after, and what you can and cannot conclude on a machine that is not in perfect condition |
| [docs/RESULTS.md](docs/RESULTS.md) | read a result: the record, the conventions, how to compare and what to check before quoting a number |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | why it is built the way it is, and the decisions deliberately not taken |
| [CONTRIBUTING.md](CONTRIBUTING.md) | add a kernel, a matrix source or an axis value; build, format, test; sign-off |
| [CHANGELOG.md](CHANGELOG.md) | what changed between releases |

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `CMake Error ... SLAKO needs Kokkos >= 5.2 AND KokkosKernels` | not installed or not visible: set `CMAKE_PREFIX_PATH` to the install prefix |
| link error `R_X86_64_TPOFF32 ... shared object` | Kokkos/KokkosKernels built without `-fPIC`: rebuild with `-DCMAKE_POSITION_INDEPENDENT_CODE=ON` |
| configure fails downloading yaml-cpp or nlohmann/json | no network on this host: see "Offline machines" |
| `unknown key 'x' in measure (known: ...)` | the parser rejects what it does not recognise; fix the typo |
| `Kokkos::OpenMP::initialize WARNING: OMP_PROC_BIND ...` | not an error: set `OMP_PROC_BIND=spread OMP_PLACES=threads` for meaningful OpenMP numbers |
| `cpu_model: unknown`, `llc_bytes: 0` in a record | unsupported platform or libc for that probe; the record says it rather than guessing |
| `more than one baseline row matches` in `speedup` | the JSONL holds several runs of the same experiment; see docs/RESULTS.md |
| a point has `ok: false` | its `error` says why (for instance a block size that does not divide the row count); the rest of the sweep ran |

## Analysis (optional, Python)

`python/` is a small, separate package: loading and joining JSONL is not part
of a measurement, so it never touches the C++ build.

```bash
pip install -e python/
```

```python
from slako.aggregate import load, speedup
df = load("results/v0_dg_diffusion_spmv.jsonl")
speedup(df, baseline={"cfg.format": "csr"})[
    ["cfg.format", "cfg.block_size", "derived.gflops", "speedup"]]
```

## How the engine works

```text
YAML -> ExperimentSpec -> [RunSpec] -> Runner -> [RunRecord] -> JSONL
        (parse)           (cartesian   (one per   (one per
                           product,     resolved   measured
                           constrained) point)     point)
```

Per point, in order:

1. **resolve** -- kernel from the registry, matrix from a process-wide cache
2. **setup** -- conversion, handle creation, allocation; untimed by contract
   but measured and reported as `setup_time_s`
3. **warmup** -- `measure.warmup` invocations, discarded
4. **measure** -- repeat until *both* `repetitions` and `min_time_s` are met;
   fence after each invocation; **one sample per repetition**, never a total
   divided by N
5. **verify** -- relative 2-norm against this matrix's reference point, on
   device
6. **emit** -- one self-contained record, flushed immediately

A point that throws is recorded with `ok: false` and its message; the sweep
continues. Records are streamed, so a job killed by a scheduler wall clock
keeps everything completed so far.

## Measurement conventions

These are the choices that make cross-format numbers mean something. They are
applied in exactly one place (`DerivedMetrics`) so every consumer agrees.

**FLOPs count useful work**: `2 * nnz_useful`, identical for CSR and BSR on the
same matrix. A BSR run padding blocks with structural zeros is therefore
penalised rather than credited for arithmetic on zeros.

**Bytes count real traffic**: padded block values for BSR, stored values for
CSR, and one column index per *block* rather than per nonzero. Every record
carries `fill_ratio = stored_values / nnz_useful`.

**Two bandwidth bounds are always emitted**: `gbps_min` assumes perfect reuse
of `x`, `gbps_max` assumes none. The truth is between them; publishing one
invites choosing the flattering one afterwards.

**Median and MAD**, not mean and standard deviation -- one preempted repetition
would dominate the latter, and on a shared machine there is always one. Raw
per-repetition samples are kept in the record so a reader can re-derive a
different statistic.

**`x` is random from a fixed seed**, and the seed is in the record. A constant
`x` makes every reduced-precision scheme look better than it is, because
cancellation never happens.

**Cache regime is controlled by matrix size, not by a software flush.** A
flush-based approach was implemented and could not be shown to evict anything
on x86 without external instrumentation, so it is off by default. Every record
carries `working_set_bytes` and `llc_bytes`: compare them to know whether a
measurement describes the cache or the memory system. A matrix that fits in
LLC reports a bandwidth no application will ever see.

## Dependency policy

- **found in the environment** -- anything that influences a measurement
  (Kokkos, KokkosKernels). A result must name the exact version it came from so
  a developer can reproduce it against their own branch. Pinning Kokkos as a
  submodule would freeze precisely the variable this framework exists to vary.
- **fetched at build time** -- anything that does not influence a measurement
  and clones quickly (yaml-cpp, nlohmann/json).

## Reproducing a result

Test matrices are not committed: a realistic DG operator exports to gigabytes
of MatrixMarket text. Instead, the `dg_structured` source generates the same
sparsity structure from four parameters, so an experiment is fully described by
its YAML file:

```yaml
  - id: gen_q1_32
    source: dg_structured
    params: {nx: 32, ny: 32, nz: 32, p: 1}
```

Generated and exported operators of the same configuration agree on both
structure and SpMV timings (see docs/ARCHITECTURE.md), so a result obtained on
one machine can be reproduced on another with no data transfer.

`fem_unstructured` generates the P1 finite-element Laplacian of a random Delaunay
tetrahedral mesh from `n`, a `seed` and a `numbering` (`random` or
`lexicographic`) -- a genuinely unstructured connectivity, still reproducible
from the YAML alone. It is what gives the `reorder` axis something to recover
(see `experiments/rcm_reordering.yaml`). The operator is the pure-Neumann
Laplacian: right for SpMV and ordering, not for solver studies.

V0 experiments use `dg_structured` exclusively for this reason. `matrix_market`
exists to validate the generator against a real export (see `data/README.md`)
and to accept a real operator later; it is not part of the V0 sweep.

## Extending

- **a kernel** -- implement `Kernel` (5 methods), add one `SLAKO_REGISTER`
  line. No central switch to edit, so two contributors never touch the same
  line. A kernel-specific parameter goes in
  `kernels: [{name: ..., params: {...}}]`, not a new axis -- see
  CONTRIBUTING.md.
- **a matrix source** -- implement `MatrixSource`, register it.
- **an axis value** -- add the enum value and its string mapping in
  `core/Types.cpp`, list it in the YAML. Existing records remain valid.

## Status

Version 0.2.0: a single-node SpMV and SpMM benchmark over CSR, BSR, ELLPACK and
SELL-C-sigma, with fp64 and fp32 values, 32- and 64-bit indices, four orderings, a
shuffled sweep order with rounds, a record of the CPU's actual speed around every
measurement, and a verification that cannot pass by omission; generated reproducible
test operators. Since 0.2.0 (unreleased): a hand-rolled SIMD BSR SpMV and
fixed-iteration CG kernels, a load-balancing `schedule` axis, mixed precision,
the cost of the timer measured on every run, AMD GPUs (HIP) and block ELLPACK. What changed, what is compatible and the known limitations are in
[CHANGELOG.md](CHANGELOG.md).

## Contributing

See `CONTRIBUTING.md` -- what a pull request must not do, how to add a
kernel/matrix source/axis value, and the build/format/test loop.

## License

CeCILL-B (see `LICENSE`), a permissive free-software licence from CEA, CNRS and Inria.
Kokkos and KokkosKernels are Apache-2.0 with LLVM exception; they are installed
externally and not redistributed here.