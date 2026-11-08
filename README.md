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
| format | CSR, BSR | ELLPACK, hybrid |
| arithmetic | fp64 | fp32, mixed fp32/fp64, Ozaki splitting |
| ordering | natural, RCM (on the graph of blocks for BSR) | nested dissection |
| kernel | SpMV | SpGEMM, CG, preconditioners |
| parallelism | single node | MPI |

Kernels registered today: `spmv` (KokkosKernels, CSR and BSR) and `spmv_simd`
(a hand-rolled `Kokkos::simd` CSR SpMV, to compare against it).

**Platforms.** Linux is the target (x86_64 and aarch64, workstation or
cluster). Validated execution spaces: Serial and OpenMP. GPU backends (CUDA,
HIP, SYCL) are not tested; `spmv_simd` in particular is host-only. macOS builds
and runs but is a development platform: some provenance fields
(`cpu_model`, `llc_bytes`) may be reported as unknown there.

Axes frozen to a single value are still present in the schema, in the `run_id`
and in every record. Enabling a new value later does not change the result
format, so results archived today stay joinable with results produced next year.

## Requirements

- CMake >= 3.23 and a C++20 compiler (Kokkos 5.x requires C++20)
- Kokkos and KokkosKernels >= 5.2, **installed externally**

yaml-cpp and nlohmann/json are fetched at configure time; they are
implementation details of the parser and the reporter and never appear in a
measurement.

**Build Kokkos and KokkosKernels position-independent.** `libslako` is a shared
library, so on Linux the static Kokkos archives must be compiled with
`-DCMAKE_POSITION_INDEPENDENT_CODE=ON` (or built shared with
`-DBUILD_SHARED_LIBS=ON`); otherwise linking fails with
`relocation R_X86_64_TPOFF32 ... can not be used when making a shared object`.
Pass the same flag to both Kokkos and KokkosKernels.

**Build Kokkos for the machine you measure on.** A Kokkos configured without an
architecture flag (e.g. `-DKokkos_ARCH_NATIVE=ON`, or the specific
`Kokkos_ARCH_*` for your CPU) still works and still verifies, but its numbers
describe a generic build, and `spmv_simd` silently degrades to a scalar loop
(`simd_width: 1` in the record). Kokkos and KokkosKernels versions, and the
exec space, are recorded in every line, so a result states what it was
measured against.

**Offline machines (cluster login or compute nodes).** The two fetched
dependencies need network access at configure time. Download their release
tarballs once (URLs and hashes are in `CMakeLists.txt`), then point CMake at
them:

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
  -DCMAKE_PREFIX_PATH=/path/to/kokkos-install
cmake --build build -j
ctest --test-dir build

./build/slako_engine env                               # environment provenance
./build/slako_engine expand experiments/v0_spmv.yaml   # inspect the sweep
./build/slako_engine run    experiments/v0_spmv.yaml   # measure
```

Output is JSON Lines under `results/`, plus a table on stdout.

## Analysis (optional, Python)

`python/` is a small, separate package: loading and joining JSONL is not part
of a measurement, so it never touches the C++ build.

```bash
pip install -e python/
```

```python
from slako.aggregate import load, speedup
df = load("results/v0_dg_diffusion_spmv.jsonl")
speedup(df, baseline={"cfg.format": "csr"})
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

Working single-node SpMV benchmark with verified CSR and BSR paths. Known
limitations are listed in `docs/ARCHITECTURE.md`.

## Contributing

See `CONTRIBUTING.md` -- what a pull request must not do, how to add a
kernel/matrix source/axis value, and the build/format/test loop.

## License

CeCILL-B (see `LICENSE`), a permissive free-software licence from CEA, CNRS and Inria.
Kokkos and KokkosKernels are Apache-2.0 with LLVM exception; they are installed
externally and not redistributed here.