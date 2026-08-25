# SLAKO — Sparse Linear Algebra Kernel Optimization

A reproducible benchmark platform for sparse linear algebra kernels, built on
[Kokkos](https://github.com/kokkos/kokkos) and
[KokkosKernels](https://github.com/kokkos/kokkos-kernels).

SLAKO answers one question well: **for a given sparse operator, what does
changing the storage format, the block size, the arithmetic or the kernel
algorithm actually cost on this machine?** — and produces an answer someone
else can reproduce, join with their own, and act on.

The driving test case is the discontinuous-Galerkin neutron diffusion operator
arising in Diffusion Synthetic Acceleration, but nothing in the framework is
specific to it: any MatrixMarket operator works.

## Scope

| Axis | Now | Planned |
|---|---|---|
| format | CSR, BSR | ELLPACK, hybrid |
| arithmetic | fp64 | fp32, mixed fp32/fp64, Ozaki splitting |
| ordering | natural | RCM, nested dissection |
| kernel | SpMV | SpGEMM, CG, preconditioners |
| parallelism | single node | MPI |

Axes frozen to a single value are still present in the schema, in the `run_id`
and in every record. Enabling a new value later does not change the result
format, so results archived today stay joinable with results produced next year.

## Requirements

- CMake ≥ 3.23, a C++20 compiler (Kokkos 5.x requires C++20)
- Kokkos and KokkosKernels ≥ 5.2, **installed externally** — see below

yaml-cpp and nlohmann/json are fetched at configure time; they are
implementation details of the parser and the reporter and never appear in a
measurement.

## Quick start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH=/path/to/kokkos-install
cmake --build build -j
ctest --test-dir build

./build/slako_engine env                                  # environment provenance
./build/slako_engine expand experiments/v0_spmv.yaml      # inspect the sweep
./build/slako_engine run    experiments/v0_spmv.yaml      # measure
```

Output is JSON Lines under `results/`, plus a table on stdout.

```python
from slako.aggregate import load, speedup
df = load("results/v0_dg_diffusion_spmv.jsonl")
speedup(df, baseline={"cfg.format": "csr"})
```

## How the engine works