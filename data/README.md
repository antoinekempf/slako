# Test operators

Matrices are **not** committed: they are large and machine-independent only in
principle. This directory holds the manifest below, plus at most tiny fixtures
used by the unit tests.

Each entry records where an operator came from and what it discretizes, because
a benchmark result is only interpretable if the operator is. In particular,
DOF-per-cell determines which `block_size` values are physically meaningful:
for DG-Q1 in 3D a cell contributes (p+1)^3 = 8 DOFs, so block_size=8 makes one
block correspond to exactly one cell, and every divisor of 8 leaves the fill
ratio at 1.0.

The three exported operators below come from the author's own DG neutron
diffusion code and are **not distributed with SLAKO**: they are listed so the
sizes and regimes are documented, not so you can download them. Everything in
`experiments/` runs on `dg_structured` and needs none of them.

| id | origin | discretization | mesh | rows | nnz | DOF/cell | regime |
|---|---|---|---|---|---|---|---|
| `small_q1` | diffusion-dg | DG-Q1 3D | 10x10x10 | 8 000 | 409 600 | 8 | fits in LLC |
| `medium_q1` | diffusion-dg | DG-Q1 3D | 32x32x32 | 262 144 | 14 286 848 | 8 | exceeds LLC |
| `medium_q2` | diffusion-dg | DG-Q2 3D | 32x32x32 | 884 736 | 162 736 128 | 27 | exceeds LLC |

`small_q1` is kept deliberately: two matrices identical in structure, one in
cache and one not, measured on the same machine and written to the same result
file, is a measurement of the cache/memory regime itself. Its bandwidth figures
exceed what the hardware can deliver and are not meant to be read as memory
throughput -- compare `working_set_bytes` against `llc_bytes` in any record.

To add an operator: export it as MatrixMarket (`coordinate real general`), add
a row here, and reference it from an experiment YAML.

Most experiments should use `dg_structured` rather than an exported file: it
needs no data transfer and lets anyone reproduce a measurement. The exported
matrices above are kept to validate the generator and for anything sensitive to
the actual coefficients.
