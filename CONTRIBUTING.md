# Contributing

## What SLAKO measures, and what it refuses to measure

SLAKO produces numbers meant to be quoted in an upstream issue. That sets the
bar for a contribution: a change is welcome when it makes a measurement more
faithful or more reproducible, and rejected when it makes one look better.

Concretely, a pull request must not:

- move work out of the timed region that a real application would pay for;
- disable verification to make a configuration pass;
- introduce a derived metric computed anywhere other than `DerivedMetrics`;
- report a single bandwidth figure where the two bounds disagree.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH=/path/to/kokkos-install
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Tests compile with `-UNDEBUG` so that `assert()` survives the release build
type. A test that silently asserts nothing is worse than no test, because it
inspires confidence.

## Formatting

```bash
cmake --build build --target slako-format
```

Uses clang-format **22.1.8** (`pip install --user clang-format==22.1.8`).
Output differs between major versions, so the version is pinned: without it,
two contributors reformat each other's code back and forth on every commit.

Keep formatting commits separate from functional ones. A mechanical diff mixed
with a real change is a diff nobody can review.

## Adding a kernel

Implement `slako::Kernel` and add one `SLAKO_REGISTER` line at the bottom of
your `.cpp`. There is no central switch statement to edit, so two contributors
can add two kernels without touching the same line.

A kernel that needs its own parameter (a tile size, a tolerance, a slice
count) declares it in the experiment YAML rather than as a new axis:
`kernels: [{name: my_kernel, params: {tile: "8"}}]`. Read it back from
`RunContext::options` in `setup()`. Nothing outside the kernel that declared
a key ever looks at it -- the same free-form, uninterpreted pattern
`matrices[].params` already uses for a `MatrixSource`.

A kernel must honour the `arith`, `index_type` and `num_vectors` axes
(`RunContext::arith`, `index_type`, `num_vectors`) and report the ones it ran
with in `metadata()` (`arith`, `index_type`, `num_vectors`), or refuse them in
`setup()`: the runner fails any point that asks for a non-default value from a
kernel that does neither. The two
in-tree kernels are templates on `<Scalar, Index, Value>` (vectors, index, matrix values; they differ for mixed precision) behind a
`TypeDispatchedKernel`; see `kernels/TypeDispatch.hpp`, and use
`make_random_x` and `to_result` (`kernels/KernelUtil.hpp`) so that `x` and the
returned result stay fp64-comparable across widths. For several vectors,
`MultiVectorBuffers` (`kernels/MultiVector.hpp`) owns X and Y, fills column `j`
from `seed + j`, handles a reordered operator and checks the columns against your
single-vector path: write the one-pass loop and hand it that path.

The contract that matters:

- `setup()` is untimed by contract, but measured and reported
- `run()` performs exactly one invocation and does **not** fence -- the
  runner fences, so every kernel is accounted for identically
- `cost()` returns the analytic flops and bytes for one call, in the
  useful-flops / real-bytes convention `Result.hpp` documents -- `DerivedMetrics`
  turns this into GFLOP/s and GB/s in exactly one place, so a kernel must not
  compute a rate itself
- `result()` returns the device output vector, if any. The runner uses it to
  build the sweep's reference point and to verify every other point against
  it. Return `{}` (the default) when the kernel has no vector output;
  verification is then skipped for it rather than faked

## Adding a matrix source

Implement `slako::MatrixSource` (one method, `load()`) and register it with
`SLAKO_REGISTER(MatrixSourceRegistry, ...)`. Hand back a `MatrixBundle` with
the host-side fp64 CSR filled in; call `compute_stats()` on it (the caller in
`load_matrix_cached` already does this, so a source itself only builds the
graph and values, never the derived structural fields).

Read `src/io/DgStructuredSource.cpp` before adding a third source alongside
`dg_structured` and `matrix_market`: a source that *generates* a matrix from a
handful of parameters is strongly preferred over one that reads a file, for
the reason `data/README.md` gives -- it is what makes a result reproducible by
someone with no access to your data.

## Adding an axis value

Add the enum value and its string mapping in `core/Types.cpp`
(`to_string` / `from_string` / `accepted_values`), then list the value in an
experiment YAML. `ExperimentSpec::validate()` rejects any axis name or value
it does not recognize by design: a typo in a sweep must fail loudly, not
silently shrink the sweep by one point. This also means existing result files
stay valid when a new value is enabled -- the record schema only changes when
an axis itself is added or removed, never when a value is.

## Pull requests

- One topic per PR. A formatting-only diff (`slako-format`) never rides
  alongside a functional change -- see "Formatting" above.
- A new kernel or matrix source needs a registration test in the style of
  `tests/test_core.cpp`'s `DummyRegistry` fixture at minimum; a numerical one
  where the kernel's correctness isn't otherwise obvious.
- Update the docs a user reads when behaviour changes (`README.md`,
  `docs/EXPERIMENTS.md`, `docs/RESULTS.md`) and add a line to `CHANGELOG.md` for
  anything a user would notice. A new matrix source or kernel belongs in
  `docs/EXPERIMENTS.md` and `docs/RESULTS.md`'s tables.
- Point to `docs/ARCHITECTURE.md` in the PR description for any decision that
  is not obvious from the diff itself -- that file exists so a reviewer does
  not have to reconstruct the reasoning from the code alone, and so it does
  not have to be reconstructed again the next time the same question comes up.

## License and sign-off

SLAKO is distributed under CeCILL-B (see `LICENSE`). By submitting a change you
agree that your contribution is licensed under the same terms. You keep the
copyright on what you write; the project asks only for the right to distribute
it under CeCILL-B.

Each commit must carry a `Signed-off-by:` line, which is your statement that
you wrote the change (or have the right to submit it) and that you agree to the
[Developer Certificate of Origin](https://developercertificate.org/):

```bash
git commit -s -m "your message"
```

Use your real name and an address you are happy to see in the public history.
A pull request with unsigned commits will be asked to amend them before review
-- `git rebase --signoff main` adds the line to a whole branch.

New files start with `SPDX-License-Identifier: CeCILL-B` as their first line,
like the existing ones.
