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

The contract that matters:

- `setup()` is untimed by contract, but measured and reported
- `run()` performs exactly one invocation and does **not** fence
- `cost()` returns