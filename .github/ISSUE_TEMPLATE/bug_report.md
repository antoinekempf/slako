---
name: Bug report
about: Something is wrong, or a number looks wrong
labels: bug
---

**What happened, and what you expected**

**Paste the output of `./build/slako_engine env`**

It records the SLAKO commit, the Kokkos and KokkosKernels versions, the compiler
and flags, the execution space, the threads and your CPU. It does not contain
your hostname.

```
```

**The experiment**

Attach the YAML, or say which one of `experiments/` and what you changed. If the
problem is a measurement, attach the one JSONL record (one line) it comes from:
it carries its own provenance.

**How Kokkos was built** (backends, architecture flag, `-fPIC`), if it may matter.
