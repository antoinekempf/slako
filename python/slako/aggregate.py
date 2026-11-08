# SPDX-License-Identifier: CeCILL-B
"""Load and compare SLAKO JSONL result files.

This is deliberately thin: the C++ engine already computes every derived
metric in exactly one place (``DerivedMetrics``, see
``src/engine/Reporter.cpp``). This module does not recompute anything --
it only flattens records into a table and joins rows against a baseline.
Recomputing a rate here would create a second place that can disagree with
the one the record was published with.
"""
from __future__ import annotations

import json
from typing import Mapping, Sequence

import pandas as pd

__all__ = ["load", "speedup"]


def load(path: str) -> pd.DataFrame:
    """Load one SLAKO JSONL result file into a flat DataFrame, one row per record.

    Nested objects are flattened with ``.`` (``derived.gflops``,
    ``provenance.git_sha``, ``matrix_stats.rows``, ...), except ``config``,
    which is flattened under the ``cfg.`` prefix -- the sweep axes are what
    you filter and group by, so they get the short, grep-able name.

    A file produced by more than one ``slako_engine run`` (or concatenated
    from several machines, which is an intended workflow -- see
    docs/ARCHITECTURE.md) may contain several records with the same
    ``run_id``. They are not deduplicated here: which one is authoritative
    is a decision for the caller, not something this loader should guess.
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    df = pd.json_normalize(records, sep=".")
    df = df.rename(columns=lambda c: "cfg." + c[len("config."):]
                    if c.startswith("config.") else c)
    return df


def speedup(
    df: pd.DataFrame,
    baseline: Mapping[str, object],
    by: Sequence[str] | None = None,
    value_col: str = "derived.gflops",
) -> pd.DataFrame:
    """Speedup of every row relative to its matching baseline row.

    ``baseline`` selects the reference configuration, e.g.
    ``{"cfg.format": "csr"}``. By default every other row is matched to its
    baseline by ``matrix_id`` alone -- the reading implied by that example.
    This deliberately does NOT also hold every other ``cfg.*`` axis fixed:
    in the V0 experiment CSR only exists at ``block_size=1`` (see
    ``experiments/v0_spmv.yaml``), so a baseline additionally grouped by
    ``cfg.block_size`` would match no BSR row except ``block_size=1`` and
    silently produce ``NaN`` speedups everywhere else -- a wrong join that
    looks like missing data instead of a bug.

    Pass `by` to require additional axes to match (e.g.
    ``by=["matrix_id", "cfg.spmv_algorithm"]``) when the baseline itself
    varies over them and holding them fixed is the intended comparison.
    """
    by = ["matrix_id"] if by is None else list(by)

    mask = pd.Series(True, index=df.index)
    for col, val in baseline.items():
        mask &= df[col] == val

    ref = df.loc[mask, by + [value_col]].rename(columns={value_col: "_baseline"})
    if ref.duplicated(subset=by).any():
        raise ValueError(
            "slako: more than one baseline row matches "
            f"{dict(baseline)!r} for the same {by} -- narrow `baseline` or `by`. "
            "Most often the file holds several runs: `slako_engine run` appends "
            "to results/<name>.jsonl instead of overwriting it. Delete the file "
            "before a fresh run, or keep one record per run_id, e.g. "
            "`df.sort_values('provenance.timestamp_utc').drop_duplicates("
            "['run_id', 'provenance.cpu_model', 'provenance.exec_space', "
            "'provenance.concurrency'], keep='last')`."
        )

    out = df.merge(ref, on=by, how="left")
    out["speedup"] = out[value_col] / out["_baseline"]
    return out.drop(columns="_baseline")
