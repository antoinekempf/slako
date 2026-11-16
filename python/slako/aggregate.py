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

__all__ = ["load", "speedup", "collapse_rounds"]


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


# What identifies the same point measured on the same machine across rounds (and
# across the runs of a file that concatenates several machines).
_POINT_KEYS = [
    "run_id",
    "provenance.cpu_model",
    "provenance.exec_space",
    "provenance.concurrency",
]


def collapse_rounds(df: pd.DataFrame, how: str = "median") -> pd.DataFrame:
    """One row per point from a file whose sweep was run in several rounds.

    ``measure.rounds`` > 1 gives a point one record per round (``round`` tells them
    apart). This reduces them to a single row: the timings (``derived.time_s``) are
    combined across rounds with ``how`` -- ``"median"`` (the default) or
    ``"min"`` -- and the rates that follow from them (``derived.gflops``,
    ``derived.gbps_min``, ``derived.gbps_max``) accordingly (median, or the best
    rate for ``"min"``). Every other column is taken from the point's first round.

    Two columns are added: ``rounds``, the number of records combined, and
    ``time_spread_pct``, the spread of the point's time across rounds,
    ``(max - min) / median`` in percent. That spread is the useful part: a point
    measured on a machine that moved between rounds is a point whose figure
    depends on when it ran, and it shows here.

    Points are told apart by ``run_id`` and the machine identity in ``provenance``
    (CPU model, execution space, concurrency), so a file concatenated from several
    machines is reduced per machine.
    """
    if how not in ("median", "min"):
        raise ValueError("slako: collapse_rounds `how` must be 'median' or 'min'")
    keys = [k for k in _POINT_KEYS if k in df.columns]
    if "run_id" not in keys:
        raise ValueError("slako: collapse_rounds needs a `run_id` column")

    order_cols = [c for c in ("round", "timestamp_utc") if c in df.columns]
    ordered = df.sort_values(order_cols, kind="stable") if order_cols else df
    groups = ordered.groupby(keys, sort=False, dropna=False)

    out = groups.first().reset_index()
    time_col = "derived.time_s"
    rate_cols = [c for c in ("derived.gflops", "derived.gbps_min", "derived.gbps_max")
                 if c in df.columns]

    t = groups[time_col]
    out[time_col] = (t.median() if how == "median" else t.min()).values
    for c in rate_cols:
        r = groups[c]
        out[c] = (r.median() if how == "median" else r.max()).values

    out["rounds"] = groups.size().values
    med = t.median().values
    spread = (t.max().values - t.min().values) / med * 100.0
    out["time_spread_pct"] = spread
    return out
