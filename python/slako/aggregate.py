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

__all__ = ["load", "speedup", "collapse_rounds", "flag_unsteady", "strong_scaling"]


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


def flag_unsteady(
    df: pd.DataFrame,
    drift_pct: float = 5.0,
    slow_pct: float = 10.0,
    spread_pct: float = 10.0,
) -> pd.DataFrame:
    """Mark the points that were measured while the machine's speed was not steady.

    Returns a copy of ``df`` with two columns added: ``unsteady`` (bool) and
    ``unsteady_reason`` (the reasons, ``"; "``-joined, or ``""``). A point is
    flagged when any of these holds, using the ``environment`` block that every
    record carries:

    * the clock probe moved **during** the point: ``|environment.clock_probe_drift_pct|``
      above ``drift_pct``;
    * the clock probe read **slower than the best seen** on the same machine in this
      file: ``environment.clock_probe_after`` more than ``slow_pct`` percent below the
      fastest probe reading of that machine (a machine held down for a whole sweep
      shows no drift inside any point, but it does show here against the points that
      ran before it was);
    * something the OS reports **changed** during the point (a ``"->"`` in
      ``environment.power_source``, ``low_power_mode``, ``cpu_governor`` or
      ``cpu_speed_limit``);
    * the point's time **spread across rounds** is above ``spread_pct`` percent
      (the ``time_spread_pct`` column that ``collapse_rounds`` adds, if present).

    It marks, it does not drop: whether a flagged point is still usable is the
    caller's call. Files without an ``environment`` block (written before it
    existed) are returned with nothing flagged.
    """
    out = df.copy()
    reasons = pd.Series([[] for _ in range(len(out))], index=out.index, dtype=object)

    def add(mask: pd.Series, text: str) -> None:
        for i in out.index[mask.fillna(False).to_numpy(dtype=bool)]:
            reasons.at[i] = reasons.at[i] + [text]

    drift = "environment.clock_probe_drift_pct"
    if drift in out.columns:
        d = pd.to_numeric(out[drift], errors="coerce")
        add(d.abs() > drift_pct, f"clock moved during the point (|drift| > {drift_pct:g}%)")

    after = "environment.clock_probe_after"
    if after in out.columns:
        a = pd.to_numeric(out[after], errors="coerce")
        keys = [k for k in _MACHINE_KEYS if k in out.columns]
        best = a.groupby([out[k] for k in keys]).transform("max") if keys else a.max()
        add(a < best * (1.0 - slow_pct / 100.0),
            f"clock probe more than {slow_pct:g}% below the best seen on this machine")

    for col in ("power_source", "low_power_mode", "cpu_governor", "cpu_speed_limit"):
        name = f"environment.{col}"
        if name in out.columns:
            add(out[name].astype(str).str.contains("->", regex=False),
                f"{col} changed during the point")

    if "time_spread_pct" in out.columns:
        add(pd.to_numeric(out["time_spread_pct"], errors="coerce") > spread_pct,
            f"time spread across rounds above {spread_pct:g}%")

    out["unsteady_reason"] = reasons.map("; ".join)
    out["unsteady"] = out["unsteady_reason"] != ""
    return out


# What identifies the machine a record was measured on.
_MACHINE_KEYS = ["provenance.cpu_model", "provenance.exec_space", "provenance.concurrency"]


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


def strong_scaling(
    df: pd.DataFrame,
    how: str = "median",
    baseline_threads: int | None = None,
) -> pd.DataFrame:
    """Speedup and parallel efficiency of every point against its thread count.

    ``slako_engine run exp.yaml --threads 1,2,4,8`` writes one record per point per
    thread count into the same file, told apart by ``provenance.concurrency``. This
    gives, per point and per machine, one row per thread count with:

    * ``threads``: the thread count (``provenance.concurrency``, as an integer);
    * ``speedup``: ``time at the baseline / time at this count``;
    * ``efficiency``: ``speedup / (threads / baseline threads)``, 1.0 being linear
      scaling.

    The baseline is the smallest thread count of the point, or ``baseline_threads``
    if given (a point that was not run at it gets ``NaN``, not a wrong figure).
    Repeated records of the same point and thread count (``measure.rounds``,
    ``--thread-rounds``, appended runs) are first combined with ``collapse_rounds``
    and ``how``, so a speedup is a ratio of two medians, not of two single runs.
    Points are told apart by ``run_id`` and the machine (CPU model and execution
    space), so a file from several machines is read per machine.

    Mind what a thread count means on the machine: on a CPU with performance and
    efficiency cores (Apple silicon, recent Intel), counts past the number of fast
    cores add slower cores, and an efficiency that falls there is the hardware, not
    the kernel.
    """
    c = collapse_rounds(df, how=how)
    c["threads"] = pd.to_numeric(c["provenance.concurrency"], errors="coerce")
    keys = [k for k in ("run_id", "provenance.cpu_model", "provenance.exec_space")
            if k in c.columns]

    def base_threads(group: pd.Series) -> float:
        return float(baseline_threads) if baseline_threads is not None else float(group.min())

    base_n = c.groupby(keys, dropna=False, sort=False)["threads"].transform(base_threads)
    time_col = "derived.time_s"
    # The baseline time of each point, spread over its rows (NaN if it was not run at
    # the baseline thread count: `first` skips the NaNs of the rows that are not it).
    is_base = c["threads"] == base_n
    t0 = (c[time_col].where(is_base)
          .groupby([c[k] for k in keys], dropna=False, sort=False).transform("first"))

    c["speedup"] = t0 / c[time_col]
    c["efficiency"] = c["speedup"] / (c["threads"] / base_n)
    return c.sort_values(keys + ["threads"], kind="stable").reset_index(drop=True)
