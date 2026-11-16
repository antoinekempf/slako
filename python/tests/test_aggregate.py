# SPDX-License-Identifier: CeCILL-B
"""Smoke test against a synthetic JSONL built from the exact record schema
produced by src/engine/Reporter.cpp (`to_json`), so it drifts if that schema
does -- there is no C++ test matrix behind this, only this fixture.
"""
import json

from slako.aggregate import collapse_rounds, load, speedup


def _record(matrix_id, fmt, block_size, gflops):
    return {
        "schema": "slako/result/v1",
        "experiment": "v0_dg_diffusion_spmv",
        "run_id": f"{matrix_id}-{fmt}-{block_size}",
        "matrix_id": matrix_id,
        "kernel": "spmv",
        "config": {"format": fmt, "block_size": str(block_size),
                   "spmv_algorithm": "default", "arith": "fp64", "reorder": "natural"},
        "matrix_stats": {"rows": 1000, "nnz": 8000},
        "notes": {},
        "ok": True,
        "cost": {"flops": 16000, "bytes_min": 1000, "bytes_max": 2000},
        "timing": {"statistic": "median", "repetitions": 100,
                   "setup_time_s": 0.001, "samples_s": [1e-6] * 100},
        "derived": {"time_s": 1e-6, "gflops": gflops,
                    "gbps_min": 1.0, "gbps_max": 2.0, "rel_mad": 0.01},
        "verification": {"performed": True, "passed": True, "rel_2norm": 1e-14},
        "provenance": {"git_sha": "deadbeef", "slako_version": "0.1.0"},
    }


def test_load_flattens_config_under_cfg_prefix(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(_record("m1", "csr", 1, 10.0)) + "\n")
    df = load(str(p))
    assert df.loc[0, "cfg.format"] == "csr"
    assert df.loc[0, "derived.gflops"] == 10.0
    assert "config.format" not in df.columns


def test_speedup_matches_baseline_within_matrix(tmp_path):
    p = tmp_path / "r.jsonl"
    rows = [
        _record("m1", "csr", 1, 10.0),
        _record("m1", "bsr", 1, 15.0),
        _record("m2", "csr", 1, 20.0),
        _record("m2", "bsr", 1, 20.0),
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    df = load(str(p))

    out = speedup(df, baseline={"cfg.format": "csr"})
    bsr_m1 = out[(out.matrix_id == "m1") & (out["cfg.format"] == "bsr")]
    bsr_m2 = out[(out.matrix_id == "m2") & (out["cfg.format"] == "bsr")]
    assert bsr_m1["speedup"].iloc[0] == 1.5
    assert bsr_m2["speedup"].iloc[0] == 1.0


def test_speedup_default_does_not_require_axes_the_baseline_is_pinned_on(tmp_path):
    # Regression: the V0 experiment constrains CSR to block_size=1 while BSR
    # sweeps block_size 1..64 (experiments/v0_spmv.yaml). A default that also
    # grouped by cfg.block_size would only match BSR's block_size=1 row and
    # silently return NaN for every other block size -- caught by running
    # this against a real `slako_engine run` output, not just this fixture.
    p = tmp_path / "r.jsonl"
    rows = [
        _record("m1", "csr", 1, 2.0),
        _record("m1", "bsr", 1, 4.0),
        _record("m1", "bsr", 2, 6.0),
        _record("m1", "bsr", 4, 8.0),
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    df = load(str(p))

    out = speedup(df, baseline={"cfg.format": "csr"})
    assert not out["speedup"].isna().any()
    bsr = out[out["cfg.format"] == "bsr"].set_index("cfg.block_size")["speedup"]
    assert bsr.to_dict() == {"1": 2.0, "2": 3.0, "4": 4.0}


def test_speedup_by_can_require_matching_block_size(tmp_path):
    p = tmp_path / "r.jsonl"
    rows = [
        _record("m1", "csr", 1, 2.0),
        _record("m1", "bsr", 1, 4.0),
        _record("m1", "bsr", 2, 6.0),
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    df = load(str(p))

    out = speedup(df, baseline={"cfg.format": "csr"}, by=["matrix_id", "cfg.block_size"])
    bsr2 = out[out["cfg.block_size"] == "2"]
    assert bsr2["speedup"].isna().all()  # no csr row at block_size=2 to match


def _round_record(run_id, round_, time_s, cpu="cpuA"):
    r = _record("m1", "csr", 1, 2.0 / time_s * 1e-6)
    r["run_id"] = run_id
    r["round"] = round_
    r["timestamp_utc"] = f"2026-11-16T20:00:{round_:02d}Z"
    r["derived"]["time_s"] = time_s
    r["derived"]["gflops"] = 1.0 / time_s
    r["provenance"].update({"cpu_model": cpu, "exec_space": "Serial", "concurrency": 1})
    return r


def _write(tmp_path, records):
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in records))
    return load(str(p))


def test_collapse_rounds_takes_the_median_and_reports_the_spread(tmp_path):
    # two points, three rounds each; the second point drifted between rounds
    recs = [_round_record("p1", i, t) for i, t in enumerate([1.0, 1.0, 1.0])]
    recs += [_round_record("p2", i, t) for i, t in enumerate([2.0, 3.0, 4.0])]
    out = collapse_rounds(_write(tmp_path, recs)).set_index("run_id")

    assert len(out) == 2
    assert out.loc["p1", "rounds"] == 3 and out.loc["p2", "rounds"] == 3
    assert out.loc["p1", "derived.time_s"] == 1.0
    assert out.loc["p2", "derived.time_s"] == 3.0       # median of 2, 3, 4
    assert out.loc["p2", "derived.gflops"] == 1.0 / 3.0  # median of the rates
    assert out.loc["p1", "time_spread_pct"] == 0.0
    assert abs(out.loc["p2", "time_spread_pct"] - (4.0 - 2.0) / 3.0 * 100.0) < 1e-9


def test_collapse_rounds_min_takes_the_best_time_and_the_best_rate(tmp_path):
    recs = [_round_record("p", i, t) for i, t in enumerate([4.0, 2.0, 3.0])]
    out = collapse_rounds(_write(tmp_path, recs), how="min")
    assert out.loc[0, "derived.time_s"] == 2.0
    assert out.loc[0, "derived.gflops"] == 0.5  # 1/2: the rate of the fastest round


def test_collapse_rounds_keeps_machines_apart(tmp_path):
    recs = [_round_record("p", 0, 1.0, "cpuA"), _round_record("p", 1, 1.0, "cpuA"),
            _round_record("p", 0, 5.0, "cpuB"), _round_record("p", 1, 5.0, "cpuB")]
    out = collapse_rounds(_write(tmp_path, recs)).set_index("provenance.cpu_model")
    assert len(out) == 2
    assert out.loc["cpuA", "derived.time_s"] == 1.0
    assert out.loc["cpuB", "derived.time_s"] == 5.0


def test_collapse_rounds_on_a_single_round_is_the_identity(tmp_path):
    out = collapse_rounds(_write(tmp_path, [_round_record("p", 0, 2.0)]))
    assert len(out) == 1 and out.loc[0, "rounds"] == 1
    assert out.loc[0, "derived.time_s"] == 2.0 and out.loc[0, "time_spread_pct"] == 0.0


def test_collapse_rounds_rejects_an_unknown_statistic(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        collapse_rounds(_write(tmp_path, [_round_record("p", 0, 2.0)]), how="mean")
