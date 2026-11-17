# SPDX-License-Identifier: CeCILL-B
"""Smoke test against a synthetic JSONL built from the exact record schema
produced by src/engine/Reporter.cpp (`to_json`), so it drifts if that schema
does -- there is no C++ test matrix behind this, only this fixture.
"""
import json

from slako.aggregate import collapse_rounds, flag_unsteady, load, speedup, strong_scaling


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


def _env_record(run_id, probe_before, probe_after, **env):
    r = _record("m1", "csr", 1, 10.0)
    r["run_id"] = run_id
    drift = 100.0 * (probe_after - probe_before) / probe_before
    r["environment"] = {
        "clock_probe_before": f"{probe_before:.4f}",
        "clock_probe_after": f"{probe_after:.4f}",
        "clock_probe_drift_pct": f"{drift:.1f}",
        "power_source": "ac", "low_power_mode": "off",
        "cpu_governor": "n/a", "cpu_speed_limit": "unknown",
    }
    r["environment"].update(env)
    r["provenance"].update({"cpu_model": "cpuA", "exec_space": "Serial", "concurrency": 1})
    return r


def _frame(tmp_path, records):
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in records))
    return load(str(p))


def test_flag_unsteady_leaves_a_steady_file_alone(tmp_path):
    df = _frame(tmp_path, [_env_record(f"p{i}", 3.00, 3.01) for i in range(4)])
    out = flag_unsteady(df)
    assert not out["unsteady"].any()
    assert (out["unsteady_reason"] == "").all()
    assert len(out) == len(df)  # it marks, it does not drop


def test_flag_unsteady_catches_a_clock_that_moved_during_the_point(tmp_path):
    out = flag_unsteady(_frame(tmp_path, [_env_record("steady", 3.0, 3.0),
                                          _env_record("moved", 3.0, 2.4)]))
    flags = out.set_index("run_id")["unsteady"]
    assert not flags["steady"] and flags["moved"]
    assert "moved during the point" in out.set_index("run_id").loc["moved", "unsteady_reason"]


def test_flag_unsteady_catches_a_machine_that_was_slow_the_whole_point(tmp_path):
    # no drift inside either point, but the second ran at 60% of the best speed
    out = flag_unsteady(_frame(tmp_path, [_env_record("fast", 3.0, 3.0),
                                          _env_record("slow", 1.8, 1.8)]))
    by = out.set_index("run_id")
    assert not by.loc["fast", "unsteady"] and by.loc["slow", "unsteady"]
    assert "below the best seen" in by.loc["slow", "unsteady_reason"]


def test_flag_unsteady_compares_a_machine_only_with_itself(tmp_path):
    slow_machine = _env_record("b", 1.0, 1.0)
    slow_machine["provenance"]["cpu_model"] = "cpuB"  # a slower CPU, steady
    out = flag_unsteady(_frame(tmp_path, [_env_record("a", 3.0, 3.0), slow_machine]))
    assert not out["unsteady"].any()


def test_flag_unsteady_catches_a_state_the_os_reported_as_changed(tmp_path):
    out = flag_unsteady(_frame(tmp_path, [
        _env_record("a", 3.0, 3.0),
        _env_record("b", 3.0, 3.0, power_source="ac->battery")]))
    by = out.set_index("run_id")
    assert not by.loc["a", "unsteady"]
    assert by.loc["b", "unsteady"] and "power_source changed" in by.loc["b", "unsteady_reason"]


def test_flag_unsteady_reports_every_reason(tmp_path):
    out = flag_unsteady(_frame(tmp_path, [
        _env_record("best", 3.0, 3.0),
        _env_record("bad", 3.0, 1.5, low_power_mode="off->on")]))
    reason = out.set_index("run_id").loc["bad", "unsteady_reason"]
    assert reason.count(";") == 2  # moved, below the best, low_power_mode changed


def test_flag_unsteady_uses_the_spread_across_rounds_when_present(tmp_path):
    df = _frame(tmp_path, [_env_record("a", 3.0, 3.0), _env_record("b", 3.0, 3.0)])
    df["time_spread_pct"] = [2.0, 30.0]
    by = flag_unsteady(df).set_index("run_id")
    assert not by.loc["a", "unsteady"] and by.loc["b", "unsteady"]


def test_flag_unsteady_on_a_file_without_an_environment_block(tmp_path):
    out = flag_unsteady(_frame(tmp_path, [_record("m1", "csr", 1, 10.0)]))
    assert not out["unsteady"].any()


def test_flag_unsteady_ignores_values_that_were_not_measured(tmp_path):
    r = _env_record("a", 3.0, 3.0)
    r["environment"].update({"clock_probe_after": "n/a", "clock_probe_drift_pct": "n/a"})
    assert not flag_unsteady(_frame(tmp_path, [r]))["unsteady"].any()


def test_flag_unsteady_thresholds_are_parameters(tmp_path):
    df = _frame(tmp_path, [_env_record("a", 3.0, 3.0), _env_record("b", 3.0, 2.85)])
    # 3.0 -> 2.85 is a drift of exactly -5.0% and 5% below the best: not past the
    # default thresholds (drift 5%, slow 10%), past stricter ones.
    assert not flag_unsteady(df)["unsteady"].any()
    assert not flag_unsteady(df, drift_pct=10, slow_pct=20)["unsteady"].any()
    assert flag_unsteady(df, drift_pct=1, slow_pct=1).set_index("run_id").loc["b", "unsteady"]


def _scaling_record(run_id, threads, time_s, cpu="cpuA"):
    r = _round_record(run_id, 0, time_s, cpu)
    r["provenance"]["concurrency"] = str(threads)  # the engine writes it as a string
    return r


def test_strong_scaling_gives_speedup_and_efficiency(tmp_path):
    recs = [_scaling_record("p", n, t) for n, t in [(1, 8.0), (2, 4.4), (4, 2.5)]]
    out = strong_scaling(_write(tmp_path, recs)).set_index("threads")
    assert list(out.index) == [1, 2, 4]
    assert out.loc[1, "speedup"] == 1.0 and out.loc[1, "efficiency"] == 1.0
    assert abs(out.loc[2, "speedup"] - 8.0 / 4.4) < 1e-12
    assert abs(out.loc[2, "efficiency"] - (8.0 / 4.4) / 2) < 1e-12
    assert abs(out.loc[4, "speedup"] - 3.2) < 1e-12
    assert abs(out.loc[4, "efficiency"] - 0.8) < 1e-12


def test_strong_scaling_is_per_point_and_per_machine(tmp_path):
    recs = [_scaling_record("a", 1, 10.0), _scaling_record("a", 2, 5.0),   # scales perfectly
            _scaling_record("b", 1, 10.0), _scaling_record("b", 2, 10.0),  # does not scale
            _scaling_record("a", 1, 3.0, "cpuB"), _scaling_record("a", 2, 3.0, "cpuB")]
    out = strong_scaling(_write(tmp_path, recs))
    eff = {(r["run_id"], r["provenance.cpu_model"], r["threads"]): r["efficiency"]
           for _, r in out.iterrows()}
    assert eff[("a", "cpuA", 2)] == 1.0
    assert eff[("b", "cpuA", 2)] == 0.5
    assert eff[("a", "cpuB", 2)] == 0.5  # another machine, not mixed with cpuA's baseline


def test_strong_scaling_takes_the_median_over_repeated_records(tmp_path):
    # three passes at 1 thread and at 2: the speedup is a ratio of medians
    recs = [_scaling_record("p", 1, t) for t in (9.0, 10.0, 11.0)]
    recs += [_scaling_record("p", 2, t) for t in (4.0, 5.0, 40.0)]  # one wild outlier
    for i, r in enumerate(recs):
        r["round"] = i % 3
    out = strong_scaling(_write(tmp_path, recs)).set_index("threads")
    assert out.loc[1, "rounds"] == 3 and out.loc[2, "rounds"] == 3
    assert out.loc[2, "speedup"] == 10.0 / 5.0  # median 10 over median 5; the outlier did not move it


def test_strong_scaling_baseline_can_be_chosen_and_may_be_missing(tmp_path):
    recs = [_scaling_record("p", n, t) for n, t in [(1, 8.0), (2, 4.0), (4, 2.0)]]
    recs += [_scaling_record("q", n, t) for n, t in [(1, 8.0), (4, 2.0)]]  # never ran at 2
    out = strong_scaling(_write(tmp_path, recs), baseline_threads=2)
    p = out[out["run_id"] == "p"].set_index("threads")
    assert p.loc[2, "speedup"] == 1.0 and p.loc[4, "speedup"] == 2.0
    assert p.loc[4, "efficiency"] == 1.0  # twice the threads, twice as fast, from the baseline of 2
    q = out[out["run_id"] == "q"]
    assert q["speedup"].isna().all() and q["efficiency"].isna().all()  # no baseline: no figure


def test_strong_scaling_on_a_single_thread_count(tmp_path):
    out = strong_scaling(_write(tmp_path, [_scaling_record("p", 4, 2.0)]))
    assert len(out) == 1 and out.loc[0, "speedup"] == 1.0 and out.loc[0, "efficiency"] == 1.0
