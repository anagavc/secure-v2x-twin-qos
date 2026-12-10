"""Tests for the round-2 table script on SYNTHETIC result files (made-up values)."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "tab_round2", ROOT / "scripts" / "figures" / "tab_round2.py"
)
tab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tab)


def test_change_is_the_mean_of_row_changes():
    new, ref = pd.Series([1.1, 2.0]), pd.Series([1.0, 2.5])
    assert tab.change(new, ref) == pytest.approx((10.0 - 20.0) / 2)


def test_pct_never_prints_minus_zero():
    assert tab.pct(-0.0001, 2) == "0.00"
    assert tab.pct(1.234) == "+1.2"
    assert tab.pct(float("nan")) == "--"


def test_gate_cost_compares_gated_with_the_chosen_reference():
    g = pd.DataFrame(
        [
            {"scenario": "c", "gate": "g", "subset": "all", "crps_gated": 1.02,
             "crps_twin": 1.0, "crps_fallback": 1.1},
            {"scenario": "c", "gate": "h", "subset": "all", "crps_gated": 9.0,
             "crps_twin": 1.0, "crps_fallback": 1.1},
        ]
    )  # fmt: skip
    assert tab.gate_cost(g, "c", "g", "all", "twin") == pytest.approx(2.0)
    assert tab.gate_cost(g, "c", "g", "all", "fallback") == pytest.approx(100 * (1.02 - 1.1) / 1.1)


def _s4_record(pair, target, gate, clean, tampered, gated, fallback):
    return {
        "analysis": "s4", "pair": pair, "target": target, "gate": gate,
        "crps_clean_twin": clean, "crps_tampered_twin": tampered, "crps_gated": gated,
        "crps_fallback": fallback, "det_detection_rate": 0.5, "det_delay_s": 3.0,
        "det_false_alarm_rate": 0.01, "flagged_share_honest": 0.1,
    }  # fmt: skip


def test_s4_damage_removed_pools_the_damage_over_rows(tmp_path):
    rows = []
    for gate in ("D2", "D4@0.01", "D4@0.05", "D2+D4@0.01", "D2+D4@0.05", "D2+D4@0.05/esc"):
        for t in tab.TARGETS:
            # damage 1.0 and 3.0, removed 0.5 and 0.5: pooled 1.0 / 4.0 = 25%
            rows.append(_s4_record("M1", t, gate, 1.0, 2.0, 1.5, 1.8))
            rows.append(_s4_record("M1", t, gate, 1.0, 4.0, 3.5, 3.0))
        rows.append(_s4_record("M1-2P", "pdr", gate, 1.0, 2.0, 1.0, 1.0))
    run = tmp_path / "gate-v2" / "e6r2" / "x"
    run.mkdir(parents=True)
    (run / "records.json").write_text(json.dumps(rows))
    out = tab.s4_table(tmp_path)
    d2 = next(line for line in out.splitlines() if line.startswith("D2 &")).rstrip(" \\")
    assert d2.split(" & ")[5:9] == ["25\\%", "25\\%", "25\\%", "100\\%"]
    fb = next(line for line in out.splitlines() if line.startswith("Always"))
    # fallback removes 0.2 + 1.0 of 4.0 = 30%
    assert fb.split(" & ")[5:8] == ["30\\%", "30\\%", "30\\%"]


def test_fast_table_reads_p95_in_seconds_and_the_200_car_accuracy(tmp_path):
    def res(mode, ms, cmp=None):
        out = []
        for n in (10, 25, 50, 100, 200):
            r = {"n_cars": n, "mode": mode, "total_p95_ms": ms * n}
            if cmp and n == 200:
                r["cache_vs_exact" if "cache" in mode else "batched_vs_exact"] = cmp
            out.append(r)
        return out

    for tag in ("full", "lowB"):
        (tmp_path / "fast").mkdir(exist_ok=True)
        (tmp_path / "fast2").mkdir(exist_ok=True)
        (tmp_path / "fast" / f"fast-{tag}.json").write_text(
            json.dumps({"results": res("per-horizon", 100)})
        )
        cmp = {"path_agreement": 0.95, "share_err_gt_3db": 0.025}
        (tmp_path / "fast2" / f"fast2-{tag}-rx50.json").write_text(
            json.dumps({"results": res("batched", 10, cmp) + res("batched+cache", 1, cmp)})
        )
    out = tab.fast_table(tmp_path)
    assert " & per horizon & 1.00 & 2.50 & 5.00 & 10.00 & 20.00 & -- & -- \\\\" in out
    assert "batched + cache & 0.01 & 0.03 & 0.05 & 0.10 & 0.20 & 0.950 & 2.5\\% \\\\" in out


def test_fleet_network_takes_seed_means_and_the_busiest_cell(tmp_path):
    b = tmp_path / "fleetX"
    b.mkdir()
    net = {
        "seed1": {"pdr": 0.7, "delay_mean_ms": 20.0, "delay_p95_of_p95_ms": 200.0},
        "seed4": {"pdr": 0.6, "delay_mean_ms": 40.0, "delay_p95_of_p95_ms": 400.0},
    }
    rb = {
        "seed1": {"cell1": {"mean": 0.2}, "cell2": {"mean": 0.9}},
        "seed4": {"cell1": {"mean": 0.5}, "cell2": {"mean": 0.1}},
    }
    (b / "network.json").write_text(json.dumps(net))
    (b / "rbstats.json").write_text(json.dumps(rb))
    out = tab.fleet_network(tmp_path, "fleetX")
    assert out["pdr"] == pytest.approx(0.65)
    assert out["delay"] == pytest.approx(30.0)
    assert out["p95"] == pytest.approx(300.0)
    assert out["rb"] == pytest.approx((0.9 + 0.5) / 2)
