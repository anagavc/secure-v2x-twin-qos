"""Tests of the averaging in scripts/figures/tab_secpaper.py (numbers in the security paper)."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "tab_secpaper", Path(__file__).parent.parent / "scripts/figures/tab_secpaper.py"
)
tab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tab)


def _crps_row(fallback, twin, scenario="S1-offset25", subset="under_attack"):
    row = {"analysis": "crps", "scenario": scenario, "subset": subset, "crps|fallback": fallback}
    return row | {f"crps|{g}": twin for g in tab.GATES}


def test_crps_change_is_mean_of_ratios():
    rec = [_crps_row(1.0, 1.1), _crps_row(2.0, 2.4), _crps_row(1.0, 9.0, scenario="clean")]
    c = tab.crps_change(rec, "S1-offset25", "under_attack")
    assert c["twin"] == pytest.approx(15.0)  # mean of +10% and +20%


def test_crps_change_missing_raises():
    with pytest.raises(KeyError):
        tab.crps_change([_crps_row(1.0, 1.0)], "S2-drag1", "under_attack")


def test_decision_rates_weighted_by_forecasts():
    base = {
        "analysis": "decision",
        "decision": "pdr95",
        "forecast": "twin",
        "subset": "under_attack",
        "missed_go_rate": 0.0,
    }
    rec = [
        base | {"scenario": "S1-offset25", "n": 100, "unsafe_go_rate": 0.01},
        base | {"scenario": "S2-drag1", "n": 300, "unsafe_go_rate": 0.05},
        base | {"scenario": "clean", "n": 1000, "unsafe_go_rate": 0.9},
    ]
    r = tab.decision_rates(rec, ["S1-offset25", "S2-drag1"], "under_attack")
    assert r.loc[("pdr95", "twin"), "unsafe_go_rate"] == pytest.approx(0.04)


def test_signed_drops_sign_of_zero():
    assert tab.signed(0.04) == "0.0"
    assert tab.signed(-0.04) == "0.0"
    assert tab.signed(1.25) == "+1.2" or tab.signed(1.25) == "+1.3"
    assert tab.signed(-2.9) == "-2.9"
