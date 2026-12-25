"""Shared paths and helpers for the integrity-audit scripts (read stored outputs only)."""

import glob
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

HOME = Path.home() / "Documents/phd"
WORLD = HOME / "runs-scenario-a"
OUT = Path(__file__).resolve().parents[2] / "results-jtit/audit"


def world_flowmonitor_csvs() -> list[str]:
    """FlowMonitor CSVs of the ten 10-car Scenario A runs (seeds 1-5 unbatched, 6-10 batched)."""
    files = []
    for s in range(1, 11):
        d = WORLD / (f"seed{s}" if s <= 5 else f"seed{s}-batched")
        hits = sorted(glob.glob(str(d / f"scenA-seed{s}-flowmonitor-*.csv")))
        if len(hits) != 1:
            raise SystemExit(f"expected one FlowMonitor CSV in {d}, found {hits}")
        files.append(hits[0])
    return files


def load_world() -> pd.DataFrame:
    parts = []
    for f in world_flowmonitor_csvs():
        d = pd.read_csv(f)
        d["run"] = Path(f).parent.name
        d["source_file"] = f
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def write(name: str, payload: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "script": f"scripts/audit/{Path(__import__('sys').argv[0]).name}",
        "made_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=OUT.parent.parent,
        ).stdout.strip(),
        **payload,
    }
    path = OUT / name
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    print(json.dumps(payload, indent=2, default=float))
    return path
