"""Single entry point for experiments.

Usage: ``python -m qostwin.run --experiment e1 --seed 0``. Each experiment reads
``<config-dir>/experiment/<name>.yaml`` and writes to ``runs/<name>/<timestamp>_<seed>/``.
E1 and E2 share one runner (``experiments.e1.run_e1``): E2 is E1 on horizon datasets that also
carry the twin features at forecast positions. E3 to E5 follow docs/PRD.md section 10.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import yaml

# LightGBM and PyTorch each bring an OpenMP runtime; on macOS several in one process can
# deadlock. Set before either is imported; override by exporting OMP_NUM_THREADS yourself.
os.environ.setdefault("OMP_NUM_THREADS", "1")

EXPERIMENTS = ("e1", "e2", "e3", "e4", "e5", "e6", "e6r2", "e6r4", "e6n")
IMPLEMENTED = ("e1", "e2", "e5", "e6", "e6r2", "e6r4", "e6n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qostwin",
        description="Run a Paper 1 experiment (configs in configs/experiment/).",
    )
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument(
        "--config",
        default=None,
        help="config name in <config-dir>/experiment/ (default: the experiment's own, e.g. e2)",
    )
    parser.add_argument(
        "--set",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="override top-level config entries, values parsed as YAML (e.g. train_fraction=0.5)",
    )
    parser.add_argument(
        "--data", nargs="+", help="horizon dataset Parquet file(s); replaces data.paths"
    )
    parser.add_argument(
        "--test-data", nargs="+", help="held-out Parquet file(s) (E5); replaces data.test_paths"
    )
    parser.add_argument(
        "--attack",
        nargs="+",
        action="append",
        metavar=("NAME", "PATH"),
        help="E6: attack scenario name and its attacked Parquet file(s); repeat per scenario",
    )
    parser.add_argument("--out-root", default="runs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.experiment not in IMPLEMENTED:
        raise NotImplementedError(
            f"Experiment {args.experiment} is not implemented yet (see docs/PRD.md section 10)."
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg_path = Path(args.config_dir) / "experiment" / f"{args.config or args.experiment}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    for item in args.set:
        key, _, value = item.partition("=")
        cfg[key] = yaml.safe_load(value)
    if args.set:
        suffix = "-".join(i.replace("=", "") for i in args.set)
        cfg["experiment"] = f"{cfg.get('experiment', args.experiment)}-{suffix}"
    if args.data:
        cfg["data"]["paths"] = args.data
    if args.test_data:
        cfg["data"]["test_paths"] = args.test_data

    if args.experiment in ("e6", "e6r2", "e6r4", "e6n"):
        if args.experiment == "e6":
            from qostwin.experiments.e6 import run_e6 as runner
        elif args.experiment == "e6n":
            from qostwin.experiments.e6n import run_e6n as runner
        elif args.experiment == "e6r4":
            from qostwin.experiments.e6r4 import run_e6r4 as runner
        else:
            from qostwin.experiments.e6r2 import run_e6r2 as runner

        if args.attack:
            cfg["attacks"] = {a[0]: a[1:] for a in args.attack}
        run_dir = runner(cfg, seed=args.seed, out_root=args.out_root)
        print(f"Run written to {run_dir}")
        return 0
    from qostwin.experiments.e1 import run_e1

    run_dir = run_e1(cfg, seed=args.seed, out_root=args.out_root)
    print((run_dir / "table.md").read_text())
    print(f"Run written to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
