"""Milestone M0 smoke tests: the package imports and the CLI parses its arguments."""

import pytest

import qostwin
from qostwin.run import build_parser, main


def test_package_version():
    assert qostwin.__version__ == "0.1.0"


def test_cli_help_exits_cleanly():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_rejects_unknown_experiment():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--experiment", "e9"])


def test_later_experiments_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        main(["--experiment", "e3"])


def test_run_cli_config_and_set_overrides(tmp_path, monkeypatch):
    """--config picks another YAML and --set overrides entries and names the run folder."""
    import qostwin.run as run

    seen = {}

    def fake_run_e1(cfg, seed, out_root):
        seen.update(cfg)
        d = tmp_path / "r"
        d.mkdir(exist_ok=True)
        (d / "table.md").write_text("")
        return d

    monkeypatch.setattr("qostwin.experiments.e1.run_e1", fake_run_e1)
    cfg_dir = tmp_path / "configs" / "experiment"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "e2-sens.yaml").write_text("experiment: e2-sens\ndata: {paths: []}\n")
    argv = ["--experiment", "e2", "--config", "e2-sens", "--config-dir", str(tmp_path / "configs")]
    assert run.main([*argv, "--set", "train_fraction=0.5"]) == 0
    assert seen["train_fraction"] == 0.5
    assert seen["experiment"] == "e2-sens-train_fraction0.5"
