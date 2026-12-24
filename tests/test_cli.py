from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from castle import build_parser
from script.validate_outputs import validate_output_dir


ROOT = Path(__file__).resolve().parents[1]


def test_cli_exposes_workflow_commands() -> None:
    parser = build_parser()
    subparsers = next(action for action in parser._actions if action.dest == "command")
    assert set(subparsers.choices) == {
        "validate-config",
        "prepare",
        "train",
        "score",
        "probe",
        "profile",
    }


def test_cli_help_runs_without_mamba_runtime() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "code" / "castle.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "validate-config" in result.stdout
    assert "probe" in result.stdout


def test_default_config_validates() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "code" / "castle.py"),
            "validate-config",
            "--config",
            str(ROOT / "configs" / "default.toml"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert '"valid": true' in result.stdout.lower()


def test_output_validator_checks_real_training_contract(tmp_path: Path) -> None:
    (tmp_path / "best_model.pt").write_bytes(b"checkpoint")
    for name in ("history.json", "metrics.json", "summary.json", "efficiency.json"):
        (tmp_path / name).write_text(json.dumps({}), encoding="utf-8")
    (tmp_path / "test_predictions.csv").write_text(
        "session_id,label,probability,prediction\ns1,0,0.1,0\n", encoding="utf-8"
    )
    (tmp_path / "efficiency.csv").write_text("model,latency_ms\nCASTLE,1.0\n", encoding="utf-8")

    report = validate_output_dir(tmp_path)

    assert report["valid"] is True
    assert report["files"] == 7


def test_multiseed_and_validator_help_run() -> None:
    for script in ("run_seeds.py", "validate_outputs.py"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "script" / script), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
