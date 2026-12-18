"""Tests for code generation and harness bundle creation."""

from __future__ import annotations

import compileall
import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from bayesmith.cli import app
from bayesmith.codegen.generator import generate
from bayesmith.schemas.profile import ProblemProfile


def test_generator_bundle_completeness(cliff_profile: ProblemProfile, tmp_path: Path) -> None:
    brief = tmp_path / "brief.md"
    brief.write_text("# Problem\nSynthetic test\n")
    out_dir = tmp_path / "harness"

    dest = generate(cliff_profile, str(brief), str(out_dir), backend="optuna")
    assert dest == out_dir

    expected_files = [
        "PLAN.md",
        "provenance.json",
        "config.yaml",
        "evaluator.py",
        "run_study.py",
        "verify.py",
        "synthetic_objective.py",
        "expressions.py",
        "failures.py",
        "README.md",
    ]
    for name in expected_files:
        path = out_dir / name
        assert path.is_file(), f"Expected file {name} missing from bundle"

    # Verify generated Python files are syntactically valid
    assert compileall.compile_dir(str(out_dir), quiet=1)

    # Verify provenance JSON
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert "bayesmith_version" in prov
    assert "platform" in prov
    assert "python" in prov
    assert "fired_rules" in prov
    assert len(prov["fired_rules"]) > 0

    # Verify config YAML has safe defaults
    cfg = yaml.safe_load((out_dir / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["budget_trials"] <= cfg["hard_caps"]["budget_trials"]
    assert cfg["wall_time_seconds"] <= cfg["hard_caps"]["wall_time_seconds"]
    assert cfg["max_build_jobs"] <= 4
    assert cfg["nice"] >= 10


def test_check_harness_cli(cliff_profile: ProblemProfile, tmp_path: Path) -> None:
    brief = tmp_path / "brief.md"
    brief.write_text("# Problem\nCLI check\n")
    out_dir = tmp_path / "harness_smoke"
    generate(cliff_profile, str(brief), str(out_dir), backend="optuna")

    runner = CliRunner()
    result = runner.invoke(app, ["check-harness", str(out_dir)])
    assert result.exit_code == 0, f"check-harness failed: {result.stdout}"
    assert "Synthetic harness smoke check passed" in result.stdout
