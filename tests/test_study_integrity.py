"""End-to-end checks for the generated Python benchmark adapter and trial accounting."""

import json
import subprocess
import sys

import pytest
import yaml
from typer.testing import CliRunner

from bayesmith.cli import app
from bayesmith.ingest.brief_parser import parse_brief
from bayesmith.ingest.code_scanner import scan_code


def test_ambiguous_or_partial_constants(tmp_path):
    (tmp_path / "defs.h").write_text(
        "#define SIZE 32\n#define SIZE 64\n#define MASK 1 << 12\n#define LIMIT (128U)\n"
    )
    (tmp_path / "notes.txt").write_text("EXAMPLE = 4")
    symbols = scan_code([str(tmp_path)])
    assert set(symbols) == {"LIMIT"}
    assert symbols["LIMIT"]["value"] == 128


def test_validate_env_matches_generation(tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("""```yaml
problem: test
hardware_context: {extra: {cap: 64}}
parameters: [{name: x, bounds: [1, 32]}]
pre_eval_constraints: [{name: fits, expression: x * scale <= cap}]
```
""")
    env = tmp_path / "machine.yaml"
    env.write_text("scale: 2")
    profile, _ = parse_brief(brief, env_path=str(env))
    assert profile.hardware_context.extra == {"scale": 2, "cap": 64}
    args = ["validate-brief", "--brief", str(brief), "--env", str(env)]
    assert CliRunner().invoke(app, args).exit_code == 0
    env.write_text("scale: [")
    assert CliRunner().invoke(app, args).exit_code == 2


@pytest.fixture
def bundle(tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("""```yaml
problem: finite space
parameters: [{name: x, bounds: [1, 2], baseline: 2}]
objectives: [{name: cost, direction: minimize}]
budget_trials: 12
```
""")
    bench = tmp_path / "measure.py"
    bench.write_text("""import json, sys
from pathlib import Path
x = json.loads(sys.argv[1])["x"]
with Path("calls").open("a") as f:
    print(x,file=f)
print(json.dumps({"objective": x, "metrics":{"x":x}}))
""")
    dest = tmp_path / "bundle"
    result = CliRunner().invoke(
        app, ["generate", "--brief", str(brief), "--benchmark", str(bench), "--out", str(dest)]
    )
    assert result.exit_code == 0, result.output
    assert not (dest / "calls").exists()
    assert str(bench) in json.loads((dest / "provenance.json").read_text())["input_sha256"]
    return dest


def run(bundle, *args, script="run_study.py", success=True):
    p = subprocess.run(
        [sys.executable, script, "--mode", "real", *args],
        cwd=bundle,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert (p.returncode == 0) == success, p.stderr
    return p


def test_budget_resume_and_distinct_measurements(bundle):
    run(bundle, "--budget", "1")
    assert (bundle / "calls").read_text() == "2\n"
    run(bundle, script="verify.py")
    assert json.loads((bundle / "results.json").read_text())["best"] is None
    run(bundle, "--resume", "--budget", "10")
    assert not (bundle / "results.json").exists()
    assert (bundle / "calls").read_text() == "2\n1\n"
    run(bundle, script="verify.py")
    results = json.loads((bundle / "results.json").read_text())
    assert results["best"]["params"] == {"x": 1}
    assert results["status_counts"]["DUPLICATE"] >= 1
    assert results["n_trials"] < 10
    (bundle / "benchmark.py").write_text("print(999)")
    assert "changed" in run(bundle, "--resume", success=False).stderr


@pytest.mark.parametrize("damage", ["changed", "masked", "missing"])
def test_mismatched_log_rejected(bundle, damage):
    run(bundle, "--budget", "1")
    log = bundle / "trials.jsonl"
    row = json.loads(log.read_text())
    if damage == "masked":
        row["imputed_objective"] = row["objective"]
    row["objective"] = 42
    if damage == "missing":
        log.unlink()
    else:
        log.write_text(json.dumps(row) + "\n")
    assert "disagree" in run(bundle, "--resume", success=False).stderr
    assert (bundle / "calls").read_text() == "2\n"


def test_invalid_edits_never_start_study(bundle):
    run(bundle, "--budget", "10001", success=False)
    path = bundle / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["baseline"]["x"] = 4
    path.write_text(yaml.safe_dump(cfg))
    assert "Invalid baseline" in run(bundle, success=False).stderr
    assert not (bundle / "study.db").exists()
    assert not (bundle / "calls").exists()
