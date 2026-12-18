"""Run against a wheel installation, from outside the source checkout."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


def run(*args, cwd=None):
    return subprocess.run(
        args, check=True, cwd=cwd, stdout=subprocess.PIPE, text=True, timeout=150
    ).stdout


def records(path):
    return [json.loads(line) for line in (path / "trials.jsonl").read_text().splitlines()]


def main(root):
    name = "openblas_gemm_pqr"
    assert name in run("bayesmith", "example", "list")
    run("bayesmith", "example", "copy", name, "--out", root)
    source = root / name
    inputs = ["--brief", source / "brief.md", "--code", source / "fixtures"]
    run("bayesmith", "validate-brief", *inputs)
    py = sys.executable
    for mode in ("synthetic", "real"):
        bundle = root / mode
        run("bayesmith", "generate", *inputs, "--out", bundle)
        plan = (bundle / "PLAN.md").read_text()
        assert "Component Verification Warning" not in plan
        assert "| initial_design | baseline_first |" in plan
        provenance = json.loads((bundle / "provenance.json").read_text())
        assert not provenance["dropped_suggestions"]
        assert len(provenance["input_sha256"]) == 3
        path = bundle / "config.yaml"
        cfg = yaml.safe_load(path.read_text())
        assert cfg["baseline"] == {"P": 384, "Q": 512, "R": 5936}
        if mode == "synthetic":
            run("bayesmith", "check-harness", bundle)
            assert not (bundle / "study.db").exists()
            cfg["budget_trials"] = 8
            path.write_text(yaml.safe_dump(cfg))
        else:
            run(py, source / "configure_demo.py", bundle, "--cc", os.getenv("CC", "gcc"))
        cmd = [py, "run_study.py", "--mode", mode]
        run(*cmd, cwd=bundle)
        rows = records(bundle)
        assert rows[0]["status"] == "OK"
        assert rows[0]["params"] == cfg["baseline"]
        assert sum(row["status"] == "OK" for row in rows) >= 2, rows
        if mode == "synthetic":
            run(*cmd, "--resume", cwd=bundle)
            assert records(bundle) == rows
            cfg["budget_trials"] = 11
            path.write_text(yaml.safe_dump(cfg))
            run(*cmd, "--resume", cwd=bundle)
            resumed = records(bundle)
            assert len(resumed) == 11
            assert resumed[:8] == rows
        else:
            assert len(list((bundle / "build_cache").glob("*/benchmark"))) >= 2
            assert not rows[0]["cache_hit"]
            (bundle / "trial.json").write_text(
                json.dumps({"params": cfg["baseline"], "trial_id": 0})
            )
            cached = json.loads(run(py, "evaluator.py", "--trial-json", "trial.json", cwd=bundle))
            assert cached["cache_hit"]
            assert cached["objective"] > 0
        run(py, "verify.py", "--mode", mode, cwd=bundle)
        report = (bundle / "VERIFICATION_REPORT.md").read_text()
        assert "Bootstrap resampling" in report
        assert "INSUFFICIENT" not in report
        print(mode, "passed", len(records(bundle)), "trials")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        main(Path(tmp))
