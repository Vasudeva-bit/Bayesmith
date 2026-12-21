"""Exercise the released CLI and BoTorch adapter from an empty, offline workspace."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx  # noqa: F401
import sklearn  # noqa: F401


def run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, timeout=180)


with TemporaryDirectory() as directory:
    root = Path(directory)
    run("bayesmith", "example", "copy", "pareto", cwd=root)
    run(
        "bayesmith",
        "generate",
        "--prompt",
        (root / "pareto/brief.md").read_text(),
        "--llm-json",
        "pareto/response.json",
        "--local-only",
        "--benchmark",
        "pareto/benchmark.py",
        "--out",
        "study",
        cwd=root,
    )
    bundle = root / "study"
    run(sys.executable, "run_study.py", "--mode", "real", "--budget", "4", cwd=bundle)
    run(sys.executable, "verify.py", "--mode", "real", cwd=bundle)
    rows = [json.loads(line) for line in (bundle / "trials.jsonl").read_text().splitlines()]
    assert rows[-1]["proposal_source"] == "qLogNEHVI"
    assert len(rows) == 4
    assert all(r["status"] == "OK" for r in rows)
    report = json.loads((bundle / "results.json").read_text())
    assert report["outcome"] == "OBSERVED_PARETO_FRONT"
    assert report["pareto_front"]
    assert report["best"] is None

with TemporaryDirectory() as directory:
    root = Path(directory)
    run("bayesmith", "example", "copy", "authored", cwd=root)
    run(
        "bayesmith",
        "generate",
        "--target",
        "model",
        "--local-only",
        "--brief",
        "authored/brief.md",
        "--llm-json",
        "authored/response.json",
        "--out",
        "study",
        cwd=root,
    )
    run("bayesmith", "build", "study", "--reviewed", cwd=root)
    run("bayesmith", "run", "study", cwd=root)
    run("bayesmith", "verify", "study", "--pairs", "2", cwd=root)
    run("bayesmith", "report", "study", "--json", cwd=root)
    result = json.loads((root / "study/results.json").read_text())
    assert len(result["confirmation"]["pairs"]) == 2
    assert result["objective"] == "bytes"
