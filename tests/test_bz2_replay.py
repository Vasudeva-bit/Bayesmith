"""Replay the reviewed model output offline, including its correctness check."""

import bz2
import hashlib
import json
import runpy
import statistics
import sys

import pytest
import yaml
from typer.testing import CliRunner

from bayesmith.cli import app

# Review the source before changing this pin. The tests execute the generated file.
SOURCE_SHA256 = "57f8cad738640708aef47672dd0b49f090f9a1981d8759df227cd5fdd0c7aa31"


def invoke(*args):
    result = CliRunner().invoke(app, list(map(str, args)))
    assert result.exit_code == 0, (result.output, result.exception)
    return result.stdout


@pytest.fixture
def study(examples_dir, tmp_path):
    example = examples_dir / "bz2_compression"
    bundle = tmp_path / "study"
    response = example / "response.json"
    invoke(
        "generate",
        "--target",
        "model",
        "--backend",
        "optuna",
        "--brief",
        example / "brief.md",
        "--notes",
        example / "notes.md",
        "--llm-json",
        response,
        "--local-only",
        "--max-trials",
        9,
        "--out",
        bundle,
    )
    source = (bundle / "benchmark.py").read_bytes()
    assert source == json.loads(response.read_text())["benchmark"]["source"].encode()
    assert hashlib.sha256(source).hexdigest() == SOURCE_SHA256
    return bundle


def test_bz2_evidence(examples_dir, study):
    example = examples_dir / "bz2_compression"
    evidence = json.loads((example / "measurements.json").read_text())
    assert evidence["model"]["source"] == "api"
    assert evidence["source_sha256"] == SOURCE_SHA256
    for filename, digest in (
        ("brief.md", evidence["brief_sha256"]),
        ("notes.md", evidence["notes_sha256"]),
        ("response.json", evidence["model"]["response_sha256"]),
    ):
        assert hashlib.sha256((example / filename).read_bytes()).hexdigest() == digest
    config = yaml.safe_load((study / "config.yaml").read_text())
    assert config["budget_trials"] == len(evidence["proposals"]) == 9
    assert config["sampler"] == "TPESampler"
    assert config["n_startup_trials"] == 3
    assert config["baseline"] == {"compresslevel": 1}
    results = evidence["results"]
    measured = [p for p in evidence["proposals"] if p["status"] == "OK"]
    assert all(p["status"] in {"OK", "DUPLICATE"} for p in evidence["proposals"])
    sweep = evidence["independent_sweep_bytes"]
    assert set(sweep) == {str(i) for i in range(1, 10)}
    for row in measured:
        assert row["objective"] == sweep[str(row["params"]["compresslevel"])]
    assert results["best"]["objective"] == min(p["objective"] for p in measured)
    confirmation = results["confirmation"]
    gains = [p["baseline"] - p["candidate"] for p in confirmation["pairs"]]
    assert len(gains) == 5
    for pair in confirmation["pairs"]:
        assert pair["baseline"] == sweep["1"]
        assert pair["candidate"] == sweep[str(confirmation["candidate"]["compresslevel"])]
    assert confirmation["median_gain"] == pytest.approx(statistics.median(gains))
    assert confirmation["wins"] == sum(g > 0 for g in gains)


def test_reviewed_bz2_replay(study):
    pytest.importorskip("optuna")
    invoke("build", study, "--reviewed")
    invoke("run", study, "--budget", 6)
    invoke("verify", study, "--pairs", 1)
    result = json.loads(invoke("report", study, "--json"))
    assert result["mode"] == "real"
    assert result["direction"] == "minimize"
    assert result["objective"] == "bytes"
    assert result["baseline"]["params"] == {"compresslevel": 1}
    assert result["baseline"]["objective"] > 0
    assert result["best"]["objective"] > 0
    assert result["status_counts"].keys() <= {"OK", "DUPLICATE"}
    assert len(result["confirmation"]["pairs"]) == 1


def test_bz2_rejects_corrupted_recovery(study, monkeypatch, capsys):
    decompress = bz2.decompress
    compress = bz2.compress
    calls = []

    def observe(data, compresslevel=9):
        assert data == bytes(range(256)) * 4096
        calls.append(compresslevel)
        return compress(data, compresslevel=compresslevel)

    def corrupt(data):
        recovered = decompress(data)
        # Retain the right length so a length-only check would miss the fault.
        return recovered[:-1] + bytes([recovered[-1] ^ 1])

    monkeypatch.setattr(bz2, "compress", observe)
    monkeypatch.setattr(bz2, "decompress", corrupt)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", '{"compresslevel":4}'])
    runpy.run_path(str(study / "benchmark.py"), run_name="__main__")
    assert calls == [4]
    assert json.loads(capsys.readouterr().out)["status"] == "CORRECTNESS_FAIL"
