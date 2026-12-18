"""Regression coverage for the v1 CLI and generated artifact."""

import json
import os
import subprocess
import sys

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from bayesmith.cli import app
from bayesmith.codegen.generator import generate
from bayesmith.codegen.templates.evaluator import _run_single_command
from bayesmith.codegen.templates.synthetic_objective import evaluate
from bayesmith.planner.language import characterize
from bayesmith.schemas.profile import Parameter, safe_expression

runner = CliRunner()


def test_examples(tmp_path):
    assert "db_config" in runner.invoke(app, ["example", "list"]).stdout
    args = ["example", "copy", "db_config", "--out", str(tmp_path)]
    assert runner.invoke(app, args).exit_code == 0
    assert (tmp_path / "db_config/brief.md").is_file()
    assert runner.invoke(app, args).exit_code != 0
    assert runner.invoke(app, ["example", "copy", "../src", "--out", str(tmp_path)]).exit_code != 0


def test_offline_import(tmp_path):
    brief = tmp_path / "problem.md"
    brief.write_text("Tune the block size.\n```yaml\nbudget_trials: 7\n```")
    response = tmp_path / "answer.json"
    response.write_text(
        json.dumps(
            {
                "parameters": [
                    {
                        "name": "block",
                        "bounds": [1, 32],
                        "baseline": 8,
                        "provenance": "read-from-code",
                        "source_ref": "bogus",
                    }
                ],
                "budget_trials": 90,
            }
        )
    )
    out = tmp_path / "output"
    args = [
        "generate",
        "--planner",
        "llm",
        "--brief",
        str(brief),
        "--out",
        str(out),
        "--local-only",
        "--llm-json",
        str(response),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["budget_trials"] == 7
    param = cfg["profile"]["parameters"][0]
    assert param["provenance"] == "LLM-assumed"
    assert "source_ref" not in param
    assert "choices" not in param
    assert None not in param.values()
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["llm_call_metadata"]["source"] == "offline"
    assert prov["profile"]["parameters"][0]["baseline"] == 8
    assert not prov["dropped_suggestions"]
    assert all(
        len(line.split("|")) == 9
        for line in (out / "PLAN.md").read_text().splitlines()
        if "Tier 1 |" in line
    )
    response.write_text('{"evaluator":{"command":["bad"]}}')
    with pytest.raises(ValueError, match="invalid model JSON"):
        characterize(brief, None, response, None, None, True)


def test_api_review(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    brief = tmp_path / "brief.md"
    brief.write_text("Tune workers")
    code = tmp_path / "code.c"
    code.write_text("PRIVATE_CODE")
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {"message": {"content": '{"parameters":[{"name":"workers","bounds":[1,10]}]}'}}
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("BAYESMITH_API_KEY", "SECRET_TOKEN")
    out = tmp_path / "bundle"
    args = [
        "generate",
        "--planner",
        "llm",
        "--brief",
        str(brief),
        "--code",
        str(code),
        "--out",
        str(out),
        "--model",
        "demo",
        "--endpoint",
        "https://example.org/v1/chat/completions",
    ]
    assert runner.invoke(app, [*args, "--local-only"], input="y\n").exit_code != 0
    assert runner.invoke(app, args, input="n\n").exit_code != 0
    assert not calls
    result = runner.invoke(app, args, input="y\n")
    assert result.exit_code == 0, result.output
    assert calls[0]["content"] in result.output
    assert "PRIVATE_CODE" not in result.output
    assert calls[0]["headers"]["Authorization"] == "Bearer SECRET_TOKEN"
    assert "SECRET_TOKEN" not in result.output
    assert all("SECRET_TOKEN" not in file.read_text() for file in out.iterdir())


@pytest.mark.parametrize(
    "bad", [{"step": -1}, {"step": 0.5}, {"baseline": 12}, {"step": 2, "baseline": 2}]
)
def test_invalid_integer_lattice(bad):
    with pytest.raises(ValidationError):
        Parameter(name="p", bounds=[1, 10], **bad)


def test_bounded_expressions():
    for expr in ("2**100000000", "x*100000000", "3 < 2 < bad()"):
        with pytest.raises(ValueError, match=r"exponent|arithmetic|unsafe"):
            safe_expression(expr, {"x": "str"})


@pytest.mark.skipif(not hasattr(os, "nice"), reason="POSIX nice")
def test_priority_is_child_only():
    before = os.nice(0)
    for _ in range(2):
        ret, out, _, _ = _run_single_command(
            [sys.executable, "-c", "import os;print(os.nice(0))"], ".", os.environ.copy(), 5
        )
        assert ret == 0
        assert int(out) == min(before + 10, 19)
    assert os.nice(0) == before


def test_report_and_real_values(tmp_path, simple_profile):
    brief = tmp_path / "brief.md"
    brief.write_text("demo")
    simple_profile.budget_trials = 3
    dest = generate(simple_profile, str(brief), str(tmp_path / "bundle"))
    cfg = yaml.safe_load((dest / "config.yaml").read_text())
    cfg["evaluator"]["command"] = [sys.executable, "-c", "print(-2.5)"]
    (dest / "config.yaml").write_text(yaml.safe_dump(cfg))

    def run(script, *args):
        return subprocess.run(
            [sys.executable, script, *args],
            cwd=dest,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )

    assert run("run_study.py", "--mode", "real").returncode == 0
    assert run("run_study.py", "--resume").returncode != 0
    assert run("verify.py").returncode != 0
    assert run("verify.py", "--mode", "real").returncode == 0
    report = (dest / "VERIFICATION_REPORT.md").read_text()
    assert "omitted for nonpositive" in report
    assert "unspecified" in report
    assert "STATISTICALLY_SIGNIFICANT" not in report
    assert "NO_OBSERVED_GAIN" in report
    log = dest / "trials.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    rows[0].update(status="BUILD_FAIL", objective=None)
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert "INSUFFICIENT_VALID_TRIALS" in run("verify.py", "--mode", "real").stdout
    trial = dest / "trial.json"
    trial.write_text(json.dumps({"trial_id": 0, "params": {"x": 2}}))
    for value in ("nan", '{"status":"CORRECTNESS_FAIL","objective":100}', "true"):
        cfg["evaluator"]["command"] = [sys.executable, "-c", f"print({value!r})"]
        (dest / "config.yaml").write_text(yaml.safe_dump(cfg))
        assert (
            json.loads(run("evaluator.py", "--trial-json", "trial.json").stdout)["status"]
            == "CORRECTNESS_FAIL"
        )


def test_demo_scores(cliff_profile):
    for x in range(16, 256, 16):
        status, score, _ = evaluate({"P": x}, 4, cliff_profile.model_dump())
        if status == "OK":
            assert 0 <= score <= 100


def test_gp_and_fallback(tmp_path, simple_profile):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    simple_profile.landscape = "smooth"
    brief = tmp_path / "brief.md"
    brief.write_text("smooth")
    for flag, expected in [([], "GPSampler"), (["--use-catalog-fallback"], "TPESampler")]:
        dest = generate(simple_profile, str(brief), str(tmp_path / expected))
        assert "GPSampler" in (dest / "PLAN.md").read_text()
        subprocess.run([sys.executable, "run_study.py", *flag], cwd=dest, check=True, timeout=60)
        rows = [json.loads(line) for line in (dest / "trials.jsonl").read_text().splitlines()]
        assert len(rows) == 5
        assert rows[-1]["sampler"] == expected


def test_infeasible_baseline_never_runs(tmp_path, cliff_profile):
    brief = tmp_path / "brief.md"
    brief.write_text("Demo")
    dest = generate(cliff_profile, str(brief), str(tmp_path / "bundle"))
    path = dest / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["profile"]["pre_eval_constraints"][0]["expression"] = "P < 32"
    cfg["evaluator"]["command"] = [sys.executable, "-c", "open('launched','w').close()"]
    path.write_text(yaml.safe_dump(cfg))
    result = subprocess.run(
        [sys.executable, "run_study.py", "--mode", "real"],
        cwd=dest,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Baseline violates" in result.stderr
    assert not (dest / "launched").exists()
    assert not (dest / "study.db").exists()


def test_missing_gp_dependency_falls_back(tmp_path, simple_profile, monkeypatch):
    from bayesmith.codegen import generator

    original = generator.verify_component

    def check(module, func, *args, **kwargs):
        if func == "GPSampler":
            return {"verified": False, "error": "no torch"}
        return original(module, func, *args, **kwargs)

    monkeypatch.setattr(generator, "verify_component", check)
    brief = tmp_path / "brief.md"
    brief.write_text("Demo")
    simple_profile.landscape = "smooth"
    dest = generate(simple_profile, str(brief), str(tmp_path / "bundle"))
    prov = json.loads((dest / "provenance.json").read_text())
    assert prov["dropped_suggestions"][0]["fallback_method"] == "tpe"
    assert prov["study"]["sampler"] == "TPESampler"
    assert "no torch" in (dest / "PLAN.md").read_text()
