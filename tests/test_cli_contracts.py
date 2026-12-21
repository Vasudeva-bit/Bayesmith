"""Public CLI behavior, from a brief through a disposable smoke study."""

import json

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from bayesmith import __version__
from bayesmith.backends.optuna_backend import OptunaBackend
from bayesmith.cli import app
from bayesmith.ingest.brief_parser import parse_brief
from bayesmith.planner import rule_engine
from bayesmith.planner.language import characterize
from bayesmith.schemas.backend_matrix import BackendMatrixEntry
from bayesmith.schemas.profile import build_constraint_namespace

runner = CliRunner()


def invoke(*args, **kwargs):
    result = runner.invoke(app, list(map(str, args)), **kwargs)
    assert result.exit_code == 0, result.output
    return result.stdout


@pytest.mark.parametrize(
    "name",
    [
        "db_config",
        "gpu_tile_search",
        "synthetic_noisy_cliff",
        "openblas_gemm_pqr",
        "sktime_airline",
        "prose",
    ],
)
def test_example_smoke_preserves_bundle(name, examples_dir, tmp_path):
    example = examples_dir / name
    bundle = tmp_path / "study"
    args = []
    if name == "openblas_gemm_pqr":
        args = ["--code", example / "fixtures"]
    elif name == "prose":
        args = ["--planner", "llm", "--llm-json", example / "response.json", "--local-only"]
    elif name == "sktime_airline":
        args = ["--benchmark", example / "benchmark.py"]
    invoke("generate", "--brief", example / "brief.md", "--out", bundle, *args)
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}
    assert "Synthetic harness smoke check passed" in invoke("check-harness", bundle)
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == before


def test_scriptable_commands():
    assert invoke("--version").strip() == __version__
    assert json.loads(invoke("rules", "lint", "--json"))["rules"] > 0
    info = json.loads(invoke("inspect-backends", terminal_width=20, color=True))
    assert info["optuna"]["installed"]
    assert set(info) == {"optuna", "botorch", "sklearn", "smac3"}


def test_scanned_step_and_infeasible_baseline(tmp_path):
    code = tmp_path / "limits.h"
    code.write_text("#define STEP 4\n#define CAP 8\n#define OTHER 99\n")
    brief = tmp_path / "brief.md"
    brief.write_text("""```yaml
parameters: [{name: x, type: stepped_integer, bounds: [4, 16], step: STEP, baseline: 12}]
pre_eval_constraints: [{name: fits, expression: "x <= CAP"}]
```
""")
    info = json.loads(invoke("validate-brief", "--brief", brief, "--code", code, "--json"))
    assert info["baseline_feasible"] is False
    assert info["profile"]["parameters"][0]["step"] == 4
    assert info["profile"]["hardware_context"]["extra"] == {"CAP": 8}
    assert info["resolved_constants"]["STEP"]["source_ref"] == f"{code}:1"
    assert any(rule["method"] == "tpe" for rule in info["proposed_rules"])
    env = tmp_path / "env.yaml"
    env.write_text("CAP: 32")
    updated = json.loads(
        invoke("validate-brief", "--brief", brief, "--code", code, "--env", env, "--json")
    )
    assert updated["baseline_feasible"] is True


def test_aggregate_cache_never_used_as_per_domain_limit(tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("```yaml\nhardware_context: {l3_aggregate_bytes: 1024}\n```")
    profile, _ = parse_brief(brief)
    assert any("per-domain L3" in q for q in profile.open_questions)
    assert not build_constraint_namespace(profile, {}, {"L3_AGGREGATE_BYTES": 512})
    brief.write_text(
        brief.read_text()
        + """
```yaml
pre_eval_constraints: [{name: fits, expression: "128 <= L3_AGGREGATE_BYTES"}]
```
"""
    )
    with pytest.raises(ValidationError, match="unknown variable"):
        parse_brief(brief)


def test_interactive_answers_are_recorded_and_skips_remain(tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("""```yaml
parameters: [{name: x, bounds: [1, 8]}]
open_questions: ["Target machine?", "Workload?"]
```""")
    bundle = tmp_path / "bundle"
    invoke("generate", "--interactive", "--brief", brief, "--out", bundle, input="laptop\n\n")
    profile = json.loads((bundle / "provenance.json").read_text())["profile"]
    assert profile["open_questions"] == ["Workload?"]
    assert any("Target machine? -> laptop" in a for a in profile["assumptions_made"])


@pytest.mark.parametrize("flags", [["--research"], ["--backend", "unknown"], ["--model", "unused"]])
def test_unsupported_options_leave_no_bundle(tmp_path, flags):
    brief = tmp_path / "brief.md"
    brief.write_text("demo")
    bundle = tmp_path / "bundle"
    result = runner.invoke(app, ["generate", "--brief", str(brief), "--out", str(bundle), *flags])
    assert result.exit_code == 2
    assert not bundle.exists()


def test_offline_json_allows_one_fence_only(tmp_path):
    response = tmp_path / "proposal"
    fenced = '```json\n{"budget_trials": 8}\n```'
    response.write_text(fenced)
    proposal, metadata = characterize(response, None, response, None, None, True)
    assert proposal == {"budget_trials": 8}
    assert metadata["source"] == "offline"
    for invalid in ("preamble\n" + fenced, fenced + "\n" + fenced, '```json\n{"command":"x"}\n```'):
        response.write_text(invalid)
        with pytest.raises(ValueError, match="invalid model JSON"):
            characterize(response, None, response, None, None, True)


def test_lint_rejects_unknown_predicates(monkeypatch):
    methods, rules, refs = rule_engine._load_catalog()
    rules[0]["when"] = "typo"
    monkeypatch.setattr(rule_engine, "_load_catalog", lambda: (methods, rules, refs))
    result = runner.invoke(app, ["rules", "lint"])
    assert result.exit_code == 1
    assert "unknown predicate typo" in result.output


@pytest.mark.parametrize("invalid", [{}, {"capabilities": {"continuous_typo": True}}])
def test_invalid_capability_matrix(invalid):
    with pytest.raises(ValidationError):
        BackendMatrixEntry(backend="optuna", **invalid)


@pytest.mark.parametrize(("budget", "expected"), [(1, 1), (2, 2), (5, 3), (12, 4), (100, 5)])
def test_startup_observations_respect_budget_and_dimensions(cliff_profile, budget, expected):
    cliff_profile.budget_trials = budget
    study = OptunaBackend().build_study_config(cliff_profile)
    assert study["sampler_kwargs"]["n_startup_trials"] == expected


def test_api_error_exposes_status_only(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    brief = tmp_path / "brief.md"
    brief.write_text("Tune the batch size")
    bundle = tmp_path / "bundle"

    def rate_limited(url, **kwargs):
        return httpx.Response(429, request=httpx.Request("POST", url), text="sensitive details")

    monkeypatch.setattr(httpx, "post", rate_limited)
    monkeypatch.setenv("BAYESMITH_API_KEY", "PRIVATE_TOKEN")
    result = runner.invoke(
        app,
        [
            "generate",
            "--brief",
            str(brief),
            "--out",
            str(bundle),
            "--planner",
            "llm",
            "--model",
            "demo",
            "--endpoint",
            "https://example.org/v1/chat/completions",
        ],
        input="y\n",
    )
    assert result.exit_code == 2
    assert "HTTP 429" in result.output
    assert "sensitive details" not in result.output
    assert "PRIVATE_TOKEN" not in result.output
    assert not bundle.exists()


def test_smoke_check_ignores_stale_reports(tmp_path):
    (tmp_path / "config.yaml").write_text("budget_trials: 1")
    for name in ("run_study.py", "verify.py", "VERIFICATION_REPORT.md", "results.json"):
        (tmp_path / name).touch()
    result = runner.invoke(app, ["check-harness", str(tmp_path)])
    assert result.exit_code == 2
    assert "results.json" in result.output


def test_demo_only_runs_the_bundled_workload(tmp_path, monkeypatch):
    import sys

    from bayesmith import cli

    calls = []

    def record(args, *, env, check):
        calls.append((args, env["BAYESMITH_PYTHON"]))
        return cli.subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(cli.subprocess, "run", record)
    monkeypatch.setattr(cli, "find_spec", lambda _: None)
    dest = tmp_path / "my study"
    args = ["demo", "sktime", "--out", str(dest)]
    assert runner.invoke(app, args).exit_code == 2
    monkeypatch.setattr(cli, "find_spec", lambda _: True)
    assert runner.invoke(app, ["demo", "../arbitrary"]).exit_code == 2
    assert not calls
    invoke(*args)
    ((cmd, interpreter),) = calls
    assert cmd[1:] == [str(cli._examples_root() / "sktime_airline/run.sh"), str(dest)]
    assert interpreter == sys.executable
    dest.mkdir()
    (dest / "study.db").touch()
    assert runner.invoke(app, args).exit_code == 2
    assert len(calls) == 1
