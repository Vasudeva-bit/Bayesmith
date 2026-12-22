"""v1.1 privacy, method selection and executable study contracts."""

import json
import subprocess
import sys

import pytest
import yaml
from typer.testing import CliRunner

from bayesmith.cli import app
from bayesmith.codegen.generator import generate
from bayesmith.planner.language import GEMINI_MODEL, characterize
from bayesmith.planner.strategy import resolve_strategy
from bayesmith.schemas.contract import TrialRecord
from bayesmith.schemas.profile import Objective, Strategy

runner = CliRunner()


@pytest.mark.parametrize("search", [False, True])
def test_gemini_prompt_review_and_grounding(tmp_path, monkeypatch, search):
    httpx = pytest.importorskip("httpx")
    key = "SECRET_GEMINI_TOKEN"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    calls = []
    response = {
        "parameters": [{"name": "n", "bounds": [1, 16], "baseline": 4}],
        "strategy": {
            "backend": "optuna",
            "surrogate": "tpe",
            "startup_trials": 4,
            "rationale": "Discrete steps",
        },
        "budget_trials": 9,
        "objectives": [{"name": "ms", "direction": "minimize"}],
    }

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"thought": True, "text": "private reasoning"},
                                {"text": json.dumps(response)},
                            ]
                        },
                        "groundingMetadata": {
                            "groundingChunks": [
                                {"web": {"uri": "https://example.org/", "title": "Source"}},
                                {"web": {"uri": "file:///etc/passwd"}},
                            ]
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    bench = tmp_path / "bench.py"
    bench.write_text("print('PRIVATE_BENCHMARK')")
    out = tmp_path / "bundle"
    args = [
        "generate",
        "--prompt",
        "Tune worker count for low latency",
        "--provider",
        "gemini",
        "--out",
        str(out),
        "--benchmark",
        str(bench),
    ]
    if search:
        args.extend(["--research", "--model", "gemini-custom"])
        args.append("--save-response")
    assert runner.invoke(app, [*args, "--local-only"], input="y\n").exit_code != 0
    assert runner.invoke(app, args, input="n\n").exit_code != 0
    assert not calls
    result = runner.invoke(app, args, input="y\n")
    assert result.exit_code == 0, result.output
    ((url, kwargs),) = calls
    model = "gemini-custom" if search else GEMINI_MODEL
    assert url == f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    assert kwargs["headers"]["x-goog-api-key"] == key
    assert not kwargs["follow_redirects"]
    assert not kwargs["trust_env"]
    assert kwargs["content"] in result.output
    assert "PRIVATE_BENCHMARK" not in result.output
    assert key not in result.output
    assert all(key not in file.read_text() for file in out.iterdir())
    if search:
        assert (out / "response.json").read_text() == json.dumps(response)
    else:
        assert not (out / "response.json").exists()
    body = json.loads(kwargs["content"])
    assert ("tools" in body) == search
    assert "qLogNEHVI" in body["contents"][0]["parts"][0]["text"]
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["llm_call_metadata"]["research_requested"] == search
    assert provenance["retrieved_sources"] == (
        [{"url": "https://example.org/", "title": "Source"}] if search else []
    )
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["n_startup_trials"] == 4
    assert cfg["budget_trials"] == 9
    assert cfg["sampler"] == "TPESampler"
    assert "Discrete steps" in (out / "PLAN.md").read_text()


def test_reject_unsafe_provider_options(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        characterize("demo", None, None, None, None, False, provider="gemini")
    with pytest.raises(ValueError, match="fixed Google"):
        characterize("demo", None, None, None, "https://example.org", False, provider="gemini")
    with pytest.raises(ValueError, match="research"):
        characterize("demo", None, None, None, None, False, research=True)
    monkeypatch.setenv("GEMINI_API_KEY", "DO_NOT_PRINT")
    with pytest.raises(ValueError, match="API key"):
        characterize("demo DO_NOT_PRINT", None, None, None, None, False, provider="gemini")
    path = tmp_path / "proposal.json"
    path.write_text('{"strategy":{"backend":"botorch","kernel":"exec"}}')
    with pytest.raises(ValueError, match="invalid model JSON"):
        characterize("demo", None, path, None, None, True)


@pytest.mark.parametrize(
    "strategy",
    [
        {"backend": "optuna", "kernel": "rbf"},
        {"backend": "optuna", "acquisition": "qNEHVI"},
        {"backend": "botorch", "surrogate": "tpe"},
        {"backend": "botorch", "acquisition": "qLogNEHVI"},
        {"backend": "sklearn", "acquisition": "qLogEI"},
        {"backend": "optuna", "startup_trials": 6},
    ],
)
def test_incompatible_strategy_fails_before_writing(simple_profile, strategy, tmp_path):
    simple_profile.strategy = Strategy(**strategy)
    with pytest.raises(ValueError, match=r"requires|TPE|exceeds|cannot"):
        generate(simple_profile, "unused", str(tmp_path / "bundle"))
    assert not (tmp_path / "bundle").exists()


def test_backend_and_objective_selection(simple_profile, mixed_profile):
    simple_profile.objectives.append(Objective(name="time", direction="minimize"))
    assert resolve_strategy(simple_profile).acquisition == "qLogNEHVI"
    assert resolve_strategy(simple_profile, "optuna").surrogate == "tpe"
    mixed_profile.objectives.append(Objective(name="memory", direction="minimize"))
    assert resolve_strategy(mixed_profile).backend == "optuna"
    with pytest.raises(ValueError, match="numeric"):
        resolve_strategy(mixed_profile, "botorch")
    simple_profile.strategy = Strategy(backend="botorch", acquisition="qNEHVI")
    assert resolve_strategy(simple_profile).acquisition == "qNEHVI"
    with pytest.raises(ValueError, match="conflicts"):
        resolve_strategy(simple_profile, "optuna")


def run(bundle, *opts, script="run_study.py", success=True):
    result = subprocess.run(
        [sys.executable, script, "--mode", "real", *opts],
        cwd=bundle,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert (result.returncode == 0) == success, result.stderr
    return result


@pytest.mark.parametrize(
    ("backend", "kernel", "acquisition"),
    [
        ("botorch", "rbf", "qLogEI"),
        ("botorch", "matern52", "qLogNEI"),
        ("sklearn", "matern32", "UCB"),
    ],
)
def test_scalar_gp_acquisition(tmp_path, backend, kernel, acquisition, simple_profile):
    pytest.importorskip(backend)
    simple_profile.strategy = Strategy(
        backend=backend, kernel=kernel, acquisition=acquisition, startup_trials=2
    )
    simple_profile.budget_trials = 4
    brief = tmp_path / "brief.md"
    brief.write_text("numeric demo")
    bench = tmp_path / "score.py"
    bench.write_text("import sys,json; print(-(json.loads(sys.argv[1])['x']-6)**2)")
    dest = generate(simple_profile, str(brief), str(tmp_path / "study"), benchmark=bench)
    run(dest)
    rows = [
        TrialRecord.model_validate_json(line)
        for line in (dest / "trials.jsonl").read_text().splitlines()
    ]
    assert [r.proposal_source for r in rows] == ["baseline", "sobol", acquisition, acquisition]
    assert len({r.params["x"] for r in rows}) == 4
    assert kernel in (dest / "PLAN.md").read_text()
    run(dest, script="verify.py")
    assert json.loads((dest / "results.json").read_text())["best"]["objective"] == max(
        r.objective for r in rows
    )


@pytest.mark.parametrize("acquisition", ["qLogNEHVI", "qNEHVI"])
def test_pareto_example_and_resume(tmp_path, examples_dir, acquisition):
    pytest.importorskip("botorch")
    example = examples_dir / "pareto"
    dest = tmp_path / "study"
    response = tmp_path / "response.json"
    response.write_text((example / "response.json").read_text().replace("qLogNEHVI", acquisition))
    res = runner.invoke(
        app,
        [
            "generate",
            "--prompt",
            (example / "brief.md").read_text(),
            "--llm-json",
            str(response),
            "--local-only",
            "--benchmark",
            str(example / "benchmark.py"),
            "--out",
            str(dest),
        ],
    )
    assert res.exit_code == 0, res.output
    run(dest, "--budget", "3")
    run(dest, "--resume", "--budget", "5")
    rows = [
        TrialRecord.model_validate_json(line)
        for line in (dest / "trials.jsonl").read_text().splitlines()
    ]
    assert [r.proposal_source for r in rows] == [
        "baseline",
        "sobol",
        "sobol",
        acquisition,
        acquisition,
    ]
    assert all(set(r.objectives) == {"bytes", "time_ns"} for r in rows)
    run(dest, script="verify.py")
    result = json.loads((dest / "results.json").read_text())
    assert result["outcome"] == "OBSERVED_PARETO_FRONT"
    assert result["best"] is None
    assert result["pareto_front"]
    assert len({r.params["level"] for r in rows}) == 5
    rows[0].objectives["bytes"] += 1
    (dest / "trials.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows))
    assert "disagree" in run(dest, "--resume", success=False).stderr


def test_two_objective_optuna_mixed_directions_and_failure(tmp_path, simple_profile, monkeypatch):
    simple_profile.objectives = [
        Objective(name="cost", direction="minimize"),
        Objective(name="speed"),
    ]
    bench = tmp_path / "bench.py"
    bench.write_text("""import json,os,sys
assert 'GEMINI_API_KEY' not in os.environ
x=json.loads(sys.argv[1])['x']
print(json.dumps({'objectives':{'cost':x,'speed':x}}))
""")
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_TOKEN")
    dest = generate(
        simple_profile, str(bench), str(tmp_path / "study"), backend="optuna", benchmark=bench
    )
    run(dest)
    run(dest, script="verify.py")
    result = json.loads((dest / "results.json").read_text())
    assert len(result["pareto_front"]) == result["status_counts"]["OK"] >= 2
    bench.write_text("print(1000)")
    bad = generate(
        simple_profile, str(bench), str(tmp_path / "bad"), backend="optuna", benchmark=bench
    )
    run(bad, "--budget", "1", success=False)
    assert json.loads((bad / "trials.jsonl").read_text())["status"] == "CORRECTNESS_FAIL"


def test_inline_stdin_and_engineer_cap(tmp_path):
    proposal = tmp_path / "proposal.json"
    proposal.write_text(
        json.dumps(
            {
                "parameters": [{"name": "x", "bounds": [1, 10]}],
                "budget_trials": 50,
                "strategy": {"backend": "optuna", "startup_trials": 20},
            }
        )
    )
    dest = tmp_path / "study"
    args = [
        "generate",
        "--prompt",
        "-",
        "--out",
        str(dest),
        "--max-trials",
        "5",
        "--llm-json",
        str(proposal),
    ]
    result = runner.invoke(app, args, input="Tune the integer x for throughput")
    assert result.exit_code == 0, result.output
    cfg = yaml.safe_load((dest / "config.yaml").read_text())
    assert cfg["budget_trials"] == 5
    assert cfg["n_startup_trials"] == 3
    assert cfg["profile"]["problem"] == "Tune the integer x for throughput"
    assert "inline_prompt" in json.loads((dest / "provenance.json").read_text())["input_sha256"]


def test_pareto_removes_dominated_and_preserves_ties(tmp_path, monkeypatch):
    from bayesmith.codegen.templates.verify import report_pareto

    monkeypatch.chdir(tmp_path)
    objectives = [
        {"name": "latency", "direction": "minimize"},
        {"name": "throughput", "direction": "maximize"},
    ]
    rows = [
        dict(
            trial_id=i,
            params={"x": i},
            direction="multi",
            status="OK",
            objective_names=["latency", "throughput"],
            directions=["minimize", "maximize"],
            objectives={"latency": x, "throughput": y},
        )
        for i, (x, y) in enumerate([(3, 5), (1, 3), (2, 3), (3, 6), (3, 6), (4, 8), (0, 10)])
    ]
    rows[-1]["imputed"] = True
    report_pareto(rows, objectives, {"OK": 7}, "real")
    result = json.loads((tmp_path / "results.json").read_text())
    assert [entry["trial_id"] for entry in result["pareto_front"]] == [1, 3, 4, 5]
    assert result["baseline"]["trial_id"] == 0


def test_research_refusal_does_not_retry_or_expose_provider_body(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    calls = []

    def post(url, **kwargs):
        calls.append(json.loads(kwargs["content"]))
        return httpx.Response(400, request=httpx.Request("POST", url), text="PRIVATE_RESPONSE")

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_TOKEN")
    out = tmp_path / "study"
    result = runner.invoke(
        app,
        [
            "generate",
            "--prompt",
            "Minimize cost",
            "--provider",
            "gemini",
            "--research",
            "--out",
            str(out),
        ],
        input="y\n",
    )
    assert result.exit_code == 2
    assert len(calls) == 1
    assert calls[0]["tools"] == [{"googleSearch": {}}]
    assert "HTTP 400" in result.output
    assert "PRIVATE_RESPONSE" not in result.output
    assert not out.exists()


@pytest.mark.parametrize(
    ("args", "expected"), [([], 60), (["--model-timeout", "600", "--response-format", "json"], 600)]
)
def test_model_inactivity_timeout(tmp_path, monkeypatch, args, expected):
    httpx = pytest.importorskip("httpx")
    calls = []

    def slow_endpoint(url, **options):
        calls.append(options["timeout"])
        body = json.loads(options["content"])
        if args:
            assert body.get("response_format") == {"type": "json_object"}
        else:
            assert "response_format" not in body
        raise httpx.ReadTimeout("private server diagnostics")

    monkeypatch.setattr(httpx, "post", slow_endpoint)
    dest = tmp_path / "slow"
    result = runner.invoke(
        app,
        [
            "generate",
            "--provider",
            "openai-compatible",
            "--model",
            "test",
            "--endpoint",
            "http://127.0.0.1:8080/v1/chat/completions",
            "--prompt",
            "Tune this library",
            "--out",
            str(dest),
            *args,
        ],
        input="y\n",
    )
    assert calls == [expected]
    assert result.exit_code != 0
    assert "timed out" in result.output
    assert "private server diagnostics" not in result.output
    assert not dest.exists()


@pytest.mark.parametrize(
    "mode", [["--provider", "gemini"], ["--local-only"], ["--planner", "rule-only"]]
)
def test_json_mode_requires_chat_api(tmp_path, mode):
    result = runner.invoke(
        app,
        [
            "generate",
            "--prompt",
            "test",
            "--out",
            str(tmp_path / "out"),
            "--response-format",
            "json",
            *mode,
        ],
    )
    assert result.exit_code != 0
    assert "OpenAI-compatible" in result.output


def test_invalid_json_does_not_leak_the_proposal(monkeypatch):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr("typer.confirm", lambda *args, **kwargs: True)

    def incomplete(url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": '{"private_setting":"private value"'}}]},
        )

    monkeypatch.setattr(httpx, "post", incomplete)
    with pytest.raises(ValueError, match="complete JSON object") as error:
        characterize(
            "demo",
            None,
            None,
            "local-model",
            "http://localhost:8900/v1/chat/completions",
            False,
            target="model",
        )
    assert "private" not in str(error.value)
    assert "--response-format json" in str(error.value)


@pytest.mark.parametrize("target", [None, "model"])
def test_schema_request_matches_only_the_requested_mode(tmp_path, monkeypatch, target):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr("typer.confirm", lambda *args, **kwargs: True)

    def receive(url, **kwargs):
        payload = json.loads(kwargs["content"])
        form = payload["response_format"]
        assert form["type"] == "json_schema"
        schema = form["json_schema"]["schema"]
        assert ("benchmark" in schema["properties"]) == (target == "model")
        assert json.dumps(schema) in payload["messages"][0]["content"]
        # Ignore the requested schema to confirm that local validation stays on.
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": '{"unsupported":"redacted"}'}}]},
        )

    monkeypatch.setattr(httpx, "post", receive)
    with pytest.raises(ValueError, match="invalid model JSON") as error:
        characterize(
            "measure one setting",
            None,
            None,
            "local",
            "http://localhost:8080/v1/chat/completions",
            False,
            target=target,
            response_format="schema",
        )
    assert "redacted" not in str(error.value)
