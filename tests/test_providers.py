"""Provider routing and key handling without sending credentials to a network."""

import json

import pytest
from typer.testing import CliRunner

from bayesmith.cli import _clean_env, app
from bayesmith.planner import providers
from bayesmith.planner.language import characterize

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_keys(monkeypatch):
    for name in providers.KEY_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("provider", "variable", "host", "auth"),
    [
        ("openai", "OPENAI_API_KEY", "api.openai.com/v1/chat/completions", "Authorization"),
        ("anthropic", "ANTHROPIC_API_KEY", "api.anthropic.com/v1/messages", "x-api-key"),
        (
            "gemini",
            "GEMINI_API_KEY",
            f"generativelanguage.googleapis.com/v1beta/models/{providers.GEMINI_MODEL}:generateContent",
            "x-goog-api-key",
        ),
    ],
)
def test_auto_generates_reviewable_bundle(
    monkeypatch, tmp_path, examples_dir, provider, variable, host, auth
):
    httpx = pytest.importorskip("httpx")
    token = "private-credential-123"
    monkeypatch.setenv(variable, token)
    monkeypatch.setenv("BAYESMITH_API_KEY", "unrelated-secret")
    raw = (examples_dir / "bz2_compression/response.json").read_text()
    calls = []

    def post(url, **options):
        calls.append(url)
        assert url == f"https://{host}"
        assert not options["trust_env"]
        assert not options["follow_redirects"]
        assert options["headers"][auth] == ("Bearer " if provider == "openai" else "") + token
        assert "unrelated-secret" not in str(options)
        body = json.loads(options["content"])
        assert token not in options["content"]
        assert "single measurement subprocess" in options["content"]
        if provider == "anthropic":
            assert "anthropic-version" in options["headers"]
            assert body["max_tokens"] > 0
            assert "response_format" not in body
            data = {
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "private thoughts"},
                    {"type": "text", "text": raw[:20]},
                    {"type": "text", "text": raw[20:]},
                ],
            }
        elif provider == "openai":
            assert body["response_format"] == {"type": "json_object"}
            data = {"choices": [{"finish_reason": "stop", "message": {"content": raw}}]}
        else:
            assert body["generationConfig"]["responseMimeType"] == "application/json"
            data = {"candidates": [{"content": {"parts": [{"text": raw}]}}]}
        return httpx.Response(200, request=httpx.Request("POST", url), json=data)

    monkeypatch.setattr(httpx, "post", post)
    output = tmp_path / "study"
    args = [
        "generate",
        "--provider",
        "auto",
        "--target",
        "model",
        "--prompt",
        "Tune bz2",
        "--out",
        str(output),
        "--save-response",
    ]
    assert runner.invoke(app, args, input="n\n").exit_code != 0
    assert not calls
    assert not output.exists()
    result = runner.invoke(app, args, input="y\n")
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(calls) == 1
    assert f"Provider {provider}" in result.output
    assert host in result.output
    assert token not in result.output
    assert (output / "response.json").read_text() == raw
    assert (output / "benchmark.py").read_text() == json.loads(raw)["benchmark"]["source"]
    metadata = json.loads((output / "provenance.json").read_text())["llm_call_metadata"]
    assert metadata["provider"] == provider
    assert metadata["model"] == providers.DEFAULT_MODELS[provider]
    assert all(token not in file.read_text() for file in output.iterdir())


@pytest.mark.parametrize(
    ("key", "expected", "answer"),
    [
        ("sk-ant-api03-example", "anthropic", ""),
        ("sk-proj-example", "openai", ""),
        ("sk-svcacct-example", "openai", ""),
        ("AIza-example", "gemini", ""),
        ("AQ.example", "gemini", ""),
        ("sk-ambiguous", "anthropic", "anthropic\n"),
    ],
)
def test_key_entry_only_suggests_destination_before_review(
    monkeypatch, tmp_path, key, expected, answer
):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setattr(providers, "_read_key", lambda: key)
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("posted before approval"))
    result = runner.invoke(
        app,
        ["generate", "--ask-key", "--prompt", "test", "--out", str(tmp_path / "out")],
        input=answer + "n\n",
    )
    assert result.exit_code != 0
    assert f"Provider {expected}" in result.output
    assert ("ambiguous" in result.output) == bool(answer)
    assert key not in result.output


def test_conflicts_never_probe_or_forward_keys(monkeypatch):
    with pytest.raises(ValueError, match="No cloud"):
        providers.connect("auto", None, None, False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-private")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api-private")
    with pytest.raises(ValueError, match="Multiple"):
        providers.connect("auto", None, None, False)
    for provider in ("auto", "gemini", "openai", "anthropic"):
        with pytest.raises(ValueError, match="endpoint"):
            providers.connect(provider, None, "https://example.org", False)
    assert providers.connect("openai-compatible", "local", "http://localhost:8888", False).key == ""
    assert providers.connect("claude", "custom", None, False).model == "custom"
    assert providers.connect("chatgpt", None, None, False).provider == "openai"
    monkeypatch.setenv("GOOGLE_API_KEY", "example-google")
    assert providers.connect("gemini", None, None, False).key == "example-google"
    monkeypatch.setenv("GEMINI_API_KEY", "sk-proj-wrong")
    with pytest.raises(ValueError, match="conflicts"):
        providers.connect("gemini", None, None, False)
    assert not providers.KEY_NAMES.intersection(_clean_env())


@pytest.mark.parametrize(
    "args", [["--local-only", "--ask-key"], ["--planner", "rule-only", "--ask-key"], ["--ask-key"]]
)
def test_key_entry_requires_interactive_live_mode(tmp_path, args):
    result = runner.invoke(
        app, ["generate", "--prompt", "tune", "--out", str(tmp_path / "out"), *args]
    )
    assert result.exit_code == 2
    assert "API key (hidden)" not in result.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("provider", "response"),
    [
        ("openai", {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}),
        ("anthropic", {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "{}"}]}),
        (
            "anthropic",
            {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": '{"open_questions":["secret-key"]}'}],
            },
        ),
    ],
)
def test_partial_or_sensitive_replies_fail_closed(monkeypatch, provider, response):
    httpx = pytest.importorskip("httpx")
    monkeypatch.setenv(providers.CREDENTIALS[provider][0], "secret-key")
    monkeypatch.setattr("typer.confirm", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, **kwargs: httpx.Response(
            200, request=httpx.Request("POST", url), json=response
        ),
    )
    with pytest.raises(ValueError, match="invalid response"):
        characterize("test", None, None, None, None, False, provider=provider)
