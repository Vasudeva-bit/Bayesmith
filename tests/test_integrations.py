"""End-to-end contracts for engineer-initiated project integrations."""

import hashlib
import json
import shutil

import pytest
import yaml
from typer.testing import CliRunner

from bayesmith.cli import app
from bayesmith.codegen.templates.build import native_space
from bayesmith.ingest.project import context
from bayesmith.planner.language import Benchmark

runner = CliRunner()


def cli(*args, success=True):
    result = runner.invoke(app, list(map(str, args)))
    assert (result.exit_code == 0) == success, (result.output, result.exception)
    return result.output


def proposal(path, source, language="python", **options):
    path.write_text(
        json.dumps(
            {
                "parameters": [{"name": "size", "bounds": [1, 9], "baseline": 1}],
                "objectives": [{"name": "score", "direction": "maximize"}],
                "budget_trials": 6,
                "benchmark": {
                    "language": language,
                    "source": source,
                    "correctness": "Check the return value against a reference",
                    **options,
                },
            }
        )
    )


def test_model_python_approval_and_real_workflow(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "library.py").write_text("def transform(n): return n*n\n")
    (project / ".env").write_text("SECRET_KEY=private")
    (project / "link.py").symlink_to(project / "library.py")
    marker = tmp_path / "ran"
    monkeypatch.setenv("GEMINI_API_KEY", "UNSHARED_CREDENTIAL")
    monkeypatch.setenv("OPENAI_API_KEY", "OPENAI_PRIVATE")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "CLAUDE_PRIVATE")
    response = tmp_path / "response.json"
    proposal(
        response,
        f"""from pathlib import Path
import sys,json,os
import library
assert "GEMINI_API_KEY" not in os.environ
assert "OPENAI_API_KEY" not in os.environ
assert "ANTHROPIC_API_KEY" not in os.environ
n=json.loads(sys.argv[1])["size"]
Path({str(marker)!r}).touch()
assert library.transform(n)==n**2
print(n)
""",
    )
    dst = tmp_path / "bundle"
    args = [
        "generate",
        "--prompt",
        "Tune transform size",
        "--project",
        project,
        "--target",
        "model",
        "--local-only",
        "--llm-json",
        response,
        "--out",
        dst,
    ]
    cli(*args)
    assert not marker.exists()
    assert not (dst / "project").exists()
    cli("build", dst, success=False)
    cli("run", dst, success=False)
    assert not marker.exists()
    cli("build", dst, "--reviewed")
    assert not marker.exists()
    assert not (dst / "project/.env").exists()
    assert not (dst / "project/link.py").exists()
    cli("run", dst, "--budget", "4")
    assert marker.is_file()
    cli("verify", dst, "--pairs", "2")
    report = json.loads(cli("report", dst, "--json"))
    assert report["confirmation"]["wins"] == 2
    assert report["outcome"] == "POSITIVE_MEDIAN_IN_FRESH_PAIRS"
    assert len(report["confirmation"]["pairs"]) == 2
    assert "Fresh alternating pairs" in cli("report", dst)
    cli("run", dst, "--resume", "--budget", "6")
    cli("report", dst, success=False)
    (dst / "project/library.py").write_text("raise RuntimeError")
    cli("run", dst, "--resume", "--budget", "7", success=False)
    assert "transform" in (project / "library.py").read_text()


@pytest.mark.skipif(
    not shutil.which("gcc") or not shutil.which("make"), reason="C toolchain required"
)
def test_model_compiles_library_in_copy(tmp_path):
    project = tmp_path / "src"
    project.mkdir()
    (project / "mathlib.c").write_text("int twice(int x) {return 2*x;}")
    (project / "mathlib.h").write_text("int twice(int);")
    (project / "Makefile").write_text(
        "all:\n\tgcc -c mathlib.c -o mathlib.o\n\tar rcs libtest.a mathlib.o\n"
    )
    response = tmp_path / "response.json"
    proposal(
        response,
        """#include <stdio.h>
#include <stdlib.h>
#include "mathlib.h"
int main(int argc, char **argv) {
 int x=atoi(argv[1]); if (twice(x)!=2*x) return 1;
 printf("%d\\n",twice(x)); return 0;
}
""",
        "c",
        include_dirs=["."],
        library_dirs=["."],
        libraries=["test"],
        build_system="make",
    )
    dst = tmp_path / "out"
    cli(
        "generate",
        "--target",
        "model",
        "--prompt",
        "tune size",
        "--llm-json",
        response,
        "--out",
        dst,
        "--project",
        project,
    )
    cli("build", dst, "--reviewed")
    assert not (project / "libtest.a").exists()
    cli("run", dst, "--budget", "3")
    cli("verify", dst)
    assert json.loads(cli("report", dst, "--json"))["baseline"]["objective"] == 2


@pytest.mark.parametrize(
    "extra",
    [
        {"include_dirs": ["../../outside"]},
        {"libraries": ["-Xlinker"]},
        {"build_system": "bash"},
        {"library_dirs": ["/usr/lib"]},
        {"language": "shell"},
        {"source": "not valid Python!"},
    ],
)
def test_reject_unsafe_or_unsupported_build_arguments(extra):
    with pytest.raises(ValueError, match="validation error"):
        Benchmark.model_validate(
            {"language": "python", "source": "print(0)", "correctness": "ok", **extra}
        )


def test_project_read_only_context(tmp_path):
    project = tmp_path / "repo"
    project.mkdir()
    (project / "Makefile").write_text("all:\n\texit 9")
    (project / "library.py").write_text("def custom_solver(x): return x")
    (project / ".credentials.py").write_text("secret")
    (project / "alias.py").symlink_to(project / ".credentials.py")
    (project / "large.py").write_text("x" * 510000)
    data = json.loads(cli("inspect", "--project", project, "--prompt", "custom_solver"))
    assert {s["path"] for s in data["files"]} == {"library.py", "Makefile"}
    assert "secret" not in json.dumps(data)
    assert "nvcc" in data["tools"]
    assert data["files"] == context(project, "custom_solver")
    brief = tmp_path / "brief.md"
    brief.write_text("Tune custom_solver")
    content = cli("prompt", "--brief", brief, "--target", "model", "--project", project)
    assert "library.py" in content
    assert "single measurement subprocess" in content
    assert "single measurement subprocess" not in cli("prompt", "--brief", brief)


@pytest.mark.parametrize("share", [False, True])
def test_live_model_context_is_opt_in(tmp_path, monkeypatch, share):
    httpx = pytest.importorskip("httpx")
    project = tmp_path / "repo"
    project.mkdir()
    (project / "algo.py").write_text("LOCAL_MARKER = 123")
    monkeypatch.setenv("GEMINI_API_KEY", "TestCredentialExample")
    response = tmp_path / "response.json"
    proposal(response, "print(3)")

    def post(url, **options):
        assert ("LOCAL_MARKER" in options["content"]) == share
        assert "TestCredentialExample" not in options["content"]
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"candidates": [{"content": {"parts": [{"text": response.read_text()}]}}]},
        )

    monkeypatch.setattr(httpx, "post", post)
    args = [
        "generate",
        "--project",
        str(project),
        "--prompt",
        "tune algo",
        "--out",
        str(tmp_path / "out"),
        "--target",
        "model",
        "--provider",
        "gemini",
    ]
    result = runner.invoke(
        app, args + (["--share-context", "--save-response"] if share else []), input="y\n"
    )
    assert result.exit_code == 0, result.output
    assert ("LOCAL_MARKER" in result.output) == share
    assert not (tmp_path / "out/build_receipt.json").exists()
    saved = tmp_path / "out/response.json"
    assert saved.exists() == share
    if share:
        assert saved.read_bytes() == response.read_bytes()
        metadata = json.loads((tmp_path / "out/provenance.json").read_text())["llm_call_metadata"]
        assert hashlib.sha256(saved.read_bytes()).hexdigest() == metadata["response_sha256"]
        cli(
            "generate",
            "--target",
            "model",
            "--prompt",
            "tune algo",
            "--llm-json",
            saved,
            "--local-only",
            "--out",
            tmp_path / "replay",
        )
        assert (tmp_path / "replay/benchmark.py").read_bytes() == (
            tmp_path / "out/benchmark.py"
        ).read_bytes()


def test_native_openblas_bundle_and_probe(tmp_path):
    project = tmp_path / "OpenBLAS"
    for f in (
        "Makefile",
        "cblas.h",
        "common_param.h",
        "kernel/setparam-ref.c",
        "driver/others/dynamic.c",
    ):
        (project / f).parent.mkdir(exist_ok=True, parents=True)
        (project / f).touch()
    dst = tmp_path / "out"
    cli(
        "generate",
        "--prompt",
        "Tune OpenBLAS DGEMM P/Q/R 512x256x1024 in 12 trials",
        "--project",
        project,
        "--out",
        dst,
    )
    cfg = yaml.safe_load((dst / "config.yaml").read_text())
    assert cfg["integration"]["precision"] == "fp64"
    assert cfg["integration"]["shapes"] == [[512, 256, 1024]]
    assert cfg["budget_trials"] == 12
    assert not cfg["baseline"]
    assert "dgemm_p" in (dst / "hook.c").read_text()
    assert "cblas_dgemm" in (dst / "benchmark.c").read_text()
    native_space(cfg, "openblas", {"stock": [320, 320, 32768], "unroll": [8, 4]})
    assert cfg["baseline"] == {"P": 320, "Q": 320, "R": 32768}
    assert cfg["profile"]["parameters"][2]["choices"][-1] == 32768
    with pytest.raises(ValueError, match="Unsupported"):
        native_space(cfg, "openblas", {"stock": [321, 320, 32768], "unroll": [8, 4]})


def test_cuda_hardware_probe_is_deferred(tmp_path):
    dst = tmp_path / "cuda"
    cli(
        "generate",
        "--target",
        "cublaslt",
        "--prompt",
        "BF16 GEMM",
        "--shape",
        "2048x1024x512",
        "--workspace-mib",
        "8",
        "--cuda-root",
        tmp_path / "missing",
        "--out",
        dst,
    )
    cfg = yaml.safe_load((dst / "config.yaml").read_text())
    assert cfg["evaluator"]["command"] == ["./benchmark", "{algorithm}", "2048", "1024", "512", "8"]
    assert "cublasLtMatmulAlgoCheck" in (dst / "benchmark.cu").read_text()
    cli("build", dst, success=False)
    assert not (dst / "build_receipt.json").exists()
    with pytest.raises(ValueError, match="Fewer"):
        native_space(cfg, "cublaslt", {"choices": ["same", "same"]})
    native_space(cfg, "cublaslt", {"choices": ["a", "a", "b"]})
    assert cfg["baseline"] == {"algorithm": "a"}
    assert cfg["profile"]["parameters"][0]["choices"] == ["a", "b"]


@pytest.mark.parametrize(
    "options",
    [
        ["--target", "model"],
        ["--target", "openblas"],
        ["--target", "unknown"],
        ["--share-context"],
        ["--save-response"],
        ["--target", "cublaslt", "--shape", "9999x10x10"],
        ["--target", "cublaslt", "--shape", "1x2x3", "--shape", "4x5x6"],
        ["--target", "cublaslt", "--precision", "fp64"],
    ],
)
def test_reject_incomplete_integration(tmp_path, options):
    cli("generate", "--prompt", "tune gemm", "--out", tmp_path / "out", *options, success=False)
    assert not (tmp_path / "out").exists()


def test_nested_optimizer_rejected_before_generation(tmp_path):
    response = tmp_path / "nested.json"
    proposal(response, "import optuna\nstudy = optuna.create_study()  # private-contents")
    message = cli(
        "generate",
        "--target",
        "model",
        "--prompt",
        "tune the library",
        "--llm-json",
        response,
        "--out",
        tmp_path / "out",
        success=False,
    )
    assert "benchmark" in message
    assert "private-contents" not in message
    assert not (tmp_path / "out").exists()
