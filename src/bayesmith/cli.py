"""Bayesmith command line interface."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.pretty import Pretty

from bayesmith import __version__
from bayesmith.backends.introspection import inspect_backend
from bayesmith.codegen.generator import generate
from bayesmith.codegen.integration import prepare
from bayesmith.ingest.brief_parser import parse_brief
from bayesmith.ingest.code_scanner import scan_code
from bayesmith.ingest.project import context, environment
from bayesmith.planner.language import characterize, prompt
from bayesmith.planner.providers import KEY_NAMES
from bayesmith.planner.rule_engine import lint_catalog, plan
from bayesmith.planner.strategy import resolve_strategy
from bayesmith.schemas.profile import constraints_pass

app = typer.Typer(help="Generate auditable Bayesian optimization harnesses.", no_args_is_help=True)
rules_app = typer.Typer(help="Inspect and lint the method catalog.")
example_app = typer.Typer(help="List or copy bundled examples.")
app.add_typer(rules_app, name="rules")
app.add_typer(example_app, name="example")
console = Console()


@app.command("generate")
def generate_command(
    brief: Path | None = typer.Option(None, "--brief", exists=True, readable=True, dir_okay=False),
    text: str | None = typer.Option(
        None, "--prompt", help="Inline engineering brief, or - to read stdin."
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="auto, gemini, openai, anthropic or openai-compatible. Enables model planning.",
    ),
    ask_key: bool = typer.Option(
        False,
        "--ask-key",
        help="Enter a hidden API key for this request. Defaults to provider auto.",
    ),
    out: Path = typer.Option(..., "--out"),
    benchmark: Path | None = typer.Option(
        None,
        "--benchmark",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Copy a trusted Python benchmark taking a JSON parameter object as its first argument.",
    ),
    target: str | None = typer.Option(
        None, "--target", help="openblas, cublaslt or model. Generate a real integration."
    ),
    project: Path | None = typer.Option(
        None,
        "--project",
        exists=True,
        file_okay=False,
        help="Source checkout to copy during build.",
    ),
    share_context: bool = typer.Option(
        False,
        "--share-context",
        help="Include project excerpts and hardware facts in the reviewed API payload.",
    ),
    cuda_root: Path | None = typer.Option(
        None, "--cuda-root", file_okay=False, help="CUDA toolkit prefix."
    ),
    shape: list[str] = typer.Option(
        [], "--shape", help="GEMM MxNxK. Repeat for multiple OpenBLAS shapes."
    ),
    precision: str | None = typer.Option(
        None, "--precision", help="fp32 or fp64 for OpenBLAS, bf16 for cuBLASLt."
    ),
    workspace_mib: int = typer.Option(64, "--workspace-mib", min=0, max=4096),
    cores: str = typer.Option(
        "HASWELL ZEN COOPERLAKE", "--cores", help="OpenBLAS DYNAMIC_LIST for x86-64."
    ),
    code: list[Path] = typer.Option([], "--code", exists=True),
    notes: Path | None = typer.Option(None, "--notes", exists=True, readable=True),
    env: Path | None = typer.Option(None, "--env", exists=True, readable=True),
    backend: str = typer.Option("auto", "--backend"),
    planner: str | None = typer.Option(None, "--planner"),
    llm_json: Path | None = typer.Option(None, "--llm-json", exists=True, dir_okay=False),
    model: str | None = typer.Option(None, "--model"),
    save_response: bool = typer.Option(
        False,
        "--save-response",
        help="Keep the validated model reply in response.json for offline replay.",
    ),
    endpoint: str | None = typer.Option(None, "--endpoint", help="Full chat completions URL"),
    response_format: str | None = typer.Option(
        None,
        "--response-format",
        help="Request json or schema output from a compatible chat endpoint.",
    ),
    model_timeout: int = typer.Option(
        60,
        "--model-timeout",
        min=1,
        max=1800,
        help="Model API inactivity timeout in seconds. Increase for local CPU inference.",
    ),
    research: bool = typer.Option(
        False,
        "--research",
        help="Allow Gemini Google Search for this request only. May incur charges.",
    ),
    max_trials: int | None = typer.Option(
        None,
        "--max-trials",
        min=1,
        max=10000,
        help="Cap the proposed study budget during generation.",
    ),
    local_only: bool = typer.Option(False, "--local-only"),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Prompt engineer to resolve open questions before generation.",
    ),
) -> None:
    """Generate PLAN.md, provenance, config, and a standalone harness."""
    if (brief is None) == (text is None):
        raise typer.BadParameter("Supply exactly one of --brief or --prompt")
    if text == "-":
        text = typer.prompt("Describe the tuning scope") if sys.stdin.isatty() else sys.stdin.read()
    if text is not None and not text.strip():
        raise typer.BadParameter("The prompt is empty")
    if backend not in {"auto", "optuna", "botorch", "sklearn"}:
        raise typer.BadParameter("choose auto, optuna, botorch, or sklearn")
    if ask_key:
        if local_only or llm_json:
            raise typer.BadParameter("--ask-key requires a live model request")
        provider = provider or "auto"
    planner = planner or ("llm" if provider or llm_json else "rule-only")
    if save_response and (planner != "llm" or llm_json or local_only):
        raise typer.BadParameter("--save-response requires a live model request")
    if response_format not in (None, "json", "schema"):
        raise typer.BadParameter("Use --response-format json or schema")
    if response_format and (
        planner != "llm" or provider in ("gemini", "anthropic", "claude") or llm_json or local_only
    ):
        raise typer.BadParameter("--response-format requires a live OpenAI-compatible request")
    if planner not in ("rule-only", "llm"):
        raise typer.BadParameter("choose --planner rule-only or --planner llm")
    if planner == "rule-only" and (provider or llm_json or model or endpoint or research):
        raise typer.BadParameter("choose --provider or --planner llm for model options")
    if llm_json and (model or endpoint or provider or research):
        raise typer.BadParameter("Use either --llm-json or live API options.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise typer.BadParameter("Choose an empty output directory.")
    if text and target is None and not benchmark:
        if project and re.search(r"\bopenblas\b", text, re.I) and re.search(r"gemm", text, re.I):
            target = "openblas"
        elif cuda_root and re.search(r"\bcublas(?:lt)?\b", text, re.I):
            target = "cublaslt"
    if target not in (None, "openblas", "cublaslt", "model"):
        raise typer.BadParameter("Choose --target openblas, cublaslt or model")
    if target and benchmark:
        raise typer.BadParameter("Use --target or --benchmark separately")
    if project and target not in ("openblas", "model"):
        raise typer.BadParameter("--project requires --target openblas or model")
    if target == "model" and planner != "llm":
        raise typer.BadParameter("--target model requires --provider or --llm-json")
    if (shape or precision) and target not in ("openblas", "cublaslt"):
        raise typer.BadParameter("--shape and --precision require a native GEMM target")
    if share_context and (planner != "llm" or llm_json or local_only):
        raise typer.BadParameter("--share-context requires a live model request")
    if project and out.resolve().is_relative_to(project.resolve()):
        raise typer.BadParameter("Choose an output directory outside the target checkout")
    proposal = metadata = None
    reply = StringIO() if save_response else None
    source = brief or Path("prompt.md")
    try:
        scope = text if text is not None else source.read_text()
        if target in ("openblas", "cublaslt"):
            if not shape:
                shape = re.findall(r"(?<!\d)\d+[xX]\d+[xX]\d+(?!\d)", scope)
            match = re.search(r"\b(\d+)\s+(?:trials|proposals)\b", scope, re.I)
            if match and max_trials is None:
                max_trials = int(match.group(1))
                if not 1 <= max_trials <= 10000:
                    raise ValueError("Budget must be between 1 and 10000")
        payload_context: dict[str, Any] | None = None
        if share_context:
            payload_context = {
                "environment": environment(cuda_root),
                "files": context(project, scope) if project else [],
            }
        if planner == "llm":
            proposal, metadata = characterize(
                text if text is not None else source,
                notes,
                llm_json,
                model,
                endpoint,
                local_only,
                provider=provider or "openai-compatible",
                ask_key=ask_key,
                research=research,
                timeout=model_timeout,
                response_format=response_format,
                response_sink=reply,
                backend=backend,
                target=target,
                context=payload_context,
            )
            if payload_context:
                metadata["context_files"] = [f["path"] for f in payload_context["files"]]
        authored = proposal.pop("benchmark", None) if proposal else None
        profile, _ = parse_brief(
            source,
            [str(p) for p in code],
            notes.read_text() if notes else None,
            str(env) if env else None,
            proposal,
            inline_text=text,
        )
        if (
            authored
            and proposal
            and [p.name for p in profile.parameters] != [p["name"] for p in proposal["parameters"]]
        ):
            raise ValueError("Model benchmark parameter names or order disagree with the brief")
        integration = (
            prepare(
                profile,
                target,
                project,
                cuda_root,
                shape,
                precision,
                workspace_mib,
                cores,
                authored,
                scope,
            )
            if target
            else None
        )
    except (ValueError, OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from None
    if max_trials is not None and max_trials < profile.budget_trials:
        profile.budget_trials = max_trials
        profile.assumptions_made.append(f"Engineer capped the search at {max_trials} proposals.")
        if profile.strategy and (profile.strategy.startup_trials or 0) > max_trials:
            profile.strategy.startup_trials = None
    if interactive and profile.open_questions:
        console.print("[bold cyan]Interactive Clarification Mode[/bold cyan]")
        answered = []
        for q in list(profile.open_questions):
            ans = typer.prompt(
                f"[Clarification] {q}\nYour answer (leave empty to skip)", default=""
            )
            if ans.strip():
                profile.assumptions_made.append(f"Confirmed by engineer: {q} -> {ans.strip()}")
                answered.append(q)
        for q in answered:
            profile.open_questions.remove(q)

    inputs = (
        ([str(brief)] if brief else [])
        + list(map(str, code))
        + ([str(notes)] if notes else [])
        + ([str(env)] if env else [])
    )
    if llm_json:
        inputs.append(str(llm_json))
    try:
        path = generate(
            profile,
            str(source),
            str(out),
            backend,
            inputs,
            planner,
            metadata,
            benchmark,
            inline_text=text,
            integration=integration,
        )
        if reply is not None:
            with (path / "response.json").open("xb") as saved:
                saved.write(reply.getvalue().encode())
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    console.print(f"Generated harness at {path}", style="green")
    console.print(
        f"Profile: {len(profile.parameters)} parameters; assumptions/open questions: {len(profile.assumptions_made) + len(profile.open_questions)}"
    )
    config = yaml.safe_load((path / "config.yaml").read_text())
    design = config["strategy"]
    typer.echo(
        f"Review PLAN.md before execution. Backend {config['backend']}, sampler {config['sampler']}, acquisition {design['acquisition']}, budget {config['budget_trials']}."
    )
    if integration:
        typer.echo(
            f"Review {integration['source_file']}, build.py and config.yaml before bayesmith build."
        )
        if target == "model":
            typer.echo(
                "Model-authored source requires --reviewed. It will run with your permissions."
            )
        else:
            typer.echo(
                "The device probe determines the baseline and parameter values during build."
            )
    if not profile.parameters:
        typer.echo("Draft only. Provide parameters in YAML or use --provider gemini.")


@app.command("prompt")
def export_prompt(
    target: str | None = typer.Option(None, "--target"),
    project: Path | None = typer.Option(None, "--project", exists=True, file_okay=False),
    brief: Path = typer.Option(..., "--brief", exists=True),
    notes: Path | None = typer.Option(None, "--notes", exists=True),
) -> None:
    """Print the offline model prompt and JSON schema for review."""
    details = (
        {"files": context(project, brief.read_text()), "environment": environment()}
        if project
        else None
    )
    typer.echo(prompt(brief, notes, target=target, context=details))


@app.command("validate-brief")
def validate_brief(
    as_json: bool = typer.Option(False, "--json"),
    brief: Path = typer.Option(..., "--brief", exists=True, readable=True),
    env: Path | None = typer.Option(None, "--env", exists=True, dir_okay=False),
    notes: Path | None = typer.Option(None, "--notes", exists=True, dir_okay=False),
    code: list[Path] = typer.Option([], "--code", exists=True),
) -> None:
    try:
        constants = scan_code([str(p) for p in code]) if code else None
        profile, _ = parse_brief(
            brief,
            notes=notes.read_text() if notes else None,
            env_path=str(env) if env else None,
            scanned_constants=constants,
        )
        strategy = resolve_strategy(profile)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from None
    info = {
        "profile": profile.model_dump(mode="json"),
        "resolved_constants": constants or {},
        "baseline_feasible": constraints_pass(
            profile, {p.name: p.initial() for p in profile.parameters}
        )
        if profile.parameters
        else None,
        "strategy": strategy.model_dump(exclude_none=True),
        "proposed_rules": plan(profile, strategy.backend),
    }
    if as_json:
        typer.echo(json.dumps(info))
    else:
        console.print(Pretty(info))


@app.command("inspect")
def inspect_project(
    project: Path | None = typer.Option(None, "--project", exists=True, file_okay=False),
    scope: str = typer.Option("", "--prompt"),
    cuda_root: Path | None = typer.Option(None, "--cuda-root"),
    versions: bool = typer.Option(
        False, "--versions", help="Run installed version tools and nvidia-smi outside the project."
    ),
) -> None:
    """Show local compiler paths, hardware, libraries and ranked source excerpts."""
    info = environment(cuda_root)
    if project:
        info["files"] = context(project, scope)
    if versions:
        info["versions"] = {}
        for name, path in info["tools"].items():
            if not path:
                continue
            args = (
                ["--query-gpu=name,driver_version,memory.total", "--format=csv"]
                if name == "nvidia-smi"
                else ["--version"]
            )
            try:
                run = subprocess.run(
                    [path, *args],
                    cwd="/",
                    capture_output=True,
                    text=True,
                    timeout=8,
                    env=_clean_env(),
                )
                info["versions"][name] = (run.stdout or run.stderr).strip()[:400]
            except (OSError, subprocess.SubprocessError) as exc:
                info["versions"][name] = str(exc)
    typer.echo(json.dumps(info, indent=2))


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in KEY_NAMES}


def _execute(directory: Path, script: str, *args: str) -> None:
    if not (directory / script).is_file() or not (directory / "config.yaml").is_file():
        raise typer.BadParameter(f"Expected a generated harness containing {script}")
    result = subprocess.run(
        [sys.executable, script, *args], cwd=directory, env=_clean_env(), check=False
    )
    if result.returncode:
        raise typer.Exit(1)


@app.command("build")
def build_target(
    directory: Path = typer.Argument(..., exists=True, file_okay=False),
    reviewed: bool = typer.Option(
        False, "--reviewed", help="I reviewed the model source and project build."
    ),
) -> None:
    """Build a generated target and record its baseline. Runs trusted project build scripts."""
    _execute(directory, "build.py", *(["--reviewed"] if reviewed else []))


@app.command("run")
def run_target(
    directory: Path = typer.Argument(..., exists=True, file_okay=False),
    budget: int | None = typer.Option(None, "--budget", min=1, max=10000),
    resume: bool = typer.Option(False, "--resume"),
    synthetic: bool = typer.Option(False, "--synthetic"),
) -> None:
    """Run a reviewed study. Defaults to real measurements."""
    args = ["--mode", "synthetic" if synthetic else "real"]
    if budget:
        args.extend(["--budget", str(budget)])
    if resume:
        args.append("--resume")
    _execute(directory, "run_study.py", *args)


@app.command("verify")
def verify_target(
    pairs: int = typer.Option(
        0, "--pairs", min=0, max=50, help="Run fresh alternating real pairs for generated targets."
    ),
    directory: Path = typer.Argument(..., exists=True, file_okay=False),
    synthetic: bool = typer.Option(False, "--synthetic"),
) -> None:
    """Summarize logs, optionally remeasure a scalar baseline and challenger."""
    extra = ["--pairs", str(pairs)] if pairs else []
    _execute(directory, "verify.py", "--mode", "synthetic" if synthetic else "real", *extra)


@app.command("report")
def report_target(
    directory: Path = typer.Argument(..., exists=True, file_okay=False),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Print the verified report or machine-readable results."""
    path = directory / ("results.json" if as_json else "VERIFICATION_REPORT.md")
    log = directory / "trials.jsonl"
    if not path.is_file() or not log.is_file() or log.stat().st_mtime_ns > path.stat().st_mtime_ns:
        raise typer.BadParameter("Report missing or stale. Run bayesmith verify first.")
    typer.echo(path.read_text(), nl=False)


@app.command("inspect-backends")
def inspect_backends() -> None:
    typer.echo(
        json.dumps(
            {k: inspect_backend(k) for k in ("optuna", "botorch", "sklearn", "smac3")}, indent=2
        )
    )


@app.command("check-harness")
def check_harness(directory: Path = typer.Argument(..., exists=True, file_okay=False)) -> None:
    if not (directory / "run_study.py").is_file():
        raise typer.BadParameter("not a generated harness directory")
    with tempfile.TemporaryDirectory(prefix="bayesmith-smoke-") as temporary:
        smoke_dir = Path(temporary) / "harness"
        shutil.copytree(
            directory,
            smoke_dir,
            ignore=shutil.ignore_patterns(
                "results.json",
                "build_cache",
                "study.db",
                "trials.jsonl",
                "VERIFICATION_REPORT.md",
                "__pycache__",
            ),
        )
        config_path = smoke_dir / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["budget_trials"] = min(5, config["budget_trials"])
        config["wall_time_seconds"] = min(config.get("wall_time_seconds", 60), 60)
        config["per_trial_timeout_seconds"] = min(config.get("per_trial_timeout_seconds", 10), 10)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        run = subprocess.run(
            [sys.executable, "run_study.py", "--mode", "synthetic"],
            cwd=smoke_dir,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if run.returncode:
            console.print(run.stderr[-2000:], style="red")
            raise typer.Exit(run.returncode)
        verify = subprocess.run(
            [sys.executable, "verify.py", "--mode", "synthetic"],
            cwd=smoke_dir,
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if verify.returncode:
            console.print(verify.stderr[-2000:], style="red")
            raise typer.Exit(verify.returncode)
        if (
            not (smoke_dir / "results.json").is_file()
            or not (smoke_dir / "VERIFICATION_REPORT.md").is_file()
        ):
            raise typer.BadParameter(
                "Verification did not produce results.json and VERIFICATION_REPORT.md"
            )
        console.print(run.stdout.strip())
        console.print(verify.stdout.strip())
        console.print("Synthetic harness smoke check passed.", style="green")


@rules_app.command("lint")
def rules_lint(as_json: bool = typer.Option(False, "--json")) -> None:
    try:
        catalog = lint_catalog()
    except (OSError, ValueError, yaml.YAMLError, KeyError) as exc:
        typer.echo(f"Catalog validation failed: {exc}", err=True)
        raise typer.Exit(1) from None
    counts = {
        "methods": len(catalog.methods),
        "rules": len(catalog.rules),
        "references": len(catalog.references),
    }
    if as_json:
        typer.echo(json.dumps(counts))
    else:
        typer.echo(
            "Catalog valid: {methods} methods, {rules} rules, {references} references.".format(
                **counts
            )
        )


@app.command("demo")
def demo(
    name: str = typer.Argument(..., help="Bundled real workload: sktime"),
    out: Path = typer.Option(Path("outputs/sktime-airline"), "--out"),
) -> None:
    """Run the bundled sktime forecast, including 12 proposals and a held-out year."""
    if name != "sktime":
        raise typer.BadParameter("The available demo is sktime.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise typer.BadParameter("Choose an empty output directory with --out.")
    if find_spec("sktime") is None or find_spec("optuna") is None:
        raise typer.BadParameter(
            "Install the demo dependencies with python -m pip install 'optuna==5.0.0' 'sktime==0.40.1'."
        )
    shell = shutil.which("bash")
    if not shell:
        raise typer.BadParameter("The sktime demo requires Bash on Linux or WSL.")
    script = _examples_root() / "sktime_airline" / "run.sh"
    result = subprocess.run(
        [shell, str(script), str(out.resolve())],
        env={**_clean_env(), "BAYESMITH_PYTHON": sys.executable},
        check=False,
    )
    if result.returncode:
        raise typer.Exit(1)
    typer.echo(f"Study and held-out scores saved in {out.resolve()}")


@example_app.command("list")
def example_list() -> None:
    root = _examples_root()
    console.print("\n".join(sorted(p.name for p in root.iterdir() if p.is_dir())))


@example_app.command("copy")
def example_copy(name: str, out: Path = typer.Option(Path("."), "--out")) -> None:
    root = _examples_root() / name
    if name in (".", "..") or Path(name).name != name or not root.is_dir():
        raise typer.BadParameter(f"unknown example {name}")
    dest = out / name
    if dest.exists():
        raise typer.BadParameter(f"destination already exists: {dest}")
    shutil.copytree(root, dest)
    console.print(dest)


def _examples_root() -> Path:
    repository_examples = Path(__file__).resolve().parents[2] / "examples"
    return (
        Path(__file__).parent / "examples"
        if (Path(__file__).parent / "examples").is_dir()
        else repository_examples
    )


@app.callback(invoke_without_command=True)
def main(version: bool = typer.Option(False, "--version", is_eager=True)) -> None:
    """Bayesmith v1. Generate a harness for an engineer to run."""
    if version:
        typer.echo(__version__)
        raise typer.Exit()


if __name__ == "__main__":
    app()
