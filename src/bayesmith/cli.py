"""Bayesmith command line interface."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.pretty import Pretty

from bayesmith import __version__
from bayesmith.backends.introspection import inspect_backend
from bayesmith.codegen.generator import generate
from bayesmith.ingest.brief_parser import parse_brief
from bayesmith.ingest.code_scanner import scan_code
from bayesmith.planner.language import characterize, prompt
from bayesmith.planner.rule_engine import lint_catalog, plan
from bayesmith.schemas.profile import constraints_pass

app = typer.Typer(help="Generate auditable Bayesian optimization harnesses.", no_args_is_help=True)
rules_app = typer.Typer(help="Inspect and lint the method catalog.")
example_app = typer.Typer(help="List or copy bundled examples.")
app.add_typer(rules_app, name="rules")
app.add_typer(example_app, name="example")
console = Console()


@app.command("generate")
def generate_command(
    brief: Path = typer.Option(..., "--brief", exists=True, readable=True),
    out: Path = typer.Option(..., "--out"),
    benchmark: Path | None = typer.Option(
        None,
        "--benchmark",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Copy a trusted Python benchmark taking a JSON parameter object as its first argument.",
    ),
    code: list[Path] = typer.Option([], "--code", exists=True),
    notes: Path | None = typer.Option(None, "--notes", exists=True, readable=True),
    env: Path | None = typer.Option(None, "--env", exists=True, readable=True),
    backend: str = typer.Option("auto", "--backend"),
    planner: str = typer.Option("rule-only", "--planner"),
    llm_json: Path | None = typer.Option(None, "--llm-json", exists=True, dir_okay=False),
    model: str | None = typer.Option(None, "--model"),
    endpoint: str | None = typer.Option(None, "--endpoint", help="Full chat completions URL"),
    research: bool = typer.Option(False, "--research"),
    local_only: bool = typer.Option(False, "--local-only"),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Prompt engineer to resolve open questions before generation.",
    ),
) -> None:
    """Generate PLAN.md, provenance, config, and a standalone harness."""
    if backend not in {"auto", "optuna", "botorch", "smac3"}:
        raise typer.BadParameter("choose auto, optuna, botorch, or smac3")
    if planner not in ("rule-only", "llm") or (
        planner == "rule-only" and (llm_json or model or endpoint)
    ):
        raise typer.BadParameter("choose --planner rule-only or --planner llm for model options")
    if llm_json and (model or endpoint):
        raise typer.BadParameter("Use either --llm-json or the API options.")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise typer.BadParameter("Choose an empty output directory.")
    if research:
        raise typer.BadParameter("online research is not available in v1")
    proposal = metadata = None
    try:
        if planner == "llm":
            proposal, metadata = characterize(brief, notes, llm_json, model, endpoint, local_only)
        profile, _ = parse_brief(
            brief,
            [str(p) for p in code],
            notes.read_text() if notes else None,
            str(env) if env else None,
            proposal,
        )
    except (ValueError, OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from None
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
        [str(brief), *map(str, code)]
        + ([str(notes)] if notes else [])
        + ([str(env)] if env else [])
    )
    if llm_json:
        inputs.append(str(llm_json))
    try:
        path = generate(
            profile, str(brief), str(out), backend, inputs, planner, metadata, benchmark
        )
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    console.print(f"Generated harness at {path}", style="green")
    console.print(
        f"Profile: {len(profile.parameters)} parameters; assumptions/open questions: {len(profile.assumptions_made) + len(profile.open_questions)}"
    )
    if not profile.parameters:
        typer.echo("Draft only. Provide parameters in YAML or use --planner llm.")


@app.command("prompt")
def export_prompt(
    brief: Path = typer.Option(..., "--brief", exists=True),
    notes: Path | None = typer.Option(None, "--notes", exists=True),
) -> None:
    """Print the offline model prompt and JSON schema for review."""
    typer.echo(prompt(brief, notes))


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
        "proposed_rules": plan(profile, "optuna"),
    }
    if as_json:
        typer.echo(json.dumps(info))
    else:
        console.print(Pretty(info))


@app.command("inspect-backends")
def inspect_backends() -> None:
    typer.echo(
        json.dumps({k: inspect_backend(k) for k in ("optuna", "botorch", "smac3")}, indent=2)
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
        env={**os.environ, "BAYESMITH_PYTHON": sys.executable},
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
