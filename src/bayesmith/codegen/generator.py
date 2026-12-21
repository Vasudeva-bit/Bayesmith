"""Render an auditable plan and standalone evaluator bundle."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from bayesmith import __version__
from bayesmith.backends.introspection import choose_backend, verify_component
from bayesmith.backends.optuna_backend import OptunaBackend, startup_count
from bayesmith.codegen.integration import attach
from bayesmith.planner.rule_engine import plan
from bayesmith.planner.strategy import resolve_strategy
from bayesmith.schemas.plan import DroppedSuggestion
from bayesmith.schemas.profile import ProblemProfile, build_constraint_namespace, constraints_pass


def _hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _input_files(inputs: list[str]) -> list[Path]:
    denied = {".git", "node_modules", "vendor", "build", "dist", ".venv"}
    files: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        candidates = path.rglob("*") if path.is_dir() else [path]
        for candidate in candidates:
            if (
                candidate.is_symlink()
                or not candidate.is_file()
                or any(part in denied for part in candidate.parts)
            ):
                continue
            try:
                if candidate.stat().st_size <= 1_000_000:
                    files.add(candidate.resolve())
            except OSError:
                continue
    return sorted(files)


def generate(
    profile: ProblemProfile,
    brief_path: str,
    out: str,
    backend: str = "auto",
    inputs: list[str] | None = None,
    planner: str = "rule-only",
    llm_metadata: dict[str, Any] | None = None,
    benchmark: Path | None = None,
    *,
    inline_text: str | None = None,
    integration: dict[str, Any] | None = None,
) -> Path:
    if benchmark:
        if benchmark.suffix != ".py" or not benchmark.is_file():
            raise ValueError("--benchmark requires a Python file")
        try:
            compile(benchmark.read_bytes(), str(benchmark), "exec")
        except SyntaxError as exc:
            raise ValueError(f"Invalid benchmark syntax on line {exc.lineno}") from None
    dest = Path(out).resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("output directory must be empty to protect existing studies")
    if any(Path(x).is_dir() and dest.is_relative_to(Path(x).resolve()) for x in inputs or []):
        raise ValueError("choose an output directory outside the scanned code")
    checks: dict[str, Any] = {}
    strategy = resolve_strategy(profile, backend)
    selected, introspection = choose_backend(strategy.backend)
    if selected in ("botorch", "sklearn"):
        study: dict[str, Any] = {
            "sampler": "BoTorch" if selected == "botorch" else "SklearnGP",
            "sampler_kwargs": {"n_startup_trials": startup_count(profile)},
            "directions": [o.direction for o in profile.objectives],
            "storage": "sqlite:///study.db",
        }
    else:
        study = OptunaBackend().build_study_config(profile)
    fired = plan(profile, selected)
    methods_catalog = yaml.safe_load(
        (Path(__file__).parents[1] / "catalog" / "methods.yaml").read_text(encoding="utf-8")
    ).get("methods", {})
    bibliography = yaml.safe_load(
        (Path(__file__).parents[1] / "catalog" / "bibliography.yaml").read_text(encoding="utf-8")
    )["references"]

    dropped_suggestions: list[dict[str, Any]] = []
    if selected == "optuna" and introspection[selected].get("installed"):
        for r in fired:
            method_id = r["method"]
            method_info = methods_catalog.get(method_id, {})
            bindings = method_info.get("backend_bindings", {}).get(selected, {})
            callable_path = bindings.get("callable")
            if callable_path and "." in callable_path:
                mod_name, func_name = callable_path.rsplit(".", 1)
                kwargs = bindings.get("kwargs", {})
                if method_info["category"] == "sampler":
                    kwargs = study["sampler_kwargs"]
                res = verify_component(
                    mod_name, func_name, kwargs, timeout=20 if method_id == "optuna_gp" else 5
                )
                checks[method_id] = res
                if not res.get("verified"):
                    if method_id != "optuna_gp":
                        raise ValueError(f"Cannot verify {method_id}: {res.get('error')}")
                    dropped_suggestions.append(
                        DroppedSuggestion(
                            slot="sampler",
                            proposed_method=method_id,
                            reason=res.get("error") or "GP verification failed",
                            fallback_method="tpe",
                        ).model_dump()
                    )
        if dropped_suggestions:
            fallback = profile.model_copy(
                update={"landscape": "mixed_combinatorial", "strategy": None}
            )
            strategy = resolve_strategy(fallback)
            study = OptunaBackend().build_study_config(fallback)
            fired = plan(fallback, selected)
            checks["tpe"] = verify_component(
                "optuna.samplers", "TPESampler", study["sampler_kwargs"]
            )
            if not checks["tpe"]["verified"]:
                raise ValueError("Cannot verify fallback TPE sampler")

    study["strategy"] = strategy.model_dump(exclude_none=True, exclude={"startup_trials"})
    if selected != "optuna":
        checks[selected] = {
            "imports_verified": introspection[selected]["installed"],
            "strategy": study["strategy"],
        }
    defaults = {p.name: p.initial() for p in profile.parameters}
    caveat = ""
    if not profile.parameters:
        caveat = "> Draft only. Supply tunable parameters before running."
    elif not constraints_pass(profile, defaults):
        caveat = "> Baseline violates a known constraint. Review the brief before running."
    dest.mkdir(parents=True, exist_ok=True)
    constraint_environment = build_constraint_namespace(profile, {})
    config: dict[str, Any] = {
        "profile": profile.model_dump(
            mode="json",
            exclude_none=True,
            exclude={
                "strategy": True,
                "budget_trials": True,
                "parameters": {"__all__": {"baseline"}},
            },
        ),
        "strategy": study["strategy"],
        "sampler": study["sampler"],
        "n_startup_trials": study["sampler_kwargs"]["n_startup_trials"],
        "backend": selected,
        "backend_version": introspection.get(selected, {}).get("version"),
        "use_catalog_fallback": False,
        "seed": 2026,
        "budget_trials": profile.budget_trials,
        "wall_time_seconds": 86400,
        "per_trial_timeout_seconds": 3600,
        "hard_caps": {
            "budget_trials": 10000,
            "wall_time_seconds": 604800,
            "per_trial_timeout_seconds": 86400,
        },
        "max_build_jobs": 4,
        "nice": 10,
        "cpu_affinity": None,
        "repeats": 3,
        "warmup": 1,
        "imputation_margin_fraction": 0.15,
        "evaluator": {
            "mode": "command_only",
            "command": [],
            "cwd": ".",
            "build_command": [],
            "build_inputs": [],
            "runtime_env": {},
            "parameter_env": {},
        },
        "baseline": defaults,
        "constraint_environment": constraint_environment,
    }
    if benchmark:
        shutil.copyfile(benchmark, dest / "benchmark.py")
        config.update(warmup=0, repeats=1)
        config["evaluator"].update(
            command=["{python}", "benchmark.py", "{params_json}"], build_inputs=["benchmark.py"]
        )
    for field in (
        "failure_modes",
        "workloads",
        "environment_scope",
        "engineer_notes",
        "assumptions_made",
        "open_questions",
        "fidelity_ladder",
    ):
        if not config["profile"][field]:
            del config["profile"][field]
    for param in config["profile"]["parameters"]:
        if not param["choices"]:
            del param["choices"]
    integration_note = attach(dest, config, integration) if integration else ""
    (dest / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    template_dir = Path(__file__).parent / "templates"
    for name in ("evaluator.py", "run_study.py", "verify.py", "synthetic_objective.py"):
        shutil.copyfile(template_dir / name, dest / name)
    if selected in ("botorch", "sklearn"):
        shutil.copyfile(template_dir / "gp_engine.py", dest / "gp_engine.py")
    shutil.copyfile(template_dir.parents[1] / "expressions.py", dest / "expressions.py")
    shutil.copyfile(template_dir.parents[1] / "planner" / "failures.py", dest / "failures.py")
    table = "\n".join(
        f"| {methods_catalog[r['method']]['category']} | {r['method']} | Tier 1 | {r['rule_id']}: {r['rationale']} | {'; '.join(r['citation_keys'])} | {r['status']} | {'TPE' if r['method'] == 'optuna_gp' else '—'} |"
        for r in fired
    )
    citation_keys = sorted({key for rule in fired for key in rule["citation_keys"]})
    citation_lines = []
    for key in citation_keys:
        entry = bibliography.get(key, {"title": key, "url": "", "kind": "unverified"})
        citation_lines.append(
            f"- `{key}`: [{entry['title']}]({entry['url']}) — {entry.get('kind', 'unverified')}"
        )
    citation_section = "\n".join(citation_lines)
    params = (
        "\n".join(
            f"| {p.name} | {p.type} | {p.bounds or p.choices} | {p.step or p.multiple_of or '—'} | {defaults[p.name]} | {p.source_ref or 'brief/profile'} | {p.provenance} |"
            for p in profile.parameters
        )
        or "| _none parsed_ | — | — | — | — | brief | user-stated |"
    )
    if integration and integration["target"] != "model":
        params = "| _Pending build probe_ | — | — | — | — | build_receipt.json | — |"
    assumptions = (
        "\n".join(f"- [ ] {x}" for x in profile.assumptions_made + profile.open_questions)
        or "- [ ] Confirm parameter ranges, baseline, and target validity oracle."
    )
    notes = "\n".join(f"- {line}" for line in profile.engineer_notes) or "- None supplied."
    missing = [
        key
        for key in ("optuna", "botorch", "sklearn")
        if key in introspection and not introspection[key].get("installed")
    ]
    warning = (
        f"> **Backend warning:** Install {', '.join(missing)} before running. See README.md."
        if missing
        else ""
    )
    multi = len(profile.objectives) == 2
    design = f"Surrogate **{strategy.surrogate}**, kernel **{strategy.kernel or 'not applicable'}**, acquisition **{strategy.acquisition}**."
    if selected in ("botorch", "sklearn"):
        design += " The GP ranks a bounded feasible Sobol pool at q=1. Optuna stores the trials. Failed trials are excluded from GP fitting."
        if multi:
            design += " Hypervolume uses a reference worse than the observed worst utility on each axis, recalculated after each evaluation."
    if not multi:
        design += " qNEHVI requires competing objectives and does not apply to a scalar score."
    else:
        design += (
            " Inspect the observed Pareto front. There is no single winner without a preference."
        )
    if strategy.rationale:
        design += "\n\nProposed rationale (review before running)\n\n" + strategy.rationale
    sources = (llm_metadata or {}).get("sources", [])
    if (llm_metadata or {}).get("research_requested"):
        design += f"\n\nGoogle Search was enabled. {len(sources)} grounding sources returned. See provenance.json. These are unverified context."
    failure_text = (
        "Failed trials are omitted from fitting."
        if multi or selected != "optuna"
        else "After a valid observation, failures receive a direction-aware penalty for training. Imputed values never become reported results."
    )
    benchmark_format = (
        "a JSON object with an `objectives` mapping containing both named finite numbers"
        if multi
        else "a finite number or JSON with `status` and `objective`"
    )
    extras = (
        " 'botorch>=0.16.1,<0.19'"
        if selected == "botorch"
        else " 'scikit-learn>=1.4,<2' 'scipy>=1.12'"
        if selected == "sklearn"
        else " scipy torch"
        if config["sampler"] == "GPSampler"
        else ""
    )
    dropped_warning = (
        "\n> **Component Verification Warning:** The following proposed components failed verification and were replaced with Tier-1 fallbacks:\n"
        + "\n".join(f"> - `{d['proposed_method']}`: {d['reason']}" for d in dropped_suggestions)
        + "\n"
        if dropped_suggestions
        else ""
    )
    constraint_list = (
        "\n".join(f"- `{c.expression}` — {c.rationale}" for c in profile.pre_eval_constraints)
        or "No analytical constraints supplied."
    )
    benchmark_note = integration_note or (
        "Review the copied benchmark.py before real runs. It receives one JSON parameter object per invocation. Defaults are one measurement and no warmup."
        if benchmark
        else "Configure a trusted evaluator command before real runs."
    )
    plan_md = f"""# Tuning plan: {profile.problem}

## Recommendation

Backend **{selected}**, sampler **{config["sampler"]}**. {design}

The startup target is {config["n_startup_trials"]} observations including the baseline. {"The budget allows startup only." if config["n_startup_trials"] == config["budget_trials"] else ""} This is a heuristic. It does not establish a minimum trial count or an optimal method.
{caveat}
The harness does not execute the target in the optimizer process.
{warning}
{dropped_warning}
## Profile

| Parameter | Type | Bounds/choices | Step | Baseline | Source | Provenance |
|---|---|---|---:|---:|---|---|
{params}

Landscape: `{profile.landscape}`. Objectives: {", ".join(f"{o.name} ({o.direction})" for o in profile.objectives)}. Requested workload aggregation (benchmark responsibility): `{profile.aggregation}`. Budget: {config["budget_trials"]} trials; per-trial timeout: {config["per_trial_timeout_seconds"]} s; wall-time cap: {config["wall_time_seconds"]} s.

## Constraints and failures

{constraint_list}

Pre-evaluation constraints are evaluated before the evaluator subprocess. Stepped integers are sampled on their declared lattice. Trial 0 must be feasible. Black-box failures are labeled and excluded from best-result reporting. {failure_text}

## Component audit

| Slot | Method | Tier | Rule / justification | Citation | Status | Fallback |
|---|---|---|---|---|---|---|
{table}

## Sources for selected rules

{citation_section}

No outside-catalog method is selected. The catalog remains unchanged at generation time. `--use-catalog-fallback` selects TPE.

## Hardware and validity scope

Hardware context: `{profile.hardware_context.model_dump_json(exclude_none=True)}`. L3 constraints, if any, must name the sharing domain. Aggregate multi-domain L3 is not used as a per-domain cache budget. Confirm cache topology on the target with `lscpu`/CPUID. Validity oracle: {profile.validity_oracle or "not specified; correctness comparison must be supplied before real runs"}. Environment scope: {", ".join(profile.environment_scope) or "not specified"}.

## Assumptions and open questions

{assumptions}

## Engineer notes

{notes}

## Safe execution settings

{benchmark_note}

The trial budget counts all proposals. Repeated and infeasible points skip evaluation. After a skip the runner tries a seeded random feasible point (up to 128 draws, a heuristic), recorded as `feasible_random`. The generated config caps the study at {config["hard_caps"]["budget_trials"]} trials, {config["hard_caps"]["wall_time_seconds"]} seconds, and {config["hard_caps"]["per_trial_timeout_seconds"]} seconds per trial. Builds default to at most {config["max_build_jobs"]} jobs and commands use `nice` {config["nice"]}. CPU pinning is optional and unset. Review `config.yaml` and the evaluator command before using `--mode real`. Builds should use an isolated source copy/worktree and a parameter-keyed cache; the generic command-only runner will not edit or build a host tree for you.
"""
    (dest / "PLAN.md").write_text(plan_md, encoding="utf-8")
    input_paths = inputs if inputs is not None else [brief_path]
    hashes = {str(path): _hash(path) for path in _input_files(input_paths)}
    if inline_text is not None:
        hashes["inline_prompt"] = hashlib.sha256(inline_text.encode()).hexdigest()
    if benchmark:
        hashes[str(benchmark.resolve())] = _hash(dest / "benchmark.py")
    libraries = {}
    for distribution in (
        "pydantic",
        "PyYAML",
        "typer",
        "rich",
        "numpy",
        "scipy",
        "torch",
        "httpx",
        "botorch",
        "gpytorch",
        "scikit-learn",
    ):
        try:
            libraries[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            libraries[distribution] = "not installed"
    provenance = {
        "bayesmith_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "core_library_versions": libraries,
        "hardware_context": profile.hardware_context.model_dump(exclude_none=True),
        "input_sha256": hashes,
        "backend_introspection": introspection,
        "selected_backend": selected,
        "fired_rules": fired,
        "dropped_suggestions": dropped_suggestions,
        "retrieved_sources": sources,
        "profile": profile.model_dump(mode="json"),
        "component_checks": checks,
        "study": study,
        "llm_call_metadata": llm_metadata,
        "planner": planner,
        "seed": config["seed"],
    }
    if integration:
        provenance["integration"] = integration
        provenance["profile"]["parameters"] = config["profile"]["parameters"]
        provenance["generated_source_sha256"] = {
            file: _hash(dest / file)
            for file in config["evaluator"]["build_inputs"]
            if (dest / file).is_file()
        }
        with (dest / "PLAN.md").open("a") as plan_file:
            plan_file.write("\n## Integration settings\n\n" + yaml.safe_dump(integration))
    (dest / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (dest / "README.md").write_text(
        f"""# Generated Bayesmith harness

Source `{"inline prompt" if inline_text is not None else Path(brief_path).name}` • {profile.problem}

Review [PLAN.md](PLAN.md) first. Confirm the baseline, bounds, constraints, objective direction
and assumptions in [config.yaml](config.yaml). Keep separate directories for synthetic and real studies.

```sh
python -m pip install 'optuna==5.0.0' PyYAML{extras}
python run_study.py --mode synthetic
python verify.py --mode synthetic
```

If you supplied `--benchmark`, review `benchmark.py` and install its dependencies. Otherwise set `evaluator.command` to an argument list in a trusted isolated
`evaluator.cwd`. Map parameters explicitly using `parameter_env` (parameter to environment name).
The benchmark must check correctness and print {benchmark_format}
on its last line. Aggregate workloads there. Commands run with your permissions.
For `build_per_trial`, set `build_command`, list source files in `build_inputs` and use
`{{artifact}}` as build output and benchmark executable. Use `{{P}}` etc. for arguments.
Update `runtime_env` or use a fresh bundle when toolchain or external dependencies change.

```sh
python run_study.py --mode real
python verify.py --mode real
```

Inspect `trials.jsonl`, Optuna storage in `study.db`, `results.json` and `VERIFICATION_REPORT.md`.
You can override the total proposal count with `--budget 40`. For more trials raise the top-level `budget_trials` within the cap, then run
`python run_study.py --mode real --resume` (use `synthetic` for a synthetic study).
Rerun verification. Resume preserves observations but can change the suggestion sequence.
After Ctrl+C or SIGTERM, inspect any benchmark side effects before using `--resume`.
The runner can retry a single unfinished evaluation with fully recorded parameters.
It stops if completed database trials and log entries disagree. Keep both files together.
The build, warmups and repeats share one per-trial deadline on Linux or WSL.
Confirm any real candidate independently on held-out workloads.
""",
        encoding="utf-8",
    )
    if integration:
        approval = " --reviewed" if integration["target"] == "model" else ""
        (dest / "README.md").write_text(f"""# {integration["target"]} experiment

{integration_note}

Inspect PLAN.md, config.yaml, build.py, {integration["source_file"]} and the target project.
Builds and benchmarks execute with your permissions. Use a fresh output directory.

    python -m pip install 'optuna==5.0.0' PyYAML{extras}
    python build.py{approval}
    cat build_receipt.json
    python run_study.py --mode real
    python verify.py --mode real
    cat VERIFICATION_REPORT.md

Use --resume with the runner to continue. Regenerate after code changes.
""")
    return dest
