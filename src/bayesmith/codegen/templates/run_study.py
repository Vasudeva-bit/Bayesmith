"""Resumable Optuna ask/tell study; evaluator always runs out of process."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import optuna
import yaml

if TYPE_CHECKING:
    from bayesmith.expressions import safe_expression
    from bayesmith.planner.failures import impute_failure
else:
    from expressions import safe_expression
    from failures import impute_failure

Record = dict[str, Any]


def valid(params: Record, constraints: list[Record], environment: Record) -> bool:
    namespace = {**environment, **params}
    try:
        return all(safe_expression(c["expression"], namespace) for c in constraints)
    except (ArithmeticError, ValueError, TypeError):
        return False


def suggest(trial: optuna.Trial, profile: Record) -> Record:
    params: Record = {}
    for p in profile["parameters"]:
        name, kind = p["name"], p["type"]
        if kind in ("integer", "stepped_integer"):
            lo, hi = p["bounds"]
            step = int(p.get("step") or p.get("multiple_of") or 1)
            params[name] = trial.suggest_int(name, lo, hi - (hi - lo) % step, step=step)
        elif kind == "continuous":
            params[name] = trial.suggest_float(name, *p["bounds"], log=p.get("scale") == "log")
        elif kind == "boolean":
            params[name] = trial.suggest_categorical(name, [False, True])
        else:
            params[name] = trial.suggest_categorical(name, p["choices"])
    return params


def invoke(params: Record, trial_id: int, seed: int, synthetic: bool, timeout_s: float) -> Record:
    deadline = time.monotonic() + timeout_s
    data = {
        "trial_id": trial_id,
        "params": params,
        "seed": seed,
        "synthetic": synthetic,
        "is_baseline": trial_id == 0,
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        filename = f.name
    try:
        proc = subprocess.Popen(
            [sys.executable, "evaluator.py", "--trial-json", filename, "--deadline", str(deadline)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "error_message": "runner timeout"}
        finally:
            # The evaluator and its descendants share a private session. Also
            # reap workers left behind after a command exits or times out.
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            (Path("build_cache") / f".building-{proc.pid}").unlink(missing_ok=True)
        if proc.returncode != 0:
            return {"status": "RUNTIME_FAIL", "error_message": err[-2000:]}
        try:
            response = json.loads(out)
            if isinstance(response, dict) and "status" in response:
                return response
        except ValueError:
            pass
        return {"status": "RUNTIME_FAIL", "error_message": "Invalid evaluator response"}
    finally:
        Path(filename).unlink(missing_ok=True)


def exploration_point(
    profile: Record,
    constraints: list[Record],
    environment: Record,
    seen: set[tuple[tuple[str, Any], ...]],
    seed: int,
) -> Record | None:
    """Break a rejection streak with one bounded, seeded feasible draw."""
    rng = random.Random(seed)
    for _ in range(128):
        point: Record = {}
        value: Any
        for p in profile["parameters"]:
            kind = p["type"]
            if kind in ("integer", "stepped_integer"):
                lo, hi = p["bounds"]
                value = rng.randrange(lo, hi + 1, p.get("step") or p.get("multiple_of") or 1)
            elif kind == "continuous":
                lo, hi = p["bounds"]
                value = (
                    math.exp(rng.uniform(math.log(lo), math.log(hi)))
                    if p.get("scale") == "log"
                    else rng.uniform(lo, hi)
                )
            else:
                value = rng.choice([False, True] if kind == "boolean" else p["choices"])
            point[p["name"]] = value
        if tuple(sorted(point.items())) not in seen and valid(point, constraints, environment):
            return point
    return None


def check_baseline(parameters: list[Record], baseline: Record) -> None:
    if set(baseline) != {p["name"] for p in parameters}:
        raise SystemExit("Baseline must supply exactly the declared parameters")
    for p in parameters:
        value = baseline[p["name"]]
        kind = p["type"]
        if kind in ("integer", "stepped_integer", "continuous"):
            lo, hi = p["bounds"]
            ok = type(value) in (int, float) and lo <= value <= hi
            if kind != "continuous":
                step = p.get("step") or p.get("multiple_of") or 1
                ok = (
                    ok
                    and type(value) is int
                    and type(step) is int
                    and step > 0
                    and (value - lo) % step == 0
                )
        else:
            choices = [False, True] if kind == "boolean" else p["choices"]
            ok = any(type(value) is type(x) and x == value for x in choices)
        if not ok:
            raise SystemExit(f"Invalid baseline for {p['name']}")


def check_evaluator(ev: Record, baseline: Record) -> None:
    if not isinstance(ev.get("cwd"), str) or not Path(ev["cwd"]).is_dir():
        raise SystemExit("evaluator.cwd must be an existing directory")
    for name in ("runtime_env", "parameter_env"):
        mapping = ev.get(name, {})
        if not isinstance(mapping, dict) or not all(
            isinstance(k, str)
            and k
            and "=" not in k
            and "\0" not in k
            and isinstance(v, str)
            and "\0" not in v
            for k, v in mapping.items()
        ):
            raise SystemExit(f"evaluator.{name} must map strings to strings")
    for param, var in ev.get("parameter_env", {}).items():
        if param not in baseline or not var or "=" in var:
            raise SystemExit(f"Invalid evaluator.parameter_env mapping for {param}")
    inputs = ev.get("build_inputs", [])
    if not isinstance(inputs, list) or not all(isinstance(x, str) for x in inputs):
        raise SystemExit("evaluator.build_inputs must be a list of paths")


def vector(row: Record, names: list[str]) -> list[float] | None:
    values = row.get("objectives")
    if (
        not isinstance(values, dict)
        or set(values) != set(names)
        or not all(type(v) in (float, int) and math.isfinite(v) for v in values.values())
    ):
        return None
    return [values[n] for n in names]


def matches_trial(trial: optuna.trial.FrozenTrial, row: Record, names: list[str]) -> bool:
    """Compare the stored optimizer value against the correct log field."""
    if trial.number != row.get("trial_id") or trial.params != row.get("params"):
        return False
    observed = row.get("objective")
    penalty = row.get("imputed_objective")
    imputed = row.get("imputed", False)
    if not isinstance(row.get("status"), str) or type(imputed) is not bool:
        return False
    if len(names) > 1:
        if imputed or penalty is not None or observed is not None:
            return False
        if row["status"] == "OK":
            return trial.state == optuna.trial.TrialState.COMPLETE and trial.values == vector(
                row, names
            )
        return trial.state == optuna.trial.TrialState.FAIL and row.get("objectives") is None
    if row["status"] == "OK":
        if imputed or penalty is not None:
            return False
        value = observed
    elif observed is not None:
        return False
    elif imputed:
        value = penalty
    else:
        return penalty is None and trial.state == optuna.trial.TrialState.FAIL
    return (
        trial.state == optuna.trial.TrialState.COMPLETE
        and type(value) in (float, int)
        and trial.value == value
    )


def main() -> None:
    if os.name != "posix":
        raise SystemExit("The study runner requires POSIX process groups (Linux or WSL).")
    import fcntl

    with Path("config.yaml").open("rb") as config:
        try:
            fcntl.flock(config, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another study is already running in this bundle.") from None
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            run_study(yaml.safe_load(config))
        except KeyboardInterrupt:
            raise SystemExit(
                "Study interrupted. Use --resume to retry the pending trial."
            ) from None


def run_study(cfg: Record) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--budget", type=int, help="Override total proposals including previous trials")
    ap.add_argument("--use-catalog-fallback", action="store_true")
    args = ap.parse_args()
    if args.budget is not None:
        cfg["budget_trials"] = args.budget
    profile = cfg["profile"]
    if cfg.get("integration") and args.mode == "real":
        if TYPE_CHECKING:
            from bayesmith.codegen.templates.build import check_build
        else:
            from build import check_build
        check_build(cfg)
    if not profile["parameters"]:
        raise SystemExit("Draft only. Specify tuning parameters and regenerate.")
    for key, limit in {
        "budget_trials": 10000,
        "wall_time_seconds": 604800,
        "per_trial_timeout_seconds": 86400,
    }.items():
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= min(limit, cfg["hard_caps"][key]):
            raise SystemExit(f"{key} must be a positive integer within the generated hard cap")
    if not 0 <= cfg["imputation_margin_fraction"] <= 1:
        raise SystemExit("Invalid imputation margin")
    for key, low, high in (
        ("n_startup_trials", 1, 10000),
        ("repeats", 1, 10000),
        ("warmup", 0, 10000),
        ("nice", 0, 19),
        ("max_build_jobs", 1, 4),
    ):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise SystemExit(f"Invalid {key}, expected an integer in [{low}, {high}]")
    ev = cfg["evaluator"]
    if args.mode == "real":
        check_evaluator(ev, cfg["baseline"])
        if (
            not ev.get("command")
            or not isinstance(ev["command"], list)
            or not all(isinstance(x, str) for x in ev["command"])
        ):
            raise SystemExit("Set evaluator.command to an argument list before real evaluation")
        if ev["mode"] not in ("build_per_trial", "command_only", "runtime_env_hook"):
            raise SystemExit("Unknown evaluator mode")
        if ev["mode"] == "build_per_trial" and (
            not isinstance(ev.get("build_command"), list)
            or not all(isinstance(arg, str) for arg in ev["build_command"])
            or not all(
                any("{artifact}" in arg for arg in ev[k]) for k in ("command", "build_command")
            )
        ):
            raise SystemExit("Both build_command and command must use {artifact}")
    baseline = cfg["baseline"]
    check_baseline(profile["parameters"], baseline)
    constraints = profile.get("pre_eval_constraints", [])
    env = dict(cfg.get("constraint_environment", {}))
    for k, v in list(env.items()):
        if not isinstance(k, str):
            raise SystemExit("Constraint environment names must be strings")
        if k.lower() == "l3_aggregate_bytes":
            raise SystemExit("Use per-domain L3, not aggregate L3 in constraints.")
        if k.upper() in env and env[k.upper()] != v:
            raise SystemExit(f"Conflicting constraint environment values for {k}")
        env[k.upper()] = v
    for c in constraints:
        try:
            safe_expression(c["expression"], {**env, **baseline})
        except (TypeError, ValueError, ArithmeticError, SyntaxError) as exc:
            raise SystemExit(f"Invalid constraint {c['name']}: {exc}") from None
    if not valid(baseline, constraints, env):
        raise SystemExit("Baseline violates a pre-evaluation constraint. Check config.yaml.")
    db, log = Path("study.db"), Path("trials.jsonl")
    if log.exists() and not db.exists():
        raise SystemExit("Incomplete study files. Recover the matching database and log.")
    if db.exists() and not args.resume:
        raise SystemExit("Study exists. Use --resume or a fresh bundle.")
    try:
        rows: list[Record] = (
            [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        )
    except ValueError:
        raise SystemExit(
            "Corrupt trials.jsonl. Restore the matching log before resuming."
        ) from None
    fallback = args.use_catalog_fallback or cfg.get("use_catalog_fallback")
    sampler_name = "TPESampler" if fallback else cfg["sampler"]
    identity = {k: v for k, v in cfg.items() if k != "budget_trials"}
    identity.update(mode=args.mode, sampler=sampler_name, optuna=optuna.__version__)
    modules = ["run_study.py", "expressions.py", "failures.py", "evaluator.py"]
    bo = sampler_name in ("BoTorch", "SklearnGP")
    design = cfg.get("strategy", {})
    if not fallback:
        backend = {"SklearnGP": "sklearn", "BoTorch": "botorch"}.get(sampler_name, "optuna")
        if backend != cfg["backend"] or design.get("backend") != backend:
            raise SystemExit("Backend, sampler and strategy disagree. Regenerate the study.")
        if bo:
            multi_gp = len(profile["objectives"]) == 2
            allowed = {"qNEHVI", "qLogNEHVI"} if multi_gp else {"qLogEI", "qLogNEI"}
            if backend == "sklearn":
                allowed = set() if multi_gp else {"UCB"}
            if (
                design.get("acquisition") not in allowed
                or design.get("surrogate") != "gp"
                or design.get("kernel") not in ("rbf", "matern32", "matern52")
                or not 1 <= len(profile["parameters"]) <= 15
                or any(
                    p["type"] not in ("integer", "stepped_integer", "continuous")
                    for p in profile["parameters"]
                )
            ):
                raise SystemExit("Incompatible GP strategy or search space. Regenerate the study.")
        elif sampler_name == "GPSampler" and (
            design.get("kernel") != "matern52"
            or design.get("acquisition") != "logEI"
            or design.get("surrogate") != "gp"
        ):
            raise SystemExit("Incompatible Optuna GP strategy.")
        elif sampler_name == "TPESampler" and (
            design.get("kernel")
            or design.get("acquisition") != "tpe"
            or design.get("surrogate") != "tpe"
        ):
            raise SystemExit("Incompatible TPE strategy.")
    if bo:
        try:
            if TYPE_CHECKING:
                from bayesmith.codegen.templates.gp_engine import propose
            else:
                from gp_engine import propose
            packages = (
                ("botorch", "torch", "gpytorch", "scipy")
                if sampler_name == "BoTorch"
                else ("scikit-learn", "scipy")
            )
            identity["gp_versions"] = {k: importlib.metadata.version(k) for k in packages}
        except (ImportError, importlib.metadata.PackageNotFoundError):
            raise SystemExit(
                "Install the GP dependencies in README.md or pass --use-catalog-fallback for TPE."
            ) from None
        modules.append("gp_engine.py")
    if args.mode == "synthetic":
        modules.append("synthetic_objective.py")
    identity["runner_hashes"] = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in modules
    }
    if args.mode == "real":
        for name in ev.get("build_inputs", []):
            if not (Path(ev["cwd"]) / name).is_file():
                raise SystemExit(f"Missing evaluator input: {name}")
        identity["build_hashes"] = [
            hashlib.sha256((Path(ev["cwd"]) / name).read_bytes()).hexdigest()
            for name in ev.get("build_inputs", [])
        ]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if any(not isinstance(row, dict) for row in rows):
        raise SystemExit("Corrupt trials.jsonl. Expected a JSON object per line.")
    if any(r.get("study_hash") != fingerprint for r in rows):
        raise SystemExit("Study mode, inputs or configuration changed. Use a fresh bundle.")
    sampler: optuna.samplers.BaseSampler
    kwargs: Record = {"seed": cfg["seed"] + len(rows), "n_startup_trials": cfg["n_startup_trials"]}
    if bo:
        # Every trial is fixed with enqueue_trial. Optuna manages storage and retries.
        sampler = optuna.samplers.RandomSampler(seed=cfg["seed"])
    elif sampler_name == "GPSampler":
        try:
            import scipy  # noqa: F401
            import torch
        except ImportError:
            raise SystemExit("Install torch and scipy or use --use-catalog-fallback") from None
        torch.set_num_threads(1)
        sampler = optuna.samplers.GPSampler(**kwargs)
    elif sampler_name == "TPESampler":
        sampler = optuna.samplers.TPESampler(multivariate=True, **kwargs)
    else:
        raise SystemExit("Unknown sampler")
    names = [o["name"] for o in profile["objectives"]]
    directions = [o["direction"] for o in profile["objectives"]]
    multi = len(names) > 1
    direction = "multi" if multi else directions[0]
    if (
        len(names) not in (1, 2)
        or len(set(names)) != len(names)
        or (multi and sampler_name == "GPSampler")
    ):
        raise SystemExit("Invalid objective configuration")
    study = optuna.create_study(
        directions=directions,
        sampler=sampler,
        storage="sqlite:///study.db",
        study_name="bayesmith",
        load_if_exists=args.resume,
    )
    history = study.get_trials(deepcopy=False)
    if not history and not rows and not study.user_attrs:
        study.set_user_attr("fingerprint", fingerprint)
    if study.user_attrs.get("fingerprint") != fingerprint:
        raise SystemExit("Database belongs to another study configuration")
    # Only retry a single trailing unfinished trial after validating the entire
    # persisted prefix. Never silently discard a completed or mismatched row.
    pending = None
    if len(history) == len(rows) + 1 and history[-1].state in (
        optuna.trial.TrialState.WAITING,
        optuna.trial.TrialState.RUNNING,
    ):
        pending = history[-1]
        history = history[:-1]
    if len(history) != len(rows) or any(
        not matches_trial(trial, row, names)
        or row.get("mode") != args.mode
        or row.get("direction") != direction
        or row.get("sampler") != sampler_name
        or (multi and (row.get("objective_names") != names or row.get("directions") != directions))
        for trial, row in zip(history, rows, strict=True)
    ):
        raise SystemExit(
            "Database and trial log disagree. Inspect interrupted study before continuing."
        )
    if pending is not None and len(rows) >= cfg["budget_trials"]:
        raise SystemExit("Increase --budget to include the interrupted trial before resuming.")
    if len(rows) < cfg["budget_trials"]:
        # Do not leave an old winner available once the study changes.
        for stale in ("results.json", "VERIFICATION_REPORT.md"):
            Path(stale).unlink(missing_ok=True)
    if not rows and pending is None:
        study.enqueue_trial(baseline)
    good = [r["objective"] for r in rows if r["status"] == "OK" and not multi]
    seen = {tuple(sorted(r["params"].items())) for r in rows}
    existing = len(rows)
    skipped = {"CONSTRAINT_VIOLATION", "DUPLICATE"}
    deadline = time.monotonic() + cfg["wall_time_seconds"]
    for number in range(existing, cfg["budget_trials"]):
        if time.monotonic() >= deadline:
            break
        source = "baseline" if number == 0 else sampler_name
        if bo and pending is None and rows:
            try:
                candidate, source = propose(cfg, rows, lambda x: valid(x, constraints, env))
            except (RuntimeError, ValueError, KeyError, ImportError) as exc:
                raise SystemExit(
                    f"GP proposal failed: {exc}. Review the strategy or start a fresh TPE study."
                ) from None
            if candidate is None:
                print("No new feasible point in the bounded Sobol pool.")
                break
            if time.monotonic() >= deadline:
                break
            study.enqueue_trial(candidate)
        elif pending is None and rows and rows[-1]["status"] in skipped:
            point = exploration_point(profile, constraints, env, seen, cfg["seed"] + number)
            if point:
                study.enqueue_trial(point)
                source = "feasible_random"
            elif len(rows) >= 3 and all(row["status"] in skipped for row in rows[-3:]):
                print("No new feasible point found after bounded retries. Review the search space.")
                break
        if pending is not None and pending.state == optuna.trial.TrialState.RUNNING:
            params = pending.params
            check_baseline(profile["parameters"], params)
            source = "retry"
        else:
            params = suggest(study.ask(), profile)
        pending = None
        if number == 0 and params != baseline:
            raise SystemExit("Baseline outside declared search space")
        point_key = tuple(sorted(params.items()))
        record: Record
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record = {"status": "TIMEOUT", "error_message": "wall budget exhausted"}
        elif point_key in seen:
            record = {"status": "DUPLICATE"}
        elif not valid(params, constraints, env):
            record = {"status": "CONSTRAINT_VIOLATION"}
        else:
            record = invoke(
                params,
                number,
                cfg["seed"] + number,
                args.mode == "synthetic",
                min(cfg["per_trial_timeout_seconds"], remaining),
            )
        seen.add(point_key)
        record.update(
            proposal_source=source,
            params=params,
            trial_id=number,
            mode=args.mode,
            study_hash=fingerprint,
            direction=direction,
            sampler=sampler_name,
        )
        value = record.get("objective")
        if multi:
            record["objective_names"] = names
            record["directions"] = directions
            values = vector(record, names)
            if record["status"] == "OK" and values is not None and value is None:
                study.tell(number, values)
            else:
                if record["status"] == "OK":
                    record["status"] = "CORRECTNESS_FAIL"
                record.update(objective=None, objectives=None, imputed=False)
                study.tell(number, state=optuna.trial.TrialState.FAIL)
        elif (
            record["status"] == "OK"
            and isinstance(value, (float, int))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            study.tell(number, value)
            good.append(value)
        else:
            if record["status"] == "OK":
                record["status"] = "CORRECTNESS_FAIL"
            record.update(objective=None, imputed=False)
            if bo or not good or record["status"] in skipped:
                study.tell(number, state=optuna.trial.TrialState.FAIL)
            else:
                penalty, _ = impute_failure(
                    good,
                    "maximize" if direction == "maximize" else "minimize",
                    cfg["imputation_margin_fraction"],
                )
                study.tell(number, penalty)
                record.update(imputed=True, imputed_objective=penalty)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        rows.append(record)
    print(f"Completed {len(rows) - existing} trials; records: {log}")
    count = sum(row["status"] == "OK" for row in rows)
    print(f"{count} valid of {len(rows)} total proposals.")
    if multi and count:
        print("Run verify.py for the observed Pareto front.")
    if good:
        winner = (max if direction == "maximize" else min)(
            (r for r in rows if r["status"] == "OK"), key=lambda r: r["objective"]
        )
        label = profile["objectives"][0]["name"] if args.mode == "real" else "synthetic score"
        print(f"Best observed {label}: {winner['objective']:.6g} at {winner['params']}")
    if not count:
        raise SystemExit("No successful evaluations. Inspect trials.jsonl.")


if __name__ == "__main__":
    main()
