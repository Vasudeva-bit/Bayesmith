"""Resumable Optuna ask/tell study; evaluator always runs out of process."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import optuna
import yaml
from expressions import safe_expression
from failures import impute_failure


def valid(params, constraints, environment):
    namespace = {**environment, **params}
    try:
        return all(safe_expression(c["expression"], namespace) for c in constraints)
    except ArithmeticError:
        return False


def suggest(trial, profile):
    params = {}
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


def invoke(params, trial_id, seed, synthetic, timeout_s):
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
            [sys.executable, "evaluator.py", "--trial-json", filename],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return {"status": "TIMEOUT", "error_message": "runner timeout"}
        if proc.returncode != 0:
            return {"status": "BUILD_FAIL", "error_message": err[-2000:]}
        return json.loads(out.strip().splitlines()[-1])
    finally:
        Path(filename).unlink(missing_ok=True)


def exploration_point(profile, constraints, environment, seen, seed):
    """Break a rejection streak with one bounded, seeded feasible draw."""
    rng = random.Random(seed)
    for _ in range(128):
        point = {}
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


def check_baseline(parameters, baseline):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--budget", type=int, help="Override total proposals including previous trials")
    ap.add_argument("--use-catalog-fallback", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    if args.budget is not None:
        cfg["budget_trials"] = args.budget
    profile = cfg["profile"]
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
        if (
            not ev.get("command")
            or not isinstance(ev["command"], list)
            or not all(isinstance(x, str) for x in ev["command"])
        ):
            raise SystemExit("Set evaluator.command to an argument list before real evaluation")
        if ev["mode"] not in ("build_per_trial", "command_only", "runtime_env_hook"):
            raise SystemExit("Unknown evaluator mode")
        if ev["mode"] == "build_per_trial" and (
            not isinstance(ev["build_command"], list)
            or not all(
                any("{artifact}" in arg for arg in ev[k]) for k in ("command", "build_command")
            )
        ):
            raise SystemExit("Both build_command and command must use {artifact}")
    baseline = cfg["baseline"]
    check_baseline(profile["parameters"], baseline)
    constraints = profile.get("pre_eval_constraints", [])
    env = cfg.get("constraint_environment", {})
    if not valid(baseline, constraints, env):
        raise SystemExit("Baseline violates a pre-evaluation constraint. Check config.yaml.")
    db, log = Path("study.db"), Path("trials.jsonl")
    if db.exists() != log.exists():
        raise SystemExit("Incomplete study files. Recover the matching database and log.")
    if db.exists() and not args.resume:
        raise SystemExit("Study exists. Use --resume or a fresh bundle.")
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    fallback = args.use_catalog_fallback or cfg.get("use_catalog_fallback")
    sampler_name = "TPESampler" if fallback else cfg["sampler"]
    identity = {k: v for k, v in cfg.items() if k != "budget_trials"}
    identity.update(mode=args.mode, sampler=sampler_name, optuna=optuna.__version__)
    modules = ["run_study.py", "expressions.py", "failures.py", "evaluator.py"]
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
    if any(r.get("study_hash") != fingerprint for r in rows):
        raise SystemExit("Study mode, inputs or configuration changed. Use a fresh bundle.")
    kwargs = {"seed": cfg["seed"] + len(rows), "n_startup_trials": cfg["n_startup_trials"]}
    if sampler_name == "GPSampler":
        try:
            import scipy  # noqa: F401
            import torch
        except ImportError:
            raise SystemExit("Install torch and scipy or use --use-catalog-fallback")
        torch.set_num_threads(1)
        sampler = optuna.samplers.GPSampler(**kwargs)
    elif sampler_name == "TPESampler":
        sampler = optuna.samplers.TPESampler(multivariate=True, **kwargs)
    else:
        raise SystemExit("Unknown sampler")
    direction = profile["objectives"][0]["direction"]
    study = optuna.create_study(
        direction=direction,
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
    if len(history) != len(rows) or any(
        trial.number != row.get("trial_id")
        or trial.params != row.get("params")
        or trial.value != row.get("imputed_objective", row.get("objective"))
        or not trial.state.is_finished()
        for trial, row in zip(history, rows)
    ):
        raise SystemExit(
            "Database and trial log disagree. Inspect interrupted study before continuing."
        )
    if len(rows) < cfg["budget_trials"]:
        # Do not leave an old winner available once the study changes.
        for stale in ("results.json", "VERIFICATION_REPORT.md"):
            Path(stale).unlink(missing_ok=True)
    if not rows:
        study.enqueue_trial(baseline)
    good = [r["objective"] for r in rows if r["status"] == "OK"]
    seen = {tuple(sorted(r["params"].items())) for r in rows}
    existing = len(rows)
    skipped = {"CONSTRAINT_VIOLATION", "DUPLICATE"}
    deadline = time.monotonic() + cfg["wall_time_seconds"]
    for number in range(existing, cfg["budget_trials"]):
        if time.monotonic() >= deadline:
            break
        source = "baseline" if number == 0 else sampler_name
        if rows and rows[-1]["status"] in skipped:
            point = exploration_point(profile, constraints, env, seen, cfg["seed"] + number)
            if point:
                study.enqueue_trial(point)
                source = "feasible_random"
            elif len(rows) >= 3 and all(row["status"] in skipped for row in rows[-3:]):
                print("No new feasible point found after bounded retries. Review the search space.")
                break
        trial = study.ask()
        params = suggest(trial, profile)
        if number == 0 and params != baseline:
            raise SystemExit("Baseline outside declared search space")
        key = tuple(sorted(params.items()))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record = {"status": "TIMEOUT", "error_message": "wall budget exhausted"}
        elif key in seen:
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
        seen.add(key)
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
        if record["status"] == "OK" and type(value) in (float, int) and math.isfinite(value):
            study.tell(trial, value)
            good.append(value)
        else:
            if record["status"] == "OK":
                record["status"] = "CORRECTNESS_FAIL"
            record.update(objective=None, imputed=False)
            if not good or record["status"] in skipped:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                penalty, _ = impute_failure(good, direction, cfg["imputation_margin_fraction"])
                study.tell(trial, penalty)
                record.update(imputed=True, imputed_objective=penalty)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        rows.append(record)
    print(f"Completed {len(rows) - existing} trials; records: {log}")
    print(f"{len(good)} valid of {len(rows)} total proposals.")
    if good:
        winner = (max if direction == "maximize" else min)(
            (r for r in rows if r["status"] == "OK"), key=lambda r: r["objective"]
        )
        label = profile["objectives"][0]["name"] if args.mode == "real" else "synthetic score"
        print(f"Best observed {label}: {winner['objective']:.6g} at {winner['params']}")
    if not good:
        raise SystemExit("No successful evaluations. Inspect trials.jsonl.")


if __name__ == "__main__":
    main()
