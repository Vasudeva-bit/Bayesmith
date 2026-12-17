"""Resumable Optuna ask/tell study; evaluator always runs out of process."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--use-catalog-fallback", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("config.yaml").read_text())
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
    if not 0 <= cfg["imputation_margin_fraction"] <= 1 or not 1 <= cfg["max_build_jobs"] <= 4:
        raise SystemExit("Invalid imputation margin or build job limit")
    ev = cfg["evaluator"]
    if args.mode == "real":
        if not ev.get("command") or not isinstance(ev["command"], list):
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
    identity.update(mode=args.mode, sampler=sampler_name)
    if args.mode == "real":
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
    if len(study.trials) != len(rows):
        raise SystemExit(
            "Database and trial log disagree. Inspect interrupted study before continuing."
        )
    if not rows:
        study.enqueue_trial(baseline)
    good = [r["objective"] for r in rows if r["status"] == "OK"]
    existing = len(rows)
    deadline = time.monotonic() + cfg["wall_time_seconds"]
    for number in range(existing, cfg["budget_trials"]):
        if time.monotonic() >= deadline:
            break
        trial = study.ask()
        params = suggest(trial, profile)
        if number == 0 and params != baseline:
            raise SystemExit("Baseline outside declared search space")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            record = {"status": "TIMEOUT", "error_message": "wall budget exhausted"}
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
        record.update(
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
            if not good or record["status"] == "CONSTRAINT_VIOLATION":
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                penalty, _ = impute_failure(good, direction, cfg["imputation_margin_fraction"])
                study.tell(trial, penalty)
                record.update(imputed=True, imputed_objective=penalty)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        rows.append(record)
    print(f"Completed {len(rows) - existing} trials; records: {log}")
    if not good:
        raise SystemExit("No successful evaluations. Inspect trials.jsonl.")


if __name__ == "__main__":
    main()
