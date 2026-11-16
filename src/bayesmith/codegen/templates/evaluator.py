"""Subprocess evaluation contract for generated harnesses."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml


def _param_hash(params: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hash of compile-time parameter values."""
    encoded = json.dumps(params, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _run_single_command(
    command: list[str],
    cwd: str,
    env: dict[str, str],
    timeout_s: float,
    nice: int = 10,
    cpu_affinity: str | None = None,
) -> tuple[int, str, str, float]:
    """Execute command in isolated subprocess session with optional CPU affinity and nice level."""
    cmd = list(command)
    if cpu_affinity:
        cmd = ["taskset", "-c", str(cpu_affinity)] + cmd

    start = time.monotonic()
    try:
        if hasattr(os, "nice"):
            try:
                os.nice(nice)
            except OSError:
                pass
        process = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
            elapsed = time.monotonic() - start
            return process.returncode, stdout, stderr, elapsed
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            process.communicate()
            return -999, "", "Command timed out", time.monotonic() - start
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc), time.monotonic() - start


def main() -> int:
    parser = argparse.ArgumentParser(description="Subprocess evaluation runner.")
    parser.add_argument("--trial-json", required=True, help="Path to trial input JSON.")
    args = parser.parse_args()

    trial = json.loads(Path(args.trial_json).read_text(encoding="utf-8"))
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))

    result: dict[str, Any] = {
        "trial_id": trial["trial_id"],
        "params": trial["params"],
        "status": "OK",
        "objective": None,
        "objective_std": 0.0,
        "metrics": {},
        "build_seconds": 0.0,
        "benchmark_seconds": 0.0,
        "cache_hit": False,
        "error_message": "",
    }

    if trial.get("synthetic"):
        from synthetic_objective import evaluate

        st, obj, err = evaluate(trial["params"], trial.get("seed", 0), cfg.get("profile", {}))
        result.update(status=st, objective=obj, error_message=err)
        print(json.dumps(result, sort_keys=True))
        return 0

    ev = cfg.get("evaluator", {})
    mode = ev.get("mode", "command_only")
    timeout_s = float(cfg.get("per_trial_timeout_seconds", 3600))
    nice = int(cfg.get("nice", 10))
    cpu_affinity = cfg.get("cpu_affinity")
    repeats = max(1, int(cfg.get("repeats", 1)))
    warmup = max(0, int(cfg.get("warmup", 0)))

    # Set up environment variables
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in ev.get("runtime_env", {}).items()})
    for k, v in trial["params"].items():
        env[str(k)] = str(v)

    # If runtime_env_hook is configured, also set parameter_env mappings
    for param_name, env_var in ev.get("parameter_env", {}).items():
        if param_name in trial["params"]:
            env[str(env_var)] = str(trial["params"][param_name])

    # Optional build step (for build_per_trial mode)
    if mode == "build_per_trial":
        build_cmd = ev.get("build_command", [])
        if build_cmd:
            cache_dir = Path("build_cache") / _param_hash(trial["params"])
            if cache_dir.exists():
                result["cache_hit"] = True
            else:
                b_ret, _b_out, b_err, b_sec = _run_single_command(
                    build_cmd, ev.get("cwd", "."), env, timeout_s, nice, cpu_affinity
                )
                result["build_seconds"] = b_sec
                if b_ret != 0:
                    status = "TIMEOUT" if b_ret == -999 else "BUILD_FAIL"
                    result.update(status=status, error_message=b_err[-2000:])
                    print(json.dumps(result, sort_keys=True))
                    return 0
                cache_dir.mkdir(parents=True, exist_ok=True)

    # Benchmark execution
    benchmark_cmd = ev.get("command", [])
    if not benchmark_cmd:
        result.update(status="BUILD_FAIL", error_message="No evaluator.command configured in config.yaml")
        print(json.dumps(result, sort_keys=True))
        return 0

    # Warmup runs
    for _ in range(warmup):
        _run_single_command(benchmark_cmd, ev.get("cwd", "."), env, timeout_s, nice, cpu_affinity)

    # Repeat runs
    scores: list[float] = []
    total_bench_sec = 0.0
    for _ in range(repeats):
        ret, stdout, stderr, elapsed = _run_single_command(
            benchmark_cmd, ev.get("cwd", "."), env, timeout_s, nice, cpu_affinity
        )
        total_bench_sec += elapsed

        if ret == -999:
            result.update(status="TIMEOUT", error_message="per-trial timeout exceeded")
            print(json.dumps(result, sort_keys=True))
            return 0
        elif ret < 0:
            result.update(status="SEGFAULT", error_message=f"Process terminated by signal {-ret}")
            print(json.dumps(result, sort_keys=True))
            return 0
        elif ret != 0:
            result.update(status="BUILD_FAIL", error_message=stderr[-2000:])
            print(json.dumps(result, sort_keys=True))
            return 0

        # Parse output: JSON line or single number
        val: float | None = None
        for line in reversed(stdout.strip().splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if isinstance(data, dict):
                    if "status" in data:
                        result["status"] = data["status"]
                    if "metrics" in data:
                        result["metrics"].update(data["metrics"])
                    if "objective" in data and data["objective"] is not None:
                        val = float(data["objective"])
                        break
            except (json.JSONDecodeError, ValueError):
                try:
                    val = float(line)
                    break
                except ValueError:
                    continue

        if val is None:
            result.update(
                status="CORRECTNESS_FAIL",
                error_message="Evaluator command output must contain JSON or a float number",
            )
            print(json.dumps(result, sort_keys=True))
            return 0
        scores.append(val)

    result["benchmark_seconds"] = total_bench_sec
    if scores:
        scores.sort()
        # Robust statistic: median
        mid = len(scores) // 2
        median_score = scores[mid] if len(scores) % 2 != 0 else (scores[mid - 1] + scores[mid]) / 2.0
        result["objective"] = median_score
        if len(scores) > 1:
            mean = sum(scores) / len(scores)
            var = sum((s - mean) ** 2 for s in scores) / (len(scores) - 1)
            result["objective_std"] = math.sqrt(var)

    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
