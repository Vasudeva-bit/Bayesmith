"""Subprocess evaluation contract for generated harnesses."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from contextlib import suppress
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
    standalone: bool = True,
) -> tuple[int, str, str, float]:
    """Execute command in the evaluator process group with optional CPU affinity and nice level."""
    cmd = list(command)
    if cpu_affinity:
        cmd = ["taskset", "-c", str(cpu_affinity), *cmd]

    start = time.monotonic()
    try:
        if nice and shutil.which("nice"):
            cmd = ["nice", "-n", str(nice), *cmd]
        process = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=standalone,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
            elapsed = time.monotonic() - start
            return process.returncode, stdout, stderr, elapsed
        except subprocess.TimeoutExpired:
            if standalone:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()  # The runner also cleans the evaluator session.

            process.wait()
            return -999, "", "Command timed out", time.monotonic() - start
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc), time.monotonic() - start


def main() -> int:
    parser = argparse.ArgumentParser(description="Subprocess evaluation runner.")
    parser.add_argument("--trial-json", required=True, help="Path to trial input JSON.")
    parser.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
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

    names = [obj["name"] for obj in cfg["profile"]["objectives"]]
    multi = len(names) == 2
    if trial.get("synthetic"):
        from synthetic_objective import evaluate

        st, obj, err = evaluate(trial["params"], trial.get("seed", 0), cfg.get("profile", {}))
        result.update(status=st, objective=obj, error_message=err)
        if multi and st == "OK" and obj is not None:
            result.update(
                objective=None, objectives={names[0]: obj, names[1]: (100 - obj) ** 2 / 100}
            )
        print(json.dumps(result, sort_keys=True))
        return 0

    ev = cfg.get("evaluator", {})
    mode = ev.get("mode", "command_only")
    deadline = time.monotonic() + float(cfg["per_trial_timeout_seconds"])
    if args.deadline is not None:
        deadline = min(deadline, args.deadline)
    nice = int(cfg.get("nice", 10))
    cpu_affinity = cfg.get("cpu_affinity")
    repeats = max(1, int(cfg.get("repeats", 1)))
    warmup = max(0, int(cfg.get("warmup", 0)))

    cwd = ev.get("cwd", ".")
    env = os.environ.copy()
    for key in (
        "BAYESMITH_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        env.pop(key, None)
    if cfg.get("integration", {}).get("target") == "openblas":
        env.pop("OPENBLAS_CORETYPE", None)
    env.update({str(k): str(v) for k, v in ev.get("runtime_env", {}).items()})
    params = trial["params"]
    for name, variable in ev.get("parameter_env", {}).items():
        env[variable] = str(params[name])
    jobs = str(cfg["max_build_jobs"])
    build_env = dict(env, CMAKE_BUILD_PARALLEL_LEVEL=jobs, MAKEFLAGS="-j" + jobs)

    def finish(status: str, error: str = "") -> int:
        result.update(status=status, error_message=error[-2000:])
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0

    def run(
        argv: list[str], artifact: Path | None = None, *, build: bool = False
    ) -> tuple[int, str, str, float]:
        replacements = {
            **params,
            "jobs": jobs,
            "python": sys.executable,
            "params_json": json.dumps(params, sort_keys=True, allow_nan=False),
        }
        if artifact:
            replacements["artifact"] = str(artifact)
        cmd = [re.sub(r"{(\w+)}", lambda m: str(replacements.get(m[1], m[0])), arg) for arg in argv]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return -999, "", "Trial deadline exceeded", 0.0
        return _run_single_command(
            cmd,
            cwd,
            build_env if build else env,
            remaining,
            nice,
            cpu_affinity,
            standalone=args.deadline is None,
        )

    artifact = None
    if mode == "build_per_trial":
        hashes = [
            hashlib.sha256((Path(cwd) / name).read_bytes()).hexdigest()
            for name in ev.get("build_inputs", [])
        ]
        key = _param_hash({"params": params, "evaluator": ev, "inputs": hashes, "jobs": jobs})
        folder = Path("build_cache").resolve() / key
        folder.parent.mkdir(parents=True, exist_ok=True)
        artifact = folder / "benchmark"
        if artifact.is_file():
            result["cache_hit"] = True
        else:
            temporary = folder.parent / f".building-{os.getpid()}"
            try:
                ret, _, err, elapsed = run(ev["build_command"], temporary, build=True)
                result["build_seconds"] = elapsed
                if ret or not temporary.is_file():
                    return finish(
                        "TIMEOUT" if ret == -999 else "BUILD_FAIL", err or "Missing build artifact"
                    )
                folder.mkdir(exist_ok=True)
                temporary.replace(artifact)
            finally:
                temporary.unlink(missing_ok=True)

    scores: list[float] = []
    vectors: dict[str, list[float]] = {n: [] for n in names}
    for i in range(warmup + repeats):
        ret, stdout, stderr, elapsed = run(ev["command"], artifact)
        result["benchmark_seconds"] += elapsed
        if ret:
            if ret == -999:
                status = "TIMEOUT"
            elif ret in (-signal.SIGSEGV, 128 + signal.SIGSEGV):
                status = "SEGFAULT"
            elif ret < 0 or ret in (132, 134, 135, 136):
                status = "CRASH"
            else:
                status = "RUNTIME_FAIL"
            return finish(status, stderr or f"Command exited with {ret}")
        try:
            line = stdout.strip().splitlines()[-1]
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                data = float(line)
            if isinstance(data, dict):
                status = data.get("status", "OK")
                if status != "OK":
                    if status not in (
                        "SEGFAULT",
                        "CRASH",
                        "RUNTIME_FAIL",
                        "TIMEOUT",
                        "BUILD_FAIL",
                        "CORRECTNESS_FAIL",
                    ):
                        status = "CORRECTNESS_FAIL"
                    return finish(
                        status, str(data.get("error_message", "benchmark rejected result"))
                    )
                metrics = data.get("metrics", {})
                if not isinstance(metrics, dict):
                    raise TypeError
                json.dumps(metrics, allow_nan=False)
                result["metrics"].update(metrics)
                if multi:
                    values = data.get("objectives")
                    if (
                        data.get("objective") is not None
                        or not isinstance(values, dict)
                        or set(values) != set(names)
                        or not all(
                            type(v) in (float, int) and math.isfinite(v) for v in values.values()
                        )
                    ):
                        raise ValueError
                    if i >= warmup:
                        for n in names:
                            vectors[n].append(float(values[n]))
                    continue
                data = data.get("objective")
            if multi:
                raise ValueError
            if type(data) not in (float, int) or not math.isfinite(data):
                raise ValueError
        except (TypeError, ValueError, IndexError, OverflowError):
            return finish(
                "CORRECTNESS_FAIL",
                f"Expected finite objectives for {names}"
                if multi
                else "Expected finite objective on last line",
            )
        if i >= warmup:
            scores.append(float(data))
    if multi:
        result["objectives"] = {name: statistics.median(vector) for name, vector in vectors.items()}
        result["objective_std"] = None
        return finish("OK")
    result["objective"] = statistics.median(scores)
    result["objective_std"] = statistics.stdev(scores) if len(scores) > 1 else 0.0
    return finish("OK")


if __name__ == "__main__":
    raise SystemExit(main())
