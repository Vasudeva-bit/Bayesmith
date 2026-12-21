"""Isolated subprocess checks for backend availability and component verification."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
from typing import Any


def inspect_backend(name: str, timeout: float = 5.0) -> dict[str, Any]:
    """Inspect whether a backend package is installed, its version, and basic instantiation."""
    packages = {
        "optuna": "optuna",
        "botorch": "botorch",
        "smac3": "smac",
        "sklearn": "scikit-learn",
    }
    package = packages.get(name, name)
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False, "package": package, "version": None}

    script = (
        "import importlib, inspect, json\n"
        "m = importlib.import_module('optuna.samplers')\n"
        "c = getattr(m, 'TPESampler')\n"
        "s = c(seed=2026, multivariate=True)\n"
        "print(json.dumps({'callable': callable(c), 'instantiated': s is not None, "
        "'signature': str(inspect.signature(c))}))\n"
        if name == "optuna"
        else "from botorch.acquisition.logei import qLogExpectedImprovement, qLogNoisyExpectedImprovement; from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement; from botorch.acquisition.multi_objective.monte_carlo import qNoisyExpectedHypervolumeImprovement; from botorch.models import SingleTaskGP, ModelListGP"
        if name == "botorch"
        else "from sklearn.gaussian_process import GaussianProcessRegressor"
        if name == "sklearn"
        else "import importlib; importlib.import_module('smac')"
    )
    try:
        run = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "installed": run.returncode == 0,
            "package": package,
            "version": version,
            "returncode": run.returncode,
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip()[:1000],
        }
    except subprocess.TimeoutExpired:
        return {
            "installed": False,
            "package": package,
            "version": version,
            "introspection": "timeout",
        }


def verify_component(
    module_path: str,
    callable_name: str,
    kwargs: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Verify a component by importing its module, inspecting its callable, and verifying kwargs.

    Runs inside an isolated subprocess with a strict timeout to guarantee process isolation.
    """
    kwargs_json = json.dumps(kwargs or {})
    script = f"""
import importlib
import inspect
import json
import sys

module_name = {module_path!r}
callable_name = {callable_name!r}
expected_kwargs = json.loads({kwargs_json!r})

result = {{
    "verified": False,
    "callable_found": False,
    "kwargs_valid": False,
    "has_var_kwargs": False,
    "instantiated": False,
    "error": None,
}}

try:
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError:
        parent, _, cls = module_name.rpartition(".")
        if not parent or not cls[0].isupper():
            raise
        mod = getattr(importlib.import_module(parent), cls)
    if not hasattr(mod, callable_name):
        result["error"] = f"module '{{module_name}}' has no attribute '{{callable_name}}'"
        print(json.dumps(result))
        sys.exit(0)

    target = getattr(mod, callable_name)
    result["callable_found"] = callable(target)
    if not callable(target):
        result["error"] = f"'{{callable_name}}' is not callable"
        print(json.dumps(result))
        sys.exit(0)

    sig = inspect.signature(target)
    param_names = set(sig.parameters.keys())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    result["has_var_kwargs"] = has_var_kw

    invalid_kwargs = [k for k in expected_kwargs if k not in param_names and not has_var_kw]
    if invalid_kwargs:
        result["error"] = f"invalid kwargs for {{callable_name}}: {{invalid_kwargs}}"
        print(json.dumps(result))
        sys.exit(0)

    result["kwargs_valid"] = True

    if not inspect.isclass(target):
        result["verified"] = True
        print(json.dumps(result))
        sys.exit(0)
    try:
        # Filter kwargs to only those accepted or pass all if var_kwargs
        bound_kwargs = {{k: v for k, v in expected_kwargs.items() if k in param_names or has_var_kw}}
        # Optuna loads these lazily, after the first startup trials.
        if module_name == "optuna.samplers" and callable_name == "GPSampler":
            importlib.import_module("torch")
            importlib.import_module("scipy")
        instance = target(**bound_kwargs)
        result["instantiated"] = instance is not None
    except Exception as exc:
        result["instantiated"] = False
        result["error"] = str(exc)
        print(json.dumps(result))
        sys.exit(0)

    result["verified"] = True
except Exception as exc:
    result["error"] = str(exc)

print(json.dumps(result))
"""
    try:
        run = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if run.returncode == 0 and run.stdout.strip():
            try:
                data = json.loads(run.stdout.strip().splitlines()[-1])
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
        return {
            "verified": False,
            "callable_found": False,
            "kwargs_valid": False,
            "has_var_kwargs": False,
            "instantiated": False,
            "error": run.stderr.strip()[:1000] or "introspection process failed",
        }
    except subprocess.TimeoutExpired:
        return {
            "verified": False,
            "callable_found": False,
            "kwargs_valid": False,
            "has_var_kwargs": False,
            "instantiated": False,
            "error": "introspection timeout exceeded",
        }


def choose_backend(requested: str) -> tuple[str, dict[str, Any]]:
    """Optuna stores trials for both native and BoTorch-generated candidates."""
    results: dict[str, Any] = {"optuna": inspect_backend("optuna")}
    if requested in ("botorch", "sklearn"):
        results[requested] = inspect_backend(requested, timeout=20)
        return requested, results
    if requested not in ("auto", "optuna"):
        raise ValueError(f"{requested} is inspection-only. Choose optuna, botorch or sklearn.")
    return "optuna", results
