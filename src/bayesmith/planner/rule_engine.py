"""Data-driven Tier-1 planner backed by the checked-in rule and method catalogs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from bayesmith.schemas.profile import ProblemProfile

_CATALOG_ROOT = Path(__file__).resolve().parents[1] / "catalog"


def _load_catalog() -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Load methods, rules, and bibliography from YAML catalog files."""
    methods = yaml.safe_load((_CATALOG_ROOT / "methods.yaml").read_text(encoding="utf-8"))[
        "methods"
    ]
    rules = yaml.safe_load((_CATALOG_ROOT / "rules.yaml").read_text(encoding="utf-8"))["rules"]
    bibliography = yaml.safe_load(
        (_CATALOG_ROOT / "bibliography.yaml").read_text(encoding="utf-8")
    )["references"]
    return methods, rules, bibliography


def _load_capabilities(backend: str) -> dict[str, Any]:
    """Load backend capability YAML; return empty dict if file doesn't exist."""
    path = _CATALOG_ROOT.parent / "backends" / "capabilities" / f"{backend}.yaml"
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("capabilities"), dict):
            return dict(data["capabilities"])
    return {}


def _evaluate_predicate(
    when: str, profile: ProblemProfile, backend: str, caps: dict[str, Any]
) -> bool:
    """Evaluate a rule predicate string against the profile and backend context."""
    has_stepped = any(p.type == "stepped_integer" for p in profile.parameters)
    has_constraints = bool(profile.pre_eval_constraints)
    has_failures = bool(profile.failure_modes)
    numeric_dims = sum(
        1 for p in profile.parameters if p.type in {"continuous", "integer", "stepped_integer"}
    )
    noisy = (profile.noise_level_pct or 0) > 0
    supports_custom_kernel = caps.get("custom_kernel") is True

    smooth = profile.landscape == "smooth" and 0 < numeric_dims == len(profile.parameters) <= 10
    predicates: dict[str, bool] = {
        "always": True,
        "stepped_or_constraints": has_stepped or has_constraints,
        "prefer_tpe": backend == "optuna" and not smooth,
        "smooth_numeric": backend == "optuna" and smooth,
        "botorch_backend": backend == "botorch",
        "smac3_backend": backend == "smac3",
        "low_dimensional_numeric": numeric_dims <= 15 and backend == "botorch",
        "high_dimensional": backend == "botorch" and numeric_dims > 15,
        "failures_without_classifier": has_failures and not supports_custom_kernel,
        "failures_with_classifier": has_failures and supports_custom_kernel,
        "backend_supports_sobol": backend == "botorch" and bool(caps.get("ask_and_tell")),
        "noisy_with_custom_kernel": noisy and supports_custom_kernel,
        "multi_objective": len(profile.objectives) > 1,
        "categorical_dominated": sum(
            1 for p in profile.parameters if p.type in {"categorical", "ordinal"}
        )
        > numeric_dims,
    }
    return predicates.get(when, False)


def plan(profile: ProblemProfile, backend: str) -> list[dict[str, Any]]:
    """Evaluate all catalog rules against the profile and return fired rules with method metadata.

    This function is deterministic: given the same profile and backend, it
    always returns the same list in the same order (the order rules appear in
    rules.yaml).
    """
    methods, rules, _bibliography = _load_catalog()
    caps = _load_capabilities(backend)

    fired: list[dict[str, Any]] = []
    for rule in rules:
        if _evaluate_predicate(rule["when"], profile, backend, caps):
            method_id = rule["recommend_method_id"]
            method = methods.get(method_id, {})
            fired.append(
                {
                    "rule_id": rule["rule_id"],
                    "method": method_id,
                    "status": rule.get("status", method.get("status", "hypothesis")),
                    "citation_keys": rule.get("citation_keys", method.get("citation_keys", [])),
                    "rationale": rule.get("rationale", ""),
                }
            )
    return fired
