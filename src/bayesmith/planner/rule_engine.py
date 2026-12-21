"""Data-driven Tier-1 planner backed by the checked-in rule and method catalogs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from bayesmith.backends.base import load_matrix
from bayesmith.planner.strategy import resolve_strategy
from bayesmith.schemas.catalog import Catalog
from bayesmith.schemas.plan import PlanComponent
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


def predicates_for(profile: ProblemProfile, backend: str, caps: dict[str, Any]) -> dict[str, bool]:
    """Evaluate a rule predicate string against the profile and backend context."""
    has_stepped = any(p.type == "stepped_integer" for p in profile.parameters)
    has_constraints = bool(profile.pre_eval_constraints)
    has_failures = bool(profile.failure_modes)
    numeric_dims = sum(
        1 for p in profile.parameters if p.type in {"continuous", "integer", "stepped_integer"}
    )
    noisy = (profile.noise_level_pct or 0) > 0
    supports_custom_kernel = caps.get("custom_kernel") is True

    strategy = resolve_strategy(profile, backend)
    smooth = strategy.surrogate == "gp"
    bo = backend in ("botorch", "sklearn")
    predicates: dict[str, bool] = {
        "always": True,
        "stepped_or_constraints": has_stepped or has_constraints,
        "prefer_tpe": backend == "optuna" and not smooth,
        "smooth_numeric": backend == "optuna" and smooth,
        "sklearn_backend": backend == "sklearn",
        "botorch_backend": backend == "botorch",
        "smac3_backend": backend == "smac3",
        "low_dimensional_numeric": bo and strategy.kernel == "matern52",
        "matern32": bo and strategy.kernel == "matern32",
        "rbf": bo and strategy.kernel == "rbf",
        "qlogei": bo and strategy.acquisition == "qLogEI",
        "qlognei": bo and strategy.acquisition == "qLogNEI",
        "qlognehvi": bo and strategy.acquisition == "qLogNEHVI",
        "qnehvi": bo and strategy.acquisition == "qNEHVI",
        "high_dimensional": backend == "botorch" and numeric_dims > 15,
        "failures_without_classifier": has_failures
        and not supports_custom_kernel
        and len(profile.objectives) == 1,
        "failures_with_classifier": has_failures and supports_custom_kernel,
        "backend_supports_sobol": bo and bool(caps.get("ask_and_tell")),
        "noisy_with_custom_kernel": noisy and supports_custom_kernel,
        "multi_objective": len(profile.objectives) > 1,
        "categorical_dominated": sum(
            1 for p in profile.parameters if p.type in {"categorical", "ordinal"}
        )
        > numeric_dims,
    }
    return predicates


def lint_catalog() -> Catalog:
    methods, rules, refs = _load_catalog()
    catalog = Catalog.model_validate({"methods": methods, "rules": rules, "references": refs})
    for backend in ("optuna", "botorch", "sklearn", "smac3"):
        load_matrix(backend)
    predicates = predicates_for(ProblemProfile(problem="lint"), "optuna", {})
    for rule in catalog.rules:
        if rule.when not in predicates:
            raise ValueError(f"{rule.rule_id}: unknown predicate {rule.when}")
    return catalog


def plan(profile: ProblemProfile, backend: str) -> list[dict[str, Any]]:
    """Evaluate all catalog rules against the profile and return fired rules with method metadata.

    This function is deterministic: given the same profile and backend, it
    always returns the same list in the same order (the order rules appear in
    rules.yaml).
    """
    methods, rules, _bibliography = _load_catalog()
    predicates = predicates_for(profile, backend, load_matrix(backend))

    fired: list[dict[str, Any]] = []
    for rule in rules:
        if rule["when"] not in predicates:
            raise ValueError(f"Unknown predicate {rule['when']}")
        if predicates[rule["when"]]:
            method_id = rule["recommend_method_id"]
            method = methods.get(method_id, {})
            fired.append(
                PlanComponent.model_validate(
                    {
                        "slot": method["category"],
                        "rule_id": rule["rule_id"],
                        "method": method_id,
                        "status": rule.get("status", method.get("status", "hypothesis")),
                        "citation_keys": rule.get("citation_keys", method.get("citation_keys", [])),
                        "rationale": rule.get("rationale", ""),
                    }
                ).model_dump(exclude_unset=True)
            )
    return fired
