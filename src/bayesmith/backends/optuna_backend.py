"""Optuna backend adapter implementation."""

from __future__ import annotations

from typing import Any

from bayesmith.backends.base import BackendAdapter
from bayesmith.backends.introspection import inspect_backend
from bayesmith.planner.strategy import resolve_strategy
from bayesmith.schemas.profile import ProblemProfile


class OptunaBackend(BackendAdapter):
    """Adapter for Optuna hyperparameter optimization framework."""

    @property
    def name(self) -> str:
        return "optuna"

    @property
    def is_runnable(self) -> bool:
        return True

    def verify_readiness(self) -> dict[str, Any]:
        return inspect_backend("optuna")

    def build_study_config(self, profile: ProblemProfile, seed: int = 2026) -> dict[str, Any]:
        strategy = resolve_strategy(profile, "optuna")
        gp = strategy.surrogate == "gp"
        startup = startup_count(profile)
        return {
            "sampler": "GPSampler" if gp else "TPESampler",
            "sampler_kwargs": {
                "seed": seed,
                "n_startup_trials": startup,
                **({} if gp else {"multivariate": True}),
            },
            "storage": "sqlite:///study.db",
            "study_name": "bayesmith",
            "directions": [o.direction for o in profile.objectives],
        }


def startup_count(profile: ProblemProfile) -> int:
    if profile.strategy and profile.strategy.startup_trials:
        return profile.strategy.startup_trials
    return min(
        profile.budget_trials, 10, len(profile.parameters) + 2, max(3, profile.budget_trials // 3)
    )
