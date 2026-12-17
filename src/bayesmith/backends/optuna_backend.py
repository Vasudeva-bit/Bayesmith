"""Optuna backend adapter implementation."""

from __future__ import annotations

from typing import Any

from bayesmith.backends.base import BackendAdapter
from bayesmith.backends.introspection import inspect_backend
from bayesmith.planner.rule_engine import plan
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
        maximize = profile.objectives[0].direction == "maximize" if profile.objectives else True
        gp = any(r["method"] == "optuna_gp" for r in plan(profile, self.name))
        startup = min(10, len(profile.parameters) + 2, max(1, profile.budget_trials // 3))
        return {
            "sampler": "GPSampler" if gp else "TPESampler",
            "sampler_kwargs": {
                "seed": seed,
                "n_startup_trials": startup,
                **({} if gp else {"multivariate": True}),
            },
            "storage": "sqlite:///study.db",
            "study_name": "bayesmith",
            "direction": "maximize" if maximize else "minimize",
        }
