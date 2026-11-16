"""Optuna backend adapter implementation."""

from __future__ import annotations

from typing import Any

from bayesmith.backends.base import BackendAdapter
from bayesmith.backends.introspection import inspect_backend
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
        return {
            "sampler": "TPESampler",
            "sampler_kwargs": {
                "seed": seed,
                "multivariate": True,
            },
            "storage": "sqlite:///study.db",
            "study_name": "bayesmith",
            "direction": "maximize" if maximize else "minimize",
        }
