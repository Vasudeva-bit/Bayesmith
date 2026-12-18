"""Abstract base class and interface for Bayesmith optimization backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml

from bayesmith.schemas.backend_matrix import BackendMatrixEntry
from bayesmith.schemas.profile import ProblemProfile


def load_matrix(backend: str) -> dict[str, Any]:
    path = Path(__file__).parent / "capabilities" / f"{backend}.yaml"
    entry = BackendMatrixEntry.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if entry.backend != backend:
        raise ValueError(f"Backend mismatch in {path.name}")
    return entry.capabilities.model_dump()


class BackendAdapter(ABC):
    """Abstract base class for Bayesian optimization framework adapters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the backend (e.g. 'optuna', 'botorch', 'smac3')."""
        ...

    @property
    @abstractmethod
    def is_runnable(self) -> bool:
        """Whether this backend currently provides a runnable code generator adapter."""
        ...

    def load_capabilities(self) -> dict[str, Any]:
        """Load the versioned capability matrix for this backend."""
        return load_matrix(self.name)

    @abstractmethod
    def verify_readiness(self) -> dict[str, Any]:
        """Check whether the backend and its dependencies are installed and operational."""
        ...

    @abstractmethod
    def build_study_config(self, profile: ProblemProfile, seed: int = 2026) -> dict[str, Any]:
        """Generate backend-specific study configuration parameters."""
        ...
