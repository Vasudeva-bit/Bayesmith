"""Abstract base class and interface for Bayesmith optimization backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import yaml

from bayesmith.schemas.profile import ProblemProfile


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
        caps_file = Path(__file__).parent / "capabilities" / f"{self.name}.yaml"
        if caps_file.is_file():
            data = yaml.safe_load(caps_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("capabilities"), dict):
                return dict(data["capabilities"])
        return {}

    @abstractmethod
    def verify_readiness(self) -> dict[str, Any]:
        """Check whether the backend and its dependencies are installed and operational."""
        ...

    @abstractmethod
    def build_study_config(self, profile: ProblemProfile, seed: int = 2026) -> dict[str, Any]:
        """Generate backend-specific study configuration parameters."""
        ...
