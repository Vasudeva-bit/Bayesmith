"""Evaluation contract schemas between study runner and subprocess evaluator."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TrialStatus = Literal[
    "OK",
    "BUILD_FAIL",
    "CRASH",
    "RUNTIME_FAIL",
    "SEGFAULT",
    "TIMEOUT",
    "CORRECTNESS_FAIL",
    "CONSTRAINT_VIOLATION",
    "DUPLICATE",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TrialInput(StrictModel):
    """Specification of an evaluation request delivered to evaluator.py via JSON."""

    trial_id: int
    params: dict[str, Any]
    seed: int = 0
    synthetic: bool = False
    is_baseline: bool = False
    fidelity: Any | None = None


class TrialResult(StrictModel):
    """Structured result returned by evaluator.py as single-line JSON."""

    trial_id: int
    params: dict[str, Any]
    status: TrialStatus
    objective: float | None = None
    objectives: dict[str, float] | None = None
    objective_std: float | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    build_seconds: float = 0.0
    benchmark_seconds: float = 0.0
    cache_hit: bool = False
    error_message: str = ""


class TrialRecord(TrialResult):
    """Persisted trial result with optimizer-only fields and study identity."""

    proposal_source: str
    mode: Literal["real", "synthetic"]
    study_hash: str
    direction: Literal["maximize", "minimize", "multi"]
    objective_names: list[str] | None = None
    directions: list[Literal["maximize", "minimize"]] | None = None
    sampler: str
    imputed: bool = False
    imputed_objective: float | None = None
