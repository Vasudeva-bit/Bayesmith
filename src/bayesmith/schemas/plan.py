"""Schemas for tuning plan and component audit representation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PlanComponent(BaseModel):
    """Component selected or proposed for the tuning harness."""

    model_config = ConfigDict(extra="forbid")

    slot: str = "sampler"
    method: str
    tier: Literal["Tier 1", "Tier 2", "outside-catalog"] = "Tier 1"
    rule_id: str
    rationale: str
    citation_keys: list[str] = Field(default_factory=list)
    status: Literal["established", "heuristic", "hypothesis"]
    fallback: str | None = None
    doc_url: str | None = None
    verification_date: str | None = None


class DroppedSuggestion(BaseModel):
    """Component proposed but dropped due to failed introspection or compatibility."""

    model_config = ConfigDict(extra="forbid")

    slot: str
    proposed_method: str
    reason: str
    fallback_method: str
