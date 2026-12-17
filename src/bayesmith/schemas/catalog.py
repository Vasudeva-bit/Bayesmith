"""Pydantic v2 schemas for catalog validation (methods, rules, bibliography)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


EvidenceStatus = Literal["established", "heuristic", "hypothesis"]
MethodCategory = Literal[
    "surrogate",
    "kernel",
    "acquisition",
    "initial_design",
    "crash_strategy",
    "constraint_strategy",
    "fidelity_strategy",
    "sampler",
]


class MethodBinding(StrictModel):
    callable: str
    kwargs: dict[str, Any] = Field(default_factory=dict)


class CatalogMethod(StrictModel):
    """Method and framework-specific argument mappings."""

    category: MethodCategory
    rule_ids: list[str]
    status: EvidenceStatus
    citation_keys: list[str] = Field(min_length=1)
    backend_bindings: dict[str, MethodBinding] = Field(default_factory=dict)


class CatalogRule(StrictModel):
    """A rule entry in the catalog."""

    rule_id: str
    when: str
    recommend_method_id: str
    rationale: str = Field(min_length=1)
    citation_keys: list[str] = Field(default_factory=list)
    status: EvidenceStatus


class BibliographyEntry(StrictModel):
    """A bibliography reference."""

    title: str
    url: str
    kind: Literal["primary", "internal-unverified", "unverified"] = "primary"


class Catalog(BaseModel):
    """Full catalog with cross-reference validation."""

    methods: dict[str, CatalogMethod]
    rules: list[CatalogRule]
    references: dict[str, BibliographyEntry]

    @model_validator(mode="after")
    def validate_cross_references(self) -> Catalog:
        errors: list[str] = []
        targets = {r.rule_id: r.recommend_method_id for r in self.rules}

        # Check methods reference valid rules and citations
        for method_id, method in self.methods.items():
            for key in method.citation_keys:
                if key not in self.references:
                    errors.append(f"{method_id}: unknown citation {key}")
            for rid in method.rule_ids:
                if rid not in targets:
                    errors.append(f"{method_id}: unknown rule ID {rid}")
                elif targets[rid] != method_id:
                    errors.append(f"{method_id}: {rid} recommends a different method")

        # Check rules reference valid methods and citations
        seen: set[str] = set()
        for rule in self.rules:
            if rule.rule_id in seen:
                errors.append(f"duplicate rule ID: {rule.rule_id}")
            seen.add(rule.rule_id)
            if rule.recommend_method_id not in self.methods:
                errors.append(f"{rule.rule_id}: dangling method {rule.recommend_method_id}")
            elif rule.rule_id not in self.methods[rule.recommend_method_id].rule_ids:
                errors.append(f"{rule.rule_id}: missing reverse reference from method")
            for key in rule.citation_keys:
                if key not in self.references:
                    errors.append(f"{rule.rule_id}: unknown citation {key}")

        if errors:
            raise ValueError(
                "Catalog cross-reference errors:\n" + "\n".join(f"  - {e}" for e in errors)
            )
        return self
