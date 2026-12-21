"""Versioned problem profile and safe constraint evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bayesmith.expressions import safe_expression


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Parameter(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    type: Literal[
        "continuous", "integer", "stepped_integer", "categorical", "ordinal", "boolean"
    ] = "integer"
    bounds: list[float | int] | None = None
    choices: list[str | int | float | bool] = Field(default_factory=list)
    step: float | int | None = None
    multiple_of: float | int | None = None
    scale: Literal["linear", "log"] = "linear"
    baseline: str | int | float | bool | None = None
    condition: str | None = None
    source_ref: str | None = None
    provenance: Literal["user-stated", "read-from-code", "LLM-assumed"] = "user-stated"

    @model_validator(mode="after")
    def valid_range(self) -> Parameter:
        if self.bounds is not None and (len(self.bounds) != 2 or self.bounds[0] > self.bounds[1]):
            raise ValueError("bounds must be [low, high]")
        if self.type in {"integer", "stepped_integer", "continuous"} and self.bounds is None:
            raise ValueError(f"{self.type} parameter requires bounds")
        if self.type == "stepped_integer" and not (self.step or self.multiple_of):
            raise ValueError("stepped_integer requires step or multiple_of")
        if self.type in {"categorical", "ordinal"} and not self.choices:
            raise ValueError(f"{self.type} parameter requires choices")
        if self.type in ("categorical", "ordinal", "boolean") and self.bounds:
            raise ValueError("bounds are only valid for numeric parameters")
        if self.name.lower() == "l3_aggregate_bytes" or self.name in (
            "artifact",
            "jobs",
            "python",
            "params_json",
        ):
            raise ValueError("reserved command placeholder name")
        if self.condition:
            raise ValueError("conditional parameters are unsupported in v1")
        if self.scale == "log" and (
            self.type != "continuous" or not self.bounds or self.bounds[0] <= 0
        ):
            raise ValueError("log scale requires positive continuous bounds")
        if self.step is not None or self.multiple_of is not None:
            if self.type not in ("integer", "stepped_integer") or (
                self.step is not None and self.multiple_of is not None
            ):
                raise ValueError("use only one integer step or multiple_of")
            stride = self.step if self.step is not None else self.multiple_of
            if type(stride) is not int or stride < 1:
                raise ValueError("step must be a positive integer")
            if self.multiple_of and self.bounds and self.bounds[0] % stride:
                raise ValueError("lower bound must align to multiple_of")
        if self.type in ("integer", "stepped_integer", "continuous"):
            assert self.bounds
            lo, hi = self.bounds
            if self.type != "continuous" and any(type(x) is not int for x in self.bounds):
                raise ValueError("integer bounds required")
            if self.baseline is not None:
                if (
                    not isinstance(self.baseline, (float, int))
                    or isinstance(self.baseline, bool)
                    or not lo <= self.baseline <= hi
                ):
                    raise ValueError("baseline outside bounds")
                if self.type != "continuous" and (
                    type(self.baseline) is not int
                    or (self.baseline - lo) % (self.step or self.multiple_of or 1)
                ):
                    raise ValueError("baseline must be on the integer lattice")
        else:
            choices = [False, True] if self.type == "boolean" else self.choices
            if any(type(x) not in (str, int, float, bool) for x in choices) or len(
                set(choices)
            ) != len(choices):
                raise ValueError("choices must be distinct scalars")
            if self.baseline is not None and not any(
                type(x) is type(self.baseline) and x == self.baseline for x in choices
            ):
                raise ValueError("baseline must be a valid choice")
        return self

    def initial(self) -> Any:
        if self.baseline is not None:
            return self.baseline
        if self.type == "boolean":
            return False
        return self.bounds[0] if self.bounds else self.choices[0]


class Constraint(StrictModel):
    name: str
    expression: str
    rationale: str = "Analytical validity constraint"


class Objective(StrictModel):
    name: str = "performance"
    direction: Literal["maximize", "minimize"] = "maximize"
    weight: float = 1.0
    threshold: float | None = None


class FailureMode(StrictModel):
    mode: str
    behavior: Literal["none", "rare", "region-correlated near bounds"] = "rare"


class HardwareContext(StrictModel):
    cpu_model: str | None = None
    l1d_per_core_bytes: int | None = None
    l2_per_core_bytes: int | None = None
    l3_bytes_per_sharing_domain: int | None = None
    num_l3_domains: int | None = Field(default=None, gt=0)
    l3_aggregate_bytes: int | None = None
    cores_per_domain: int | None = None
    smt: bool | None = None
    compiler: str | None = None
    os: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Strategy(StrictModel):
    """Only choices with a local implementation can enter a generated study."""

    backend: Literal["optuna", "botorch", "sklearn"]
    surrogate: Literal["tpe", "gp"] | None = None
    kernel: Literal["matern52", "matern32", "rbf"] | None = None
    acquisition: (
        Literal["tpe", "logEI", "qLogEI", "qLogNEI", "qNEHVI", "qLogNEHVI", "UCB"] | None
    ) = None
    startup_trials: int | None = Field(default=None, ge=2, le=100)
    rationale: str = Field(default="", max_length=1500)


class ProblemProfile(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    problem: str = Field(min_length=1)
    strategy: Strategy | None = None
    parameters: list[Parameter] = Field(default_factory=list)
    pre_eval_constraints: list[Constraint] = Field(default_factory=list)
    objectives: list[Objective] = Field(default_factory=lambda: [Objective()])
    aggregation: str = "weighted_geometric_mean"
    landscape: Literal["smooth", "cliff_like_discrete", "high_noise", "mixed_combinatorial"] = (
        "cliff_like_discrete"
    )
    noise_level_pct: float | None = None
    drift_notes: str | None = None
    trial_cost_seconds: float | None = None
    budget_trials: int = Field(default=30, ge=1, le=10000)
    batch_size: int = 1
    parallelism: int = 1
    failure_modes: list[FailureMode] = Field(default_factory=list)
    validity_oracle: str | None = None
    workloads: list[dict[str, Any]] = Field(default_factory=list)
    hardware_context: HardwareContext = Field(default_factory=HardwareContext)
    fidelity_ladder: list[Any] = Field(default_factory=list)
    environment_scope: list[str] = Field(default_factory=list)
    engineer_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_constraints(self) -> ProblemProfile:
        if len({p.name for p in self.parameters}) != len(self.parameters):
            raise ValueError("duplicate parameter name")
        if not 1 <= len(self.objectives) <= 2 or self.parallelism != 1 or self.batch_size != 1:
            raise ValueError("Use one or two objectives and sequential trials")
        if len({o.name for o in self.objectives}) != len(self.objectives) or any(
            not o.name.strip() for o in self.objectives
        ):
            raise ValueError("Objectives must have distinct nonempty names")
        namespace = build_constraint_namespace(
            self,
            {p.name: p.initial() for p in self.parameters},
        )
        for constraint in self.pre_eval_constraints:
            try:
                safe_expression(constraint.expression, namespace)
            except (SyntaxError, TypeError, ValueError, ArithmeticError) as exc:
                raise ValueError(f"unsafe/invalid constraint {constraint.name!r}: {exc}") from exc
        return self

    assumptions_made: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


def build_constraint_namespace(
    profile: ProblemProfile,
    params: dict[str, Any],
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a unified namespace for constraint evaluation with both raw and uppercase keys."""
    values: dict[str, Any] = {}
    for key, value in profile.hardware_context.model_dump(exclude_none=True).items():
        if isinstance(value, (int, float, bool)):
            values[key] = value
            values[key.upper()] = value
    for key, value in profile.hardware_context.extra.items():
        if isinstance(value, (int, float, bool)):
            values[key] = value
            values[key.upper()] = value
    if environment:
        for key, value in environment.items():
            values[key] = value
            if isinstance(key, str):
                values[key.upper()] = value
    # Aggregate cache across domains is descriptive, never a per-domain budget.
    values = {k: v for k, v in values.items() if k.lower() != "l3_aggregate_bytes"}
    values.update(params)
    return values


def constraints_pass(
    profile: ProblemProfile, params: dict[str, Any], environment: dict[str, Any] | None = None
) -> bool:
    values = build_constraint_namespace(profile, params, environment)
    return all(safe_expression(c.expression, values) for c in profile.pre_eval_constraints)
