"""Shared test fixtures for the Bayesmith test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from bayesmith.schemas.profile import (
    Constraint,
    FailureMode,
    HardwareContext,
    Objective,
    Parameter,
    ProblemProfile,
)


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def examples_dir(repo_root: Path) -> Path:
    return repo_root / "examples"


@pytest.fixture
def cliff_profile() -> ProblemProfile:
    """A 3-parameter stepped-integer cliff-like profile with a cache constraint and crashes."""
    return ProblemProfile(
        problem="synthetic cliff test",
        parameters=[
            Parameter(name=n, type="stepped_integer", bounds=[16, 256], step=16, baseline=64)
            for n in ("P", "Q", "R")
        ],
        pre_eval_constraints=[
            Constraint(name="cache_limit", expression="P * Q * 8 <= L2_PER_CORE_BYTES")
        ],
        objectives=[Objective(name="GFLOPs", direction="maximize")],
        landscape="cliff_like_discrete",
        noise_level_pct=2.0,
        budget_trials=30,
        failure_modes=[FailureMode(mode="crash", behavior="region-correlated near bounds")],
        hardware_context=HardwareContext(
            cpu_model="AMD Zen 4",
            l2_per_core_bytes=1048576,
            l3_bytes_per_sharing_domain=33554432,
            num_l3_domains=4,
            l3_aggregate_bytes=134217728,
        ),
    )


@pytest.fixture
def simple_profile() -> ProblemProfile:
    """Minimal single-parameter profile."""
    return ProblemProfile(
        problem="minimal test",
        parameters=[Parameter(name="x", type="integer", bounds=[1, 10], baseline=2)],
        budget_trials=5,
    )


@pytest.fixture
def mixed_profile() -> ProblemProfile:
    """Mixed continuous, integer, and categorical profile."""
    return ProblemProfile(
        problem="mixed parameters test",
        parameters=[
            Parameter(
                name="learning_rate",
                type="continuous",
                bounds=[0.001, 0.1],
                scale="log",
                baseline=0.01,
            ),
            Parameter(
                name="batch_size", type="stepped_integer", bounds=[16, 128], step=16, baseline=32
            ),
            Parameter(
                name="optimizer",
                type="categorical",
                choices=["adam", "sgd", "rmsprop"],
                baseline="adam",
            ),
        ],
        pre_eval_constraints=[Constraint(name="batch_cap", expression="batch_size <= 64")],
        objectives=[Objective(name="loss", direction="minimize")],
        landscape="mixed_combinatorial",
        budget_trials=20,
    )
