"""Tests for evaluation contract models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from bayesmith.schemas.contract import TrialInput, TrialResult


def test_trial_input_validation() -> None:
    inp = TrialInput(trial_id=1, params={"P": 64, "Q": 128}, seed=42, is_baseline=False)
    assert inp.trial_id == 1
    assert inp.params["P"] == 64
    assert inp.seed == 42


def test_trial_result_valid_statuses() -> None:
    for status in (
        "OK",
        "BUILD_FAIL",
        "SEGFAULT",
        "CRASH",
        "RUNTIME_FAIL",
        "DUPLICATE",
        "TIMEOUT",
        "CORRECTNESS_FAIL",
        "CONSTRAINT_VIOLATION",
    ):
        res = TrialResult(trial_id=0, params={"x": 1}, status=status)
        assert res.status == status


def test_trial_result_rejects_invalid_status() -> None:
    with pytest.raises(ValidationError):
        TrialResult(trial_id=0, params={"x": 1}, status="UNKNOWN_STATUS")  # type: ignore[arg-type]
