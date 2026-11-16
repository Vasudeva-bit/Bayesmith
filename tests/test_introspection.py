"""Tests for live backend and component introspection."""

from __future__ import annotations

from bayesmith.backends.introspection import (
    choose_backend,
    inspect_backend,
    verify_component,
)


def test_inspect_backend_optuna() -> None:
    res = inspect_backend("optuna")
    assert res["installed"] is True
    assert res["package"] == "optuna"
    assert res["version"] is not None


def test_inspect_backend_uninstalled() -> None:
    res = inspect_backend("nonexistent_package_xyz")
    assert res["installed"] is False
    assert res["version"] is None


def test_choose_backend_selection() -> None:
    # Auto falls back to optuna in v1
    selected, results = choose_backend("auto")
    assert selected == "optuna"
    assert "optuna" in results

    # Direct optuna request
    selected, results = choose_backend("optuna")
    assert selected == "optuna"

    # Unimplemented backend returns optuna with fallback note
    selected, results = choose_backend("botorch")
    assert selected == "optuna"
    assert "requested_backend_note" in results
    assert results["requested_backend_note"]["requested"] == "botorch"


def test_verify_component_real_class_passes() -> None:
    res = verify_component(
        "optuna.samplers",
        "TPESampler",
        kwargs={"seed": 2026, "multivariate": True},
    )
    assert res["verified"] is True
    assert res["callable_found"] is True
    assert res["kwargs_valid"] is True
    assert res["instantiated"] is True
    assert res["error"] is None


def test_verify_component_nonexistent_class_fails() -> None:
    res = verify_component("optuna.samplers", "FabricatedNonExistentSampler")
    assert res["verified"] is False
    assert res["callable_found"] is False
    assert "has no attribute" in str(res["error"])


def test_verify_component_invalid_kwargs_fails() -> None:
    res = verify_component(
        "optuna.samplers",
        "TPESampler",
        kwargs={"invented_fake_kwarg_12345": True},
    )
    assert res["verified"] is False
    assert res["kwargs_valid"] is False
    assert "invalid kwargs" in str(res["error"])
