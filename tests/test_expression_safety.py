"""Tests for AST safe expression parsing and security boundaries."""

from __future__ import annotations

import pytest

from bayesmith.schemas.profile import (
    Constraint,
    HardwareContext,
    Parameter,
    ProblemProfile,
    build_constraint_namespace,
    constraints_pass,
    safe_expression,
)


def test_arithmetic_operators() -> None:
    vals = {"a": 10, "b": 3}
    assert safe_expression("a + b == 13", vals)
    assert safe_expression("a - b == 7", vals)
    assert safe_expression("a * b == 30", vals)
    assert safe_expression("a / 2 == 5.0", vals)
    assert safe_expression("a // b == 3", vals)
    assert safe_expression("a % b == 1", vals)
    assert safe_expression("b ** 2 == 9", vals)


def test_comparison_and_chained() -> None:
    vals = {"x": 50}
    assert safe_expression("x > 20", vals)
    assert safe_expression("x >= 50", vals)
    assert safe_expression("x < 100", vals)
    assert safe_expression("x <= 50", vals)
    assert safe_expression("x != 0", vals)
    assert safe_expression("10 < x < 100", vals)
    assert safe_expression("10 <= x <= 50", vals)
    assert not safe_expression("50 < x < 100", vals)


def test_boolean_and_unary_operators() -> None:
    vals = {"p": True, "q": False, "x": 10}
    assert safe_expression("p and not q", vals)
    assert safe_expression("q or p", vals)
    assert safe_expression("not (x > 20)", vals)
    assert safe_expression("-x == -10", vals)
    assert safe_expression("+x == 10", vals)


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwned')",
        "eval('1 + 1')",
        "exec('x = 1')",
        "open('/etc/passwd')",
        "x.__class__.__bases__",
        "x['key']",
        "lambda: 42",
        "[i for i in range(10)]",
        "{'a': 1}",
        "f'{x}'",
        "(y := 5)",
    ],
)
def test_expression_rejects_unsafe_constructs(malicious_expr: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        safe_expression(malicious_expr, {"x": 10})


def test_unknown_variable_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="unknown variable in expression: non_existent_var"):
        safe_expression("non_existent_var > 0", {"x": 10})


def test_build_constraint_namespace_uppercases_hardware_keys() -> None:
    profile = ProblemProfile(
        problem="test",
        parameters=[Parameter(name="P", type="integer", bounds=[1, 100])],
        hardware_context=HardwareContext(l2_per_core_bytes=1048576, extra={"tile_cap": 256}),
    )
    ns = build_constraint_namespace(profile, {"P": 32}, {"EXTRA_FLAG": 1})
    assert ns["P"] == 32
    assert ns["l2_per_core_bytes"] == 1048576
    assert ns["L2_PER_CORE_BYTES"] == 1048576
    assert ns["tile_cap"] == 256
    assert ns["TILE_CAP"] == 256
    assert ns["EXTRA_FLAG"] == 1


def test_constraints_pass_with_profile() -> None:
    profile = ProblemProfile(
        problem="test",
        parameters=[
            Parameter(name="P", type="integer", bounds=[16, 128]),
            Parameter(name="Q", type="integer", bounds=[16, 128]),
        ],
        pre_eval_constraints=[
            Constraint(name="panel_cap", expression="P * Q * 8 <= L2_PER_CORE_BYTES"),
            Constraint(name="step_align", expression="P % 16 == 0"),
        ],
        hardware_context=HardwareContext(l2_per_core_bytes=65536),
    )
    # 32 * 32 * 8 = 8192 <= 65536 and 32 % 16 == 0
    assert constraints_pass(profile, {"P": 32, "Q": 32})
    # 32 % 16 == 0 but 128 * 128 * 8 = 131072 > 65536
    assert not constraints_pass(profile, {"P": 128, "Q": 128})
    # P % 16 != 0
    assert not constraints_pass(profile, {"P": 30, "Q": 32})
