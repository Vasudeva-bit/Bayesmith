"""Shared, bounded constraint language for the generator and standalone runner."""

import ast
import operator
from functools import lru_cache
from typing import Any

_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CMP = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


@lru_cache(maxsize=128)
def _parse(expression: str) -> ast.Expression:
    if len(expression) > 1024:
        raise ValueError("constraint is too long")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("constraint is too complex")

    return tree


def safe_expression(expression: str, values: dict[str, Any]) -> bool:
    """Reuse immutable syntax trees but evaluate names for every new candidate."""
    tree = _parse(expression)

    def visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in values:
                return values[node.id]
            raise ValueError(f"unknown variable in expression: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            a, b = visit(node.left), visit(node.right)
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                raise ValueError("constraint arithmetic requires numbers")
            if isinstance(node.op, ast.Pow) and (type(b) is not int or not 0 <= b <= 16):
                raise ValueError("exponent must be an integer between 0 and 16")
            value = _BIN[type(node.op)](a, b)
            if isinstance(value, int) and value.bit_length() > 1024:
                raise ValueError("constraint integer too large")
            return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
            val = visit(node.operand)
            return (
                not val
                if isinstance(node.op, ast.Not)
                else (+val if isinstance(node.op, ast.UAdd) else -val)
            )
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            vals = [bool(visit(v)) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.Compare):
            left = visit(node.left)
            result = True
            for op, right_node in zip(node.ops, node.comparators, strict=False):
                if type(op) not in _CMP:
                    raise ValueError("comparison operator not allowed")
                right = visit(right_node)
                if not _CMP[type(op)](left, right):
                    result = False
                left = right
            return result
        raise ValueError(f"unsafe or unsupported expression node: {type(node).__name__}")

    return bool(visit(tree))
