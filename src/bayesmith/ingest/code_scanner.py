"""Bounded read-only extraction of C/C++ and Python constants and symbolic resolution."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 1_000_000
DENIED_PARTS = {".git", "node_modules", "vendor", "build", "dist", ".venv"}


def _parse_int_literal(val_str: str) -> int | None:
    """Parse integer literal in decimal or hexadecimal."""
    val_str = val_str.strip().strip("()").strip().rstrip("uUlL")
    try:
        if val_str.lower().startswith("0x"):
            return int(val_str, 16)
        if "*" in val_str:
            # Simple compile-time product like (1024 * 1024)
            parts = [int(p.strip().strip("()")) for p in val_str.split("*")]
            product = 1
            for p in parts:
                product *= p
            return product
        return int(val_str)
    except (ValueError, TypeError):
        return None


def scan_code(paths: list[str], allowlist: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Scan code files for numeric constants, defines, and struct assignments with source references."""
    found: dict[str, dict[str, Any]] = {}
    ambiguous: set[str] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_symlink():
            continue
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        for file in sorted(files):
            if file.suffix.lower() not in {
                ".c",
                ".cpp",
                ".cc",
                ".cxx",
                ".h",
                ".hpp",
                ".hh",
                ".cu",
                ".cuh",
                ".py",
            }:
                continue
            if file.is_symlink() or any(part in DENIED_PARTS for part in file.parts):
                continue
            if allowlist and not any(file.match(pattern) for pattern in allowlist):
                continue
            try:
                if file.stat().st_size > MAX_FILE_BYTES:
                    continue
                lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for number, line in enumerate(lines, 1):
                # C/C++ #define NAME VALUE
                match = re.match(
                    r"\s*#\s*define\s+([A-Za-z_]\w*)\s+"
                    r"(\(?\s*[-+]?(?:0[xX][0-9a-fA-F]+|\d+(?:\s*\*\s*\d+)?)[uUlL]*\s*\)?)"
                    r"\s*(?://.*|/\*.*?\*/)?$",
                    line,
                )
                # Python UPPER_CASE = VALUE
                py = re.match(
                    r"\s*([A-Z][A-Z0-9_]*)\s*=\s*([-+]?(?:0x[0-9a-fA-F]+|\d+))\s*(?:#.*)?$",
                    line,
                )
                # Struct assignment: struct.field = VALUE;
                assignment = re.match(
                    r"\s*[A-Za-z_]\w*\s*\.\s*([A-Za-z_]\w*)\s*=\s*([-+]?\d+)\s*;",
                    line,
                )
                m = match or py or assignment
                if m:
                    symbol = m.group(1).upper() if m is assignment else m.group(1)
                    parsed_val = _parse_int_literal(m.group(2))
                    if parsed_val is not None and symbol not in ambiguous:
                        if symbol in found and found[symbol]["value"] != parsed_val:
                            # Multiple platform branches are not a reliable baseline.
                            ambiguous.add(symbol)
                            del found[symbol]
                            continue
                        found[symbol] = {
                            "value": parsed_val,
                            "source_ref": f"{file}:{number}",
                        }
    return found


def resolve_symbolic_expression(
    expr: str, symbols: dict[str, dict[str, Any]]
) -> tuple[int | None, str | None]:
    """Resolve a symbolic reference such as 'multiple of GEMM_UNROLL_M' into a concrete value and source."""
    for symbol, info in symbols.items():
        if re.search(rf"\b{re.escape(symbol)}\b", expr, re.IGNORECASE):
            return int(info["value"]), str(info["source_ref"])
    return None, None
