"""Tests for read-only C/C++ and Python code scanning and constant resolution."""

from __future__ import annotations

from pathlib import Path

from bayesmith.ingest.code_scanner import (
    resolve_symbolic_expression,
    scan_code,
)


def test_scan_code_c_fixtures(examples_dir: Path) -> None:
    param_h = examples_dir / "openblas_gemm_pqr/fixtures/param.h"
    symbols = scan_code([str(param_h)])
    assert "GEMM_DEFAULT_P" in symbols
    assert symbols["GEMM_DEFAULT_P"]["value"] == 384
    assert symbols["GEMM_DEFAULT_P"]["source_ref"] == f"{param_h}:1"
    assert symbols["GEMM_DEFAULT_Q"]["value"] == 512
    assert symbols["GEMM_DEFAULT_R"]["value"] == 5936


def test_scan_code_struct_assignment(examples_dir: Path) -> None:
    dynamic_c = examples_dir / "openblas_gemm_pqr/fixtures/setparam-ref.c"
    symbols = scan_code([str(dynamic_c)])
    assert "GEMM_P" in symbols
    assert symbols["GEMM_P"]["value"] == 384
    assert symbols["GEMM_P"]["source_ref"] == f"{dynamic_c}:3"


def test_scan_code_python_constants(tmp_path: Path) -> None:
    py_file = tmp_path / "config.py"
    py_file.write_text("UNROLL_FACTOR = 16\nMAX_THREADS = 8\n# comment\nOTHER = 1024\n")
    symbols = scan_code([str(py_file)])
    assert symbols["UNROLL_FACTOR"]["value"] == 16
    assert symbols["MAX_THREADS"]["value"] == 8
    assert symbols["OTHER"]["value"] == 1024


def test_scan_code_hex_and_products(tmp_path: Path) -> None:
    header = tmp_path / "defs.h"
    header.write_text("#define BUFFER_SIZE 0x1000\n#define CACHE_SIZE (1024 * 1024)\n")
    symbols = scan_code([str(header)])
    assert symbols["BUFFER_SIZE"]["value"] == 4096
    assert symbols["CACHE_SIZE"]["value"] == 1048576


def test_scan_code_skips_large_files(tmp_path: Path) -> None:
    large = tmp_path / "huge.c"
    # Create file > 1MB
    large.write_bytes(b"A" * 1_050_000)
    symbols = scan_code([str(large)])
    assert symbols == {}


def test_resolve_symbolic_expression() -> None:
    symbols = {
        "GEMM_UNROLL_M": {"value": 8, "source_ref": "kernel.h:12"},
        "GEMM_UNROLL_N": {"value": 16, "source_ref": "kernel.h:13"},
    }
    val, ref = resolve_symbolic_expression("step multiple of GEMM_UNROLL_M", symbols)
    assert val == 8
    assert ref == "kernel.h:12"

    val_none, ref_none = resolve_symbolic_expression("no matching symbol here", symbols)
    assert val_none is None
    assert ref_none is None
