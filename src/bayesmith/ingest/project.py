"""Bounded, read-only project context. Never import or run the inspected project."""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import platform
import re
import shutil
from pathlib import Path
from typing import Any

SKIP = {".git", ".venv", "node_modules", "outputs", "build", "dist", "vendor", "__pycache__"}
BUILD = {"CMakeLists.txt", "Makefile", "pyproject.toml", "meson.build", "setup.py", "Cargo.toml"}
SOURCE = {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".py", ".rs", ".f90", ".md"}


def environment(cuda: Path | None = None) -> dict[str, Any]:
    root = cuda or Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    cpu = platform.machine()
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    packages = {}
    for name in ("numpy", "scipy", "optuna", "botorch", "torch", "sktime", "scikit-learn"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            packages[name] = importlib.metadata.version(name)
    tools = {
        tool: shutil.which(tool) for tool in ("gcc", "g++", "make", "cmake", "nvcc", "nvidia-smi")
    }
    if (root / "bin/nvcc").is_file():
        tools["nvcc"] = str((root / "bin/nvcc").resolve())
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "tools": tools,
        "packages": packages,
        "cuda_root": str(root.resolve()),
        "cublaslt_header": (root / "include/cublasLt.h").is_file(),
    }


def context(project: Path, scope: str) -> list[dict[str, Any]]:
    """Rank build files, public APIs and relevant lines under a fixed byte budget."""
    if not project.is_dir() or project.is_symlink():
        raise ValueError("Use a project directory, not a symlink.")
    terms = set(re.findall(r"[a-zA-Z_]\w{2,}", scope.lower())[:80]) - {
        "for",
        "and",
        "the",
        "with",
        "use",
        "this",
        "that",
        "tune",
        "from",
        "using",
    }
    if any("gemm" in t for t in terms):
        terms.update(("gemm", "setparam", "common_param", "cblas", "dynamic"))
    ranked = []
    for directory, folders, files in os.walk(project):
        folders[:] = sorted(f for f in folders if f not in SKIP and not f.startswith("."))
        for name in sorted(files):
            path = Path(directory) / name
            if name.startswith(".") or (name not in BUILD and path.suffix.lower() not in SOURCE):
                continue
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 500_000:
                continue
            relative = path.relative_to(project).as_posix()
            score = sum(3 for term in terms if term in name.lower())
            score += 10 if name in BUILD and "/" not in relative else 0
            score += 7 if relative in ("common_param.h", "kernel/setparam-ref.c", "cblas.h") else 0
            ranked.append((-score, relative, path))
            if len(ranked) >= 20000:
                break
        if len(ranked) >= 20000:
            break
    snippets = []
    for score, relative, path in sorted(ranked)[:128]:
        lines = path.read_text(errors="replace").splitlines()
        if not lines:
            continue

        def relevance(i: int, lines: list[str] = lines) -> int:
            text = lines[i].lower()[:300]
            return sum(1 for term in terms if term in text) + int(
                bool(
                    re.search(
                        r"(?:def |class |gemm_[pqr]\b|add_library|target_link_libraries|#include|^project\()",
                        text,
                    )
                )
            )

        hits = sorted(range(min(len(lines), 4000)), key=relevance, reverse=True)[:5]
        selected = sorted({j for i in hits for j in range(max(i - 1, 0), min(i + 3, len(lines)))})
        sample = "\n".join(f"{i + 1}: {lines[i][:200]}" for i in selected)[:1700]
        snippets.append((score - relevance(hits[0]), relative, sample))
    return [{"path": p, "excerpt": s} for _, p, s in sorted(snippets)[:10]]
