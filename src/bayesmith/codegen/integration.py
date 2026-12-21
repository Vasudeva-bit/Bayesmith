"""Prepare target integrations without running the target or any authored code."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from bayesmith.ingest.project import environment
from bayesmith.planner.language import Benchmark
from bayesmith.schemas.profile import Objective, Parameter, ProblemProfile

NATIVE = Path(__file__).parent / "templates/native"
Record = dict[str, Any]


def shapes(values: list[str], target: str) -> list[list[int]]:
    default = ["1024x1024x1024"] if target == "cublaslt" else ["512x512x512", "1024x1024x1024"]
    parsed = []
    for item in values or default:
        if not re.fullmatch(r"[1-9]\d{0,3}[xX][1-9]\d{0,3}[xX][1-9]\d{0,3}", item):
            raise ValueError("Expected --shape MxNxK with positive dimensions")
        dims = [int(v) for v in item.lower().split("x")]
        if max(dims) > 8192:
            raise ValueError("Maximum dimension is 8192")
        parsed.append(dims)
    if len(parsed) > (1 if target == "cublaslt" else 16):
        raise ValueError("Use one shape per cuBLASLt study or up to 16 per OpenBLAS study")
    return parsed


def prepare(
    profile: ProblemProfile,
    target: str,
    project: Path | None,
    cuda: Path | None,
    sizes: list[str],
    precision: str | None,
    workspace: int,
    cores: str,
    authored: Record | None,
    scope: str,
) -> Record:
    machine = environment(cuda)
    spec: Record = {
        "target": target,
        "project": str(project.resolve()) if project else None,
        "nvcc": machine["tools"]["nvcc"] or "nvcc",
    }
    if project and project.is_symlink():
        raise ValueError("Use a real project directory.")
    if cuda:
        spec["nvcc"] = str((cuda / "bin/nvcc").resolve())
    if target == "model":
        if not authored or not profile.parameters:
            raise ValueError("--target model requires an authored benchmark and parameters")
        benchmark = Benchmark.model_validate(authored)
        if not project and (
            benchmark.build_system != "none" or benchmark.include_dirs or benchmark.library_dirs
        ):
            raise ValueError("The proposed build needs --project")
        spec.update(benchmark.model_dump())
        spec["source_file"] = (
            "benchmark."
            + {"python": "py", "c": "c", "cpp": "cpp", "cuda": "cu"}[benchmark.language]
        )
        profile.validity_oracle = benchmark.correctness
        return spec
    if profile.pre_eval_constraints or re.search(r"```ya?ml", scope, re.I):
        raise ValueError(
            "Use plain English for device probes. Use --target model for custom constraints."
        )
    dims = shapes(sizes, target)
    spec["shapes"] = dims
    profile.workloads = [dict(name="x".join(map(str, s)), weight=1.0) for s in dims]
    profile.validity_oracle = "Check every output against an independent exact integer dot product."
    profile.landscape = "high_noise"
    profile.assumptions_made = [
        a
        for a in profile.assumptions_made
        if not a.startswith(("No tunable parameters", "Confirm default objective"))
    ]
    profile.open_questions = [
        q for q in profile.open_questions if not q.startswith("What parameter names")
    ]
    profile.assumptions_made.append(
        "The native adapter fixes the objective and probes the baseline and candidate ranges at build time. Review the workload and target hardware."
    )
    profile.hardware_context.cpu_model = machine["cpu"]
    # Supply the parameter types to the strategy resolver. Do not export placeholder values.
    if target == "openblas":
        if not project or not all(
            (project / name).is_file()
            for name in (
                "Makefile",
                "driver/others/dynamic.c",
                "common_param.h",
                "kernel/setparam-ref.c",
                "cblas.h",
            )
        ):
            raise ValueError("Supply --project pointing to an OpenBLAS source checkout.")
        if re.search(r"\b(?:[cz]gemm|complex|bf16|fp16)\b", scope, re.I):
            raise ValueError("Native OpenBLAS supports one SGEMM or DGEMM study.")
        precision = precision or (
            "fp64" if re.search(r"\b(dgemm|double|fp64)\b", scope, re.I) else "fp32"
        )
        if precision not in ("fp32", "fp64") or not re.fullmatch(
            r"(?:HASWELL|ZEN|COOPERLAKE)(?: (?:HASWELL|ZEN|COOPERLAKE))*", cores
        ):
            raise ValueError(
                "Use fp32 or fp64 and a space-separated subset of HASWELL ZEN COOPERLAKE."
            )
        spec.update(precision=precision, cores=cores, source_file="benchmark.c")
        profile.parameters = [Parameter(name=name, bounds=[1, 2]) for name in "PQR"]
        profile.objectives = [Objective(name="GFLOPS", direction="maximize")]
    else:
        if re.search(r"\b(?:[sdzc]gemm|fp64|fp16|tf32|fp8)\b", scope, re.I):
            raise ValueError("Use --target model for other precisions. cuBLASLt uses BF16 inputs.")
        if precision not in (None, "bf16"):
            raise ValueError("The cuBLASLt adapter uses BF16 inputs and FP32 accumulation.")
        spec.update(precision="bf16", workspace_mib=workspace, source_file="benchmark.cu")
        profile.parameters = [Parameter(name="algorithm", type="categorical", choices=["probe"])]
        profile.objectives = [Objective(name="latency_ms", direction="minimize")]
    return spec


def attach(dest: Path, cfg: Record, spec: Record) -> str:
    ev = cfg["evaluator"]
    target = spec["target"]
    source = spec["source_file"]
    compiled = source != "benchmark.py"
    inputs = [source, "build.py", "build_receipt.json"]
    if compiled:
        inputs.append("benchmark")
    shutil.copyfile(NATIVE.parent / "build.py", dest / "build.py")
    if target == "model":
        (dest / source).write_text(spec.pop("source"))
        params = [p["name"] for p in cfg["profile"]["parameters"]]
        ev["command"] = (
            ["./benchmark", *["{" + key + "}" for key in params]]
            if compiled
            else ["{python}", "benchmark.py", "{params_json}"]
        )
        if spec["project"]:
            ev["runtime_env"]["PYTHONPATH"] = "project:project/src"
            if spec["library_dirs"]:
                ev["runtime_env"]["LD_LIBRARY_PATH"] = ":".join(
                    "project/" + d for d in spec["library_dirs"]
                )
        note = "Model-authored executable code. Review every line, imports, correctness checks and the target project build. Only then use --reviewed with build. Use a disposable, unprivileged environment."
    else:
        dims = [str(d) for shape in spec["shapes"] for d in shape]
        if target == "openblas":
            hook = (NATIVE / "openblas_hook.c").read_text()
            if spec["precision"] == "fp64":
                hook = hook.replace("sgemm_", "dgemm_")
            (dest / "hook.c").write_text(hook)
            inputs.append("hook.c")
            ev["command"] = ["./benchmark", "{P}", "{Q}", "{R}", *dims]
            ev["runtime_env"] = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            note = "Build a private single-threaded x86-64 DYNAMIC_ARCH OpenBLAS archive. A local dispatch hook adjusts P/Q/R within stock limits. Check the detected core and confirm any winner in a clean production build."
        else:
            ev["command"] = ["./benchmark", "{algorithm}", *dims, str(spec["workspace_mib"])]
            note = "Probe cuBLASLt BF16 inputs and FP32 accumulation. Compare compatible heuristic configurations for the selected GPU, workspace and shape. Lower CUDA event latency is better."
        shutil.copyfile(NATIVE / (target + Path(source).suffix), dest / source)
        cfg["profile"]["parameters"] = []
        cfg["baseline"] = {}
        note += (
            " Build probes the baseline and fills config.yaml. Review those values before running."
        )
    ev["build_inputs"] = inputs
    cfg["integration"] = spec
    cfg.update(repeats=3, warmup=0)
    return note
