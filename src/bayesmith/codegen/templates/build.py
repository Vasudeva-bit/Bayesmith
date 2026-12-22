"""Standalone build step. Run after reviewing the generated code and target checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

Record = dict[str, Any]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        result = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
        return result.hexdigest()


def files(cfg: Record) -> dict[str, str]:
    names = ["config.yaml", "build.py", *cfg["evaluator"]["build_inputs"]]
    if cfg["integration"]["target"] == "model" and cfg["integration"].get("project"):
        names.extend(
            str(p)
            for p in Path("project").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and not p.is_symlink()
        )
    return {name: digest(Path(name)) for name in names if name != "build_receipt.json"}


def check_build(cfg: Record) -> None:
    try:
        receipt = json.loads(Path("build_receipt.json").read_text())
        if receipt["sha256"] == files(cfg):
            return
    except (OSError, KeyError, ValueError):
        pass
    raise SystemExit("Missing or changed build. Review and run bayesmith build on a fresh study.")


def run(argv: list[str], directory: str = ".", probe: bool = False) -> str:
    print("+", *argv, flush=True)
    with Path("build.log").open("a") as log:
        result = subprocess.run(
            argv,
            cwd=directory,
            stdout=subprocess.PIPE if probe else log,
            stderr=log,
            text=True,
            check=False,
            timeout=1800,
        )
    if result.returncode:
        raise ValueError(f"{argv[0]} exited with {result.returncode}. See build.log.")
    return result.stdout or ""


def snapshot(source: Path) -> None:
    if Path("project").exists():
        raise ValueError("A project copy already exists. Use a new output directory.")

    def skip(directory: str, names: list[str]) -> set[str]:
        ignored = {
            ".git",
            ".venv",
            "outputs",
            "__pycache__",
            "build",
            "dist",
            "node_modules",
            ".env",
            "Makefile.conf",
            "Makefile.conf_last",
            "config_last.h",
        }
        for name in names:
            path = Path(directory) / name
            if (
                path.is_symlink()
                or path == Path.cwd()
                or name.startswith(".env.")
                or path.suffix in (".o", ".a", ".so", ".pyc", ".pem", ".key")
                or not (path.is_dir() or path.is_file())
            ):
                ignored.add(name)
        return ignored

    shutil.copytree(source, "project", ignore=skip)


def openblas(spec: Record, jobs: str) -> dict[str, Any]:
    if platform.machine() != "x86_64" or platform.system() != "Linux":
        raise ValueError("The OpenBLAS adapter requires x86-64 Linux.")
    double = spec["precision"] == "fp64"
    dispatch = Path("project/driver/others/dynamic.c")
    with dispatch.open("a") as out:
        out.write(Path("hook.c").read_text())
    run(
        [
            "make",
            "-j" + jobs,
            "libs",
            "CC=gcc",
            "HOSTCC=gcc",
            "TARGET=HASWELL",
            "NOFORTRAN=1",
            "NO_LAPACK=1",
            "NO_SHARED=1",
            "USE_THREAD=0",
            "DYNAMIC_ARCH=1",
            "DYNAMIC_LIST=" + spec["cores"],
            "BUILD_SINGLE=1",
            *(["BUILD_DOUBLE=1"] if double else []),
            "ONLY_CBLAS=1",
        ],
        "project",
    )
    run(
        [
            "gcc",
            "-O3",
            "-Iproject",
            *(["-DTEST_DOUBLE"] if double else []),
            "benchmark.c",
            "project/libopenblas.a",
            "-lm",
            "-lpthread",
            "-o",
            "benchmark",
        ]
    )
    probe: Record = json.loads(run(["./benchmark", "--probe"], probe=True))
    return probe


def native_space(cfg: Record, target: str, probe: Record) -> None:
    if target == "openblas":
        p, q, r = probe["stock"]
        m, n = probe["unroll"]
        if min(p, q, r, m, n) < 1 or p % m or q % 16 or r % 16:
            raise ValueError(f"Unsupported stock blocking or kernel unroll: {probe}")
        params = []
        for name, high, step in (("P", p, m), ("Q", q, 16), ("R", r, 16)):
            low = max(step, (high // (3 * step)) * step)
            if name == "R":
                low = min(low, 128)
                # Row-major CBLAS swaps M/N. Larger R values usually exercise the same block.
                # Keep the actual baseline, sample useful smaller blocks for TPE.
                width = max(s[0] for s in cfg["integration"]["shapes"])
                if cfg["sampler"] == "TPESampler" and high > width:
                    choices = sorted(
                        {
                            high,
                            *(
                                v
                                for v in range(low, min(width, high), step)
                                if v <= 512 or v % 128 == 0
                            ),
                        }
                    )
                    params.append(
                        dict(
                            name=name,
                            type="categorical",
                            choices=choices,
                            baseline=high,
                            source_ref="build_receipt.json",
                        )
                    )
                    continue
            params.append(
                dict(
                    name=name,
                    type="stepped_integer",
                    bounds=[low, high],
                    step=step,
                    baseline=high,
                    source_ref="build_receipt.json",
                )
            )
    else:
        choices = list(dict.fromkeys(probe["choices"]))
        if len(choices) < 2:
            raise ValueError("Fewer than two supported algorithms for this shape and workspace.")
        params = [
            dict(
                name="algorithm",
                type="categorical",
                choices=choices,
                baseline=choices[0],
                source_ref="build_receipt.json",
            )
        ]
    cfg["profile"]["parameters"] = params
    cfg["baseline"] = {p["name"]: p["baseline"] for p in params}


def build_model(cfg: Record, jobs: str) -> None:
    spec = cfg["integration"]
    system = spec["build_system"]
    if system == "make":
        run(["make", "-j" + jobs], "project")
    elif system == "cmake":
        run(["cmake", "-S", "project", "-B", "project/build", "-DCMAKE_BUILD_TYPE=Release"])
        run(["cmake", "--build", "project/build", "--parallel", jobs])
    language = spec["language"]
    if language == "python":
        compile(Path("benchmark.py").read_bytes(), "benchmark.py", "exec")
        return
    compiler = {"c": "gcc", "cpp": "g++", "cuda": spec["nvcc"]}[language]
    args = [compiler, "-O3", "-std=c11" if language == "c" else "-std=c++17", spec["source_file"]]
    for path in spec["include_dirs"]:
        args.extend(["-I", str(Path("project") / path)])
    for path in spec["library_dirs"]:
        lib = (Path("project") / path).resolve()
        args.extend(["-L", str(lib)])
    args.extend("-l" + lib for lib in spec["libraries"])
    run([*args, "-o", "benchmark"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("config.yaml").read_text())
    spec = cfg["integration"]
    target = spec["target"]
    if target == "model" and not args.reviewed:
        raise ValueError(
            "Review the generated source, config and project build files. Then pass --reviewed."
        )
    if any(Path(p).exists() for p in ("study.db", "trials.jsonl", "build_receipt.json")):
        raise ValueError("Existing build or study. Generate into a fresh directory.")
    for key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "BAYESMITH_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENBLAS_CORETYPE",
        "MAKEFLAGS",
        "MAKEFILES",
    ):
        os.environ.pop(key, None)
    jobs = str(min(4, max(1, int(cfg["max_build_jobs"]))))
    if spec.get("project"):
        snapshot(Path(spec["project"]))
    project_digest = hashlib.sha256()
    for path in sorted(Path("project").rglob("*")):
        if path.is_file():
            project_digest.update(str(path).encode() + b"\0" + digest(path).encode())

    probe: Record = {}
    if target == "openblas":
        probe = openblas(spec, jobs)
    elif target == "cublaslt":
        run([spec["nvcc"], "-std=c++17", "-O3", "benchmark.cu", "-lcublasLt", "-o", "benchmark"])
        probe = json.loads(
            run(["./benchmark", "--probe", *cfg["evaluator"]["command"][2:]], probe=True)
        )
    elif target == "model":
        build_model(cfg, jobs)
    else:
        raise ValueError("Unknown integration")
    if probe:
        native_space(cfg, target, probe)
    Path("config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    receipt = {
        "probe": probe,
        "baseline": cfg["baseline"],
        "sha256": files(cfg),
        "target": target,
        "project_sha256": project_digest.hexdigest() if spec.get("project") else None,
    }
    Path("build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with Path("PLAN.md").open("a") as plan:
        plan.write(
            "\n## Built study\n\nSee build_receipt.json for the device probe and input hashes.\n\n"
        )
        plan.write(
            "Baseline and search space after build\n\n```yaml\n"
            + yaml.safe_dump(cfg["profile"]["parameters"])
            + "```\n"
        )
    print("Build ready. Review config.yaml and build_receipt.json before running.")
    print("Baseline", cfg["baseline"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Build failed: {exc}")
