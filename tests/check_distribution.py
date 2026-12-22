"""Check publication artifacts without importing Bayesmith or extracting files."""

import sys
import tarfile
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
(wheel,) = root.glob("bayesmith-*.whl")
(sdist,) = root.glob("bayesmith-*.tar.gz")
with zipfile.ZipFile(wheel) as archive:
    wheel_files = set(archive.namelist())
with tarfile.open(sdist) as source:
    source_files = {p.split("/", 1)[1] for p in source.getnames() if "/" in p}

required = {
    "py.typed",
    "cli.py",
    "planner/strategy.py",
    "planner/providers.py",
    "ingest/project.py",
    "codegen/integration.py",
    "codegen/templates/build.py",
    "codegen/templates/native/openblas.c",
    "codegen/templates/native/openblas_hook.c",
    "codegen/templates/native/cublaslt.cu",
    "codegen/templates/gp_engine.py",
    "expressions.py",
    "planner/failures.py",
    "catalog/rules.yaml",
    "catalog/methods.yaml",
    "catalog/bibliography.yaml",
    *(f"backends/capabilities/{name}.yaml" for name in ("optuna", "botorch", "sklearn", "smac3")),
    *(
        f"codegen/templates/{name}.py"
        for name in ("evaluator", "run_study", "synthetic_objective", "verify")
    ),
}
for file in required:
    assert f"bayesmith/{file}" in wheel_files, file
    assert f"src/bayesmith/{file}" in source_files, file

assert any(name.endswith(".dist-info/licenses/LICENSE") for name in wheel_files)
assert {"LICENSE", "README.md", "pyproject.toml", "tests/test_generator.py"} <= source_files
for file in (
    "examples/openblas_gemm_pqr/blocked.c",
    "examples/sktime_airline/benchmark.py",
    "examples/sktime_airline/run.sh",
    "examples/sktime_airline/brief.md",
    "examples/bz2_compression/README.md",
    "examples/bz2_compression/brief.md",
    "examples/bz2_compression/notes.md",
    "examples/bz2_compression/response.json",
    "examples/bz2_compression/measurements.json",
    "examples/prose/response.json",
    "examples/authored/brief.md",
    "examples/authored/response.json",
    "examples/pareto/response.json",
    "examples/pareto/brief.md",
    "examples/pareto/benchmark.py",
):
    assert file in source_files, file
    assert f"bayesmith/{file}" in wheel_files, file
for file in wheel_files | source_files:
    assert not {".venv", "outputs", "__pycache__", "study.db", "trials.jsonl"} & set(
        Path(file).parts
    ), file
print(f"Checked {wheel.name} and {sdist.name}")
