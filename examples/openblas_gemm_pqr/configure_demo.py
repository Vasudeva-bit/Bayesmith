"""Configure a fresh P/Q/R bundle for the independent blocked GEMM benchmark."""

import argparse
import shlex
import shutil
from pathlib import Path

import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bundle", type=Path)
parser.add_argument("--cc", default="gcc")
args = parser.parse_args()
path = args.bundle / "config.yaml"
cfg = yaml.safe_load(path.read_text())
if (
    set(cfg["baseline"]) != {"P", "Q", "R"}
    or (args.bundle / "study.db").exists()
    or cfg["evaluator"]["command"]
):
    parser.error("provide a fresh OpenBLAS example bundle")
shutil.copyfile(Path(__file__).with_name("blocked.c"), args.bundle / "blocked.c")
cfg.update(budget_trials=8, n_startup_trials=2, repeats=2, warmup=1, per_trial_timeout_seconds=60)
cfg["evaluator"].update(
    mode="build_per_trial",
    build_inputs=["blocked.c"],
    build_command=[
        *shlex.split(args.cc),
        "-std=c11",
        "-O3",
        "-DP={P}",
        "-DQ={Q}",
        "-DR={R}",
        "blocked.c",
        "-o",
        "{artifact}",
    ],
    command=["{artifact}"],
)
cfg["profile"].update(
    problem="Independent blocked GEMM demo (not OpenBLAS)",
    hardware_context={},
    environment_scope=["Single shape 401 × 521 × 601, exact output check."],
)
path.write_text(yaml.safe_dump(cfg, sort_keys=False))
with (args.bundle / "PLAN.md").open("a") as plan:
    plan.write("""
## Demo overrides

This bundle now benchmarks the bundled independent C kernel, not OpenBLAS.
It checks every element on one 401 × 521 × 601 workload. The original P/Q/R ranges
and cache filter are illustrative. The demo uses eight proposals, two startup observations,
one warmup, two timed runs and a 60-second per-trial timeout. See config.yaml for the compiler.
""")
