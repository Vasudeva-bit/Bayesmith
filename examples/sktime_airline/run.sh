#!/usr/bin/env bash
# Run with a Python environment containing Bayesmith, Optuna and requirements.txt.
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
out=${1:-outputs/sktime-airline}

py=${BAYESMITH_PYTHON:-python}
"$py" -m bayesmith.cli generate --brief "$example/brief.md" --benchmark "$example/benchmark.py" --out "$out"
cd "$out"
"$py" run_study.py --mode real
"$py" verify.py --mode real
"$py" benchmark.py --holdout | tee holdout.json
cat VERIFICATION_REPORT.md
