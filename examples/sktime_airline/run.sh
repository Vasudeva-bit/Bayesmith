#!/usr/bin/env bash
# Run with a Python environment containing Bayesmith, Optuna and requirements.txt.
set -euo pipefail
example=$(cd "$(dirname "$0")" && pwd)
out=${1:-outputs/sktime-airline}

bayesmith generate --brief "$example/brief.md" --benchmark "$example/benchmark.py" --out "$out"
cd "$out"
python run_study.py --mode real
python verify.py --mode real
python benchmark.py --holdout | tee holdout.json
cat VERIFICATION_REPORT.md
