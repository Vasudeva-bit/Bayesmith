"""Forecasting workload only. Bayesmith supplies the optimizer and study storage."""

import json
import math
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from sktime import __version__  # noqa: E402
from sktime.datasets import load_airline  # noqa: E402
from sktime.forecasting.naive import NaiveForecaster  # noqa: E402


def score(series, params, cutoff):
    test = series.iloc[cutoff : cutoff + 12]
    model = NaiveForecaster(strategy="mean", **params)
    model.fit(series.iloc[:cutoff])
    pred = model.predict(fh=list(range(1, 13)))
    if len(test) != 12 or not pred.index.equals(test.index) or not all(map(math.isfinite, pred)):
        raise ValueError("Invalid forecast")
    return float((test - pred).abs().mean())


def main():
    series = load_airline()
    if len(series) != 144:
        raise ValueError("Unexpected airline data")
    if sys.argv[1] == "--holdout":
        results = json.loads(Path("results.json").read_text())
        if (
            results["mode"] != "real"
            or results["objective"] != "validation_MAE"
            or not results["best"]
        ):
            raise SystemExit("Run a real study and verify it before testing the holdout.")
        scores = {k: score(series, results[k]["params"], 132) for k in ("baseline", "best")}
        print(json.dumps({"year": 1960, "holdout_MAE": scores, "sktime": __version__}))
        return
    params = json.loads(sys.argv[1])
    training = series.iloc[:132]
    errors = [score(training, params, end) for end in (96, 108, 120)]
    print(
        json.dumps(
            {
                "objective": sum(errors) / len(errors),
                "metrics": {"validation_MAE": errors, "sktime": __version__},
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
