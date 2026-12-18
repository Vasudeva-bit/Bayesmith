"""Check the installed-wheel example without requiring an improvement to pass CI."""

import json
import math
import sys
from pathlib import Path


def check(bundle: Path) -> None:
    report = json.loads((bundle / "results.json").read_text())
    holdout = json.loads((bundle / "holdout.json").read_text())
    trials = [json.loads(line) for line in (bundle / "trials.jsonl").read_text().splitlines()]
    assert report["mode"] == "real"
    assert report["direction"] == "minimize"
    assert report["n_trials"] == len(trials) == 12
    assert set(report["status_counts"]) <= {"OK", "CONSTRAINT_VIOLATION", "DUPLICATE"}
    valid = [t for t in trials if t["status"] == "OK"]
    assert len(valid) > 4
    assert valid[0]["trial_id"] == 0
    assert len({tuple(sorted(t["params"].items())) for t in valid}) == len(valid)
    for trial in valid:
        errors = trial["metrics"]["validation_MAE"]
        assert len(errors) == 3
        assert all(math.isfinite(x) and x >= 0 for x in errors)
        assert math.isclose(trial["objective"], sum(errors) / 3)
        assert trial["params"]["window_length"] % trial["params"]["sp"] == 0
        assert trial["metrics"]["sktime"] == holdout["sktime"] == "0.40.1"
    assert holdout["year"] == 1960
    print("### sktime monthly forecast\n")
    print("| Configuration | Period | Window | Validation MAE | Held-out MAE |")
    print("|---|---:|---:|---:|---:|")
    for key, trial in [("baseline", valid[0]), ("best", min(valid, key=lambda t: t["objective"]))]:
        for field in ("objective", "trial_id", "params"):
            assert report[key][field] == trial[field]
        error = holdout["holdout_MAE"][key]
        assert math.isfinite(error)
        assert error >= 0
        p = trial["params"]
        print(
            f"| {key} | {p['sp']} | {p['window_length']} | {trial['objective']:.2f} | {error:.2f} |"
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
