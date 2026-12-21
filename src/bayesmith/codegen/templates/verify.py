"""Descriptive reporting from recorded study trials."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml


def _bootstrap_ci(
    values: list[float], n_bootstraps: int = 2000, seed: int = 2026
) -> tuple[float, float]:
    """Compute empirical 95% bootstrap confidence interval."""
    if len(values) < 2:
        val = values[0] if values else 0.0
        return val, val
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_bootstraps):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = int(0.025 * n_bootstraps)
    hi_idx = int(0.975 * n_bootstraps)
    return means[lo_idx], means[hi_idx]


def report_pareto(
    rows: list[dict[str, Any]], objectives: list[dict[str, Any]], counts: dict[str, int], mode: str
) -> None:
    """Sort the two costs and keep all tied nondominated observations."""
    names = [o["name"] for o in objectives]
    directions = [o["direction"] for o in objectives]
    valid = []
    for row in rows:
        if (
            row["direction"] != "multi"
            or row.get("objective_names") != names
            or row.get("directions") != directions
        ):
            raise SystemExit("Objectives changed since study")
        if row["status"] != "OK" or row.get("imputed"):
            continue
        values = row.get("objectives")
        if (
            not isinstance(values, dict)
            or set(values) != set(names)
            or not all(type(v) in (float, int) and math.isfinite(v) for v in values.values())
        ):
            raise SystemExit(f"Corrupt objectives for trial {row['trial_id']}")
        valid.append({key: row[key] for key in ("trial_id", "params", "objectives")})

    def costs(entry: dict[str, Any]) -> tuple[float, ...]:
        return tuple(
            entry["objectives"][name] * (1 if direction == "minimize" else -1)
            for name, direction in zip(names, directions, strict=True)
        )

    front = []
    previous = None
    best_second = math.inf
    for entry in sorted(valid, key=costs):
        pair = costs(entry)
        if pair[1] < best_second or pair == previous:
            front.append(entry)
            best_second = pair[1]
            previous = pair
    baseline = next((r for r in valid if r["trial_id"] == 0), None)
    outcome = (
        "OBSERVED_PARETO_FRONT" if baseline and len(valid) > 1 else "INSUFFICIENT_VALID_TRIALS"
    )
    result = {
        "mode": mode,
        "outcome": outcome,
        "objectives": objectives,
        "baseline": baseline,
        "best": None,
        "pareto_front": front,
        "n_trials": len(rows),
        "status_counts": counts,
    }
    report = [
        f"# Observed Pareto front ({mode})",
        "",
        outcome,
        "",
        "These are observed tradeoffs. Repeat measurements independently before selecting a configuration.",
        "Synthetic objectives are illustrative only." if mode == "synthetic" else "",
        "",
        f"Baseline: {json.dumps(baseline)}",
        "",
        f"| Trial | Parameters | {names[0]} ({directions[0]}) | {names[1]} ({directions[1]}) |",
        "|---|---|---|---|",
    ]
    for row in front:
        vals = row["objectives"]
        report.append(
            f"| {row['trial_id']} | {json.dumps(row['params'])} | {vals[names[0]]:.6g} | {vals[names[1]]:.6g} |"
        )
    Path("VERIFICATION_REPORT.md").write_text("\n".join(report) + "\n")
    Path("results.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(outcome)


def paired(
    cfg: dict[str, Any],
    baseline: dict[str, Any],
    challenger: dict[str, Any],
    count: int,
    maximize: bool,
) -> dict[str, Any]:
    """Remeasure outside the study, alternating which configuration goes first."""
    import fcntl

    if TYPE_CHECKING:
        from bayesmith.codegen.templates.run_study import check_baseline, invoke, valid
    else:
        from run_study import check_baseline, invoke, valid
    points = {"baseline": baseline["params"], "candidate": challenger["params"]}
    if points["baseline"] != cfg["baseline"]:
        raise SystemExit("Baseline changed since study")
    profile = cfg["profile"]
    for point in points.values():
        check_baseline(profile["parameters"], point)
        if not valid(point, profile.get("pre_eval_constraints", []), cfg["constraint_environment"]):
            raise SystemExit("Candidate violates constraints")
    pairs = []
    gains = []
    with Path("config.yaml").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Study in progress.") from None
        for i in range(count):
            values = {}
            for key in list(points) if i % 2 == 0 else list(reversed(points)):
                row = invoke(
                    points[key],
                    0 if key == "baseline" else challenger["trial_id"],
                    cfg["seed"] + i,
                    False,
                    min(cfg["per_trial_timeout_seconds"], 86400),
                )
                if row.get("status") != "OK":
                    raise SystemExit(
                        f"Fresh {key} failed: {row.get('error_message', row.get('status'))}"
                    )
                values[key] = row["objective"]
            pairs.append(values)
            gains.append((values["candidate"] - values["baseline"]) * (1 if maximize else -1))
    return {
        "candidate": points["candidate"],
        "pairs": pairs,
        "median_gain": statistics.median(gains),
        "wins": sum(g > 0 for g in gains),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify study trials and generate statistical report."
    )
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--pairs", type=int, default=0)
    args = parser.parse_args()

    trials_file = Path("trials.jsonl")
    if not trials_file.is_file():
        raise SystemExit("Error: trials.jsonl not found. Run run_study.py first.")

    rows: list[dict[str, Any]] = []
    required = {"trial_id", "mode", "study_hash", "status", "sampler", "params", "direction"}
    for number, line in enumerate(trials_file.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError:
            raise SystemExit(f"Corrupt trials.jsonl at line {number}") from None
        if (
            not isinstance(row, dict)
            or not required.issubset(row)
            or not isinstance(row["params"], dict)
            or not isinstance(row["study_hash"], str)
        ):
            raise SystemExit(f"Corrupt trials.jsonl at line {number}")
        rows.append(row)

    if not rows or any(r.get("mode") != args.mode for r in rows):
        raise SystemExit("No trials or study mode mismatch. Check --mode.")
    if len({r["study_hash"] for r in rows}) != 1 or any(
        r["trial_id"] != i for i, r in enumerate(rows)
    ):
        raise SystemExit("Mixed or incomplete trial log")
    status_counts: dict[str, int] = {}
    for r in rows:
        st = str(r.get("status", "UNKNOWN"))
        status_counts[st] = status_counts.get(st, 0) + 1

    valid = [
        r
        for r in rows
        if r.get("status") == "OK"
        and type(r.get("objective")) in (int, float)
        and math.isfinite(r["objective"])
        and not r.get("imputed")
    ]

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    profile = cfg.get("profile", {})
    objectives = profile.get("objectives", [{}])
    if args.pairs and (
        not 1 <= args.pairs <= 50
        or args.mode != "real"
        or len(objectives) != 1
        or not cfg.get("integration")
    ):
        raise SystemExit(
            "--pairs requires a built single-objective real integration and 1-50 pairs"
        )
    if args.mode == "real" and cfg.get("integration"):
        if TYPE_CHECKING:
            from bayesmith.codegen.templates.build import check_build
        else:
            from build import check_build
        check_build(cfg)
    if len(objectives) == 2:
        report_pareto(rows, objectives, status_counts, args.mode)
        return
    direction = objectives[0].get("direction", "maximize") if objectives else "maximize"
    maximize = direction == "maximize"

    if any(r.get("direction") != direction for r in rows):
        raise SystemExit("Objective direction changed since study")
    baseline = next((r for r in valid if r["trial_id"] == 0), None)
    result: dict[str, Any] = {
        "mode": args.mode,
        "direction": direction,
        "objective": objectives[0]["name"] if args.mode == "real" else "synthetic_score",
        "n_trials": len(rows),
        "status_counts": status_counts,
        "baseline": None,
        "best": None,
    }
    if len(valid) < 2 or baseline is None:
        outcome = "INSUFFICIENT_VALID_TRIALS"
        body = "A valid baseline and another valid trial are required for comparison."
    else:
        best = (max if maximize else min)(valid, key=lambda r: r["objective"])
        for label, row in (("baseline", baseline), ("best", best)):
            result[label] = {key: row[key] for key in ("trial_id", "params", "objective")}
        base_val = float(baseline["objective"])
        best_val = float(best["objective"])
        delta = (best_val - base_val) * (1 if maximize else -1)
        relative = (
            f"{delta / base_val:+.3%}" if base_val > 0 else "omitted for nonpositive baseline"
        )
        gains = [(r["objective"] - base_val) * (1 if maximize else -1) for r in valid]
        ci_lo, ci_hi = _bootstrap_ci(gains, seed=int(cfg["seed"]))
        outcome = "OBSERVED_GAIN_REQUIRES_CONFIRMATION" if delta > 0 else "NO_OBSERVED_GAIN"

        # Compare baseline vs best parameters
        param_rows = []
        for p in profile.get("parameters", []):
            name = p["name"]
            base_p = baseline.get("params", {}).get(name, "—")
            best_p = best.get("params", {}).get(name, "—")
            param_rows.append(f"| `{name}` | `{base_p}` | `{best_p}` |")
        param_table = "\n".join(param_rows)

        body = f"""### Summary Metrics

| Metric | Baseline | Best Trial (#{best.get("trial_id", "—")}) | Gain in objective units |
|---|---|---|---|
| {objectives[0]["name"] if args.mode == "real" else "Synthetic score"} ({direction}) | `{base_val:.6g}` | `{best_val:.6g}` | **{delta:+.6g}** |

### Parameter Configurations

| Parameter | Baseline Value | Tuned Best Value |
|---|---|---|
{param_table}

### Descriptive summary
- Relative improvement is {relative}.
- Illustrative 95% bootstrap interval for the mean gain across valid trials in objective units is [{ci_lo:.6g}, {ci_hi:.6g}].
"""

    status_breakdown = ", ".join(f"`{k}`: {v}" for k, v in sorted(status_counts.items()))
    hw_info = profile.get("hardware_context", {})
    env_scope = profile.get("environment_scope", [])

    report = f"""# Verification Report: {profile.get("problem", "Optimization Study")}

**Mode** `{args.mode}` • **Sampler** `{rows[0]["sampler"]}`

**Outcome** `{outcome}`

{body}

### Trial Outcome Breakdown
Total Trials: {len(rows)} | Valid Trials: {len(valid)} | Breakdown: {status_breakdown}

> **Note on Imputation:** Imputed trials and constraint rejections are preserved in study logs for optimizer continuity but strictly excluded from valid performance calculations.

### Hardware & Environment Scope
- **CPU Model:** {hw_info.get("cpu_model") or "unspecified"}
- **L2 Cache per core:** {hw_info.get("l2_per_core_bytes") or "unspecified"} bytes
- **L3 Sharing Domain Cache:** {hw_info.get("l3_bytes_per_sharing_domain") or "unspecified"} bytes
- **Environment Scope:** {"; ".join(env_scope) if env_scope else "Not specified"}

### Verification Discipline
Bootstrap resampling of observed trials is an illustrative structural check.
Adaptive trials are different configurations. The interval does not measure uncertainty
in the selected winner or establish statistical significance. No fresh evaluations or
paired rounds were performed during this report.
{
        "Synthetic mode is a structural and wiring verification check. It verifies candidate generation, pre-eval constraint filtering, failure imputation, and out-of-process execution. It does not provide empirical runtime evidence."
        if args.mode == "synthetic"
        else "Repeat the real benchmark independently before adopting a configuration."
    }
"""
    if args.pairs:
        if baseline is None or len(valid) < 2:
            raise SystemExit("Need a valid baseline and a valid challenger for fresh pairs.")
        challenger = (max if maximize else min)(
            (r for r in valid if r["trial_id"] != 0), key=lambda r: r["objective"]
        )
        confirmation = paired(cfg, baseline, challenger, args.pairs, maximize)
        result["search_outcome"] = outcome
        if confirmation["median_gain"] > 0 and confirmation["wins"] > args.pairs / 2:
            outcome = "POSITIVE_MEDIAN_IN_FRESH_PAIRS"
        else:
            outcome = "NO_CONSISTENT_GAIN_IN_FRESH_PAIRS"
        result["confirmation"] = confirmation
        report = (
            report.split("### Verification Discipline")[0].replace(
                "**Outcome**", "**Search outcome**"
            )
            + f"""### Fresh alternating pairs

**Fresh outcome** {outcome}

Compared the baseline with trial {challenger["trial_id"]} at {confirmation["candidate"]}.
The challenger won {confirmation["wins"]} of {args.pairs} pairs.
Median improvement in objective units was {confirmation["median_gain"]:.6g}.
These are fresh measurements on the same workload. Check held-out workloads before adoption.
"""
        )
    Path("VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")
    result["outcome"] = outcome
    Path("results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(outcome)


if __name__ == "__main__":
    main()
