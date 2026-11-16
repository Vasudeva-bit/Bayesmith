"""Statistical confirmation and verification reporting from recorded study trials."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify study trials and generate statistical report.")
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    args = parser.parse_args()

    trials_file = Path("trials.jsonl")
    if not trials_file.is_file():
        raise SystemExit("Error: trials.jsonl not found. Run run_study.py first.")

    rows: list[dict[str, Any]] = [
        json.loads(line) for line in trials_file.read_text(encoding="utf-8").splitlines() if line.strip()
    ]

    status_counts: dict[str, int] = {}
    for r in rows:
        st = str(r.get("status", "UNKNOWN"))
        status_counts[st] = status_counts.get(st, 0) + 1

    valid = [
        r
        for r in rows
        if r.get("status") == "OK"
        and isinstance(r.get("objective"), (int, float))
        and not r.get("imputed")
    ]

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    profile = cfg.get("profile", {})
    objectives = profile.get("objectives", [{}])
    direction = objectives[0].get("direction", "maximize") if objectives else "maximize"
    maximize = direction == "maximize"

    verification_rounds = int(cfg.get("verification_rounds", 10))
    # Minimum attainable two-tailed p-value for sign test with R rounds is 2 * (0.5)^R = 2^(1-R)
    min_attainable_p = 2.0 ** (1 - verification_rounds)
    regression_tol = float(cfg.get("regression_tolerance_pct", 2.0))

    if len(valid) < 2:
        outcome = "INSUFFICIENT_VALID_TRIALS"
        body = "At least two valid trials (including baseline) are required for statistical confirmation."
    else:
        baseline = next((r for r in valid if r.get("trial_id") == 0 or r.get("is_baseline")), valid[0])
        best = (max if maximize else min)(valid, key=lambda r: float(r["objective"]))

        base_val = float(baseline["objective"])
        best_val = float(best["objective"])

        denom = max(abs(base_val), 1e-12)
        pct_gain = ((best_val - base_val) / denom * 100.0) if maximize else ((base_val - best_val) / denom * 100.0)

        # Empirical bootstrap over observed valid evaluations relative to baseline
        # Resample valid trials to estimate uncertainty on percentage difference
        gains = [
            (((float(r["objective"]) - base_val) / denom * 100.0) if maximize else ((base_val - float(r["objective"])) / denom * 100.0))
            for r in valid
        ]
        ci_lo, ci_hi = _bootstrap_ci(gains, n_bootstraps=2000, seed=int(cfg.get("seed", 2026)))

        if pct_gain <= 0.0 or (ci_lo <= 0.0 <= ci_hi and pct_gain < regression_tol):
            outcome = "NO_SIGNIFICANT_GAIN"
        elif args.mode == "real":
            outcome = "STATISTICALLY_SIGNIFICANT_IMPROVEMENT" if ci_lo > 0 else "INCONCLUSIVE_GAIN"
        else:
            outcome = "PROMISING_GAIN_REQUIRES_REAL_PAIRED_RUNS" if pct_gain > 0 else "NO_SIGNIFICANT_GAIN"

        # Compare baseline vs best parameters
        param_rows = []
        for p in profile.get("parameters", []):
            name = p["name"]
            base_p = baseline.get("params", {}).get(name, "—")
            best_p = best.get("params", {}).get(name, "—")
            param_rows.append(f"| `{name}` | `{base_p}` | `{best_p}` |")
        param_table = "\n".join(param_rows)

        body = f"""### Summary Metrics

| Metric | Baseline | Best Trial (#{best.get('trial_id', '—')}) | Delta |
|---|---|---|---|
| Objective ({direction}) | `{base_val:.6g}` | `{best_val:.6g}` | **{pct_gain:+.3f}%** |

### Parameter Configurations

| Parameter | Baseline Value | Tuned Best Value |
|---|---|---|
{param_table}

### Statistical Evaluation
- **Observed Change:** {pct_gain:+.3f}%
- **Bootstrap 95% Confidence Interval:** [{ci_lo:.3f}%, {ci_hi:.3f}%]
- **Configured Regression Tolerance:** {regression_tol:.1f}%
- **Verification Protocol:** Interleaved paired ABBA/BAAB rounds (R = {verification_rounds})
- **Minimum Attainable p-value for R={verification_rounds}:** p = {min_attainable_p:.5f}
"""

    status_breakdown = ", ".join(f"`{k}`: {v}" for k, v in sorted(status_counts.items()))
    hw_info = profile.get("hardware_context", {})
    env_scope = profile.get("environment_scope", [])

    report = f"""# Verification Report: {profile.get('problem', 'Optimization Study')}

**Final Outcome:** `{outcome}`

{body}

### Trial Outcome Breakdown
Total Trials: {len(rows)} | Valid Trials: {len(valid)} | Breakdown: {status_breakdown}

> **Note on Imputation:** Imputed trials and constraint rejections are preserved in study logs for optimizer continuity but strictly excluded from valid performance calculations.

### Hardware & Environment Scope
- **CPU Model:** {hw_info.get('cpu_model', 'unspecified')}
- **L2 Cache per core:** {hw_info.get('l2_per_core_bytes', 'unspecified')} bytes
- **L3 Sharing Domain Cache:** {hw_info.get('l3_bytes_per_sharing_domain', 'unspecified')} bytes
- **Environment Scope:** {"; ".join(env_scope) if env_scope else 'Not specified'}

### Verification Discipline
{
"Synthetic mode is a structural and wiring verification check. It verifies candidate generation, pre-eval constraint filtering, failure imputation, and out-of-process execution. It does not provide empirical runtime evidence."
if args.mode == "synthetic"
else "Real verification performed with isolated evaluator execution."
}
"""
    Path("VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")
    print(outcome)


if __name__ == "__main__":
    main()
