# Bayesmith roadmap

## 1.0 — engineer-directed experiments

The engineer specifies a tuning scope. Bayesmith generates an auditable Optuna
bundle offline or with optional model assistance. The engineer reviews, runs
and validates it. The report summarizes recorded observations. Independent
confirmation remains the engineer’s responsibility.

## 2.0 — proposed autonomous workflow

- Discover and rank tunable scopes in a host project, including safety and cost estimates.
- Ask follow-up questions and obtain approval for the proposed experiment.
- Run isolated studies within an explicit resource budget, probe noise and recover interrupted work.
- Perform fresh interleaved ABBA/BAAB baseline and candidate measurements,
  paired analysis and held-out workload regression checks.
- Prepare evidence-backed patches for engineer review.

## Research and contributions

Compare planner recommendations against strong baselines on shared workloads.
Explore more kernels, acquisition functions, feasibility models, BoTorch and
SMAC adapters, multi-objective and multi-fidelity studies. Community rule packs,
domain examples and IDE integration are welcome proposals.
