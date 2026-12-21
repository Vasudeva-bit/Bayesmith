# Bayesmith roadmap

## 1.0 — engineer-directed experiments

The engineer specifies a tuning scope. Bayesmith generates an auditable Optuna
bundle offline or with optional model assistance. The engineer reviews, runs
and validates it. The report summarizes recorded observations. Independent
confirmation remains the engineer’s responsibility.

## 1.1 — assisted experiment design

Engineers can provide plain English to Gemini with optional search, review a
validated strategy and choose Optuna, BoTorch or scikit-learn. Studies with
two objectives report their observed Pareto front. Engineer-initiated builds
support OpenBLAS, experimental cuBLASLt and reviewed model-authored source.
The CLI can remeasure a scalar challenger against the baseline in alternating order.

## 2.0 — proposed autonomous workflow

- Discover and rank tunable scopes in a host project, including safety and cost estimates.
- Ask follow-up questions and obtain approval for the proposed experiment.
- Run isolated studies within an explicit resource budget, probe noise and recover interrupted work.
- Perform fresh interleaved ABBA/BAAB baseline and candidate measurements,
  paired analysis and held-out workload regression checks.
- Prepare evidence-backed patches for engineer review.

## Research and contributions

Compare planner recommendations against strong baselines on shared workloads.
Explore more kernels, acquisition functions, feasibility models, a runnable
SMAC adapter, higher-dimensional Pareto fronts and multi-fidelity studies. Community rule packs,
domain examples and IDE integration are welcome proposals.
