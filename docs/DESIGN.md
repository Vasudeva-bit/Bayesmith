# Bayesmith 1.0 design

## Generation

The CLI parses a Markdown brief with optional YAML, read-only source constants,
notes and environment facts. A validated ProblemProfile records assumptions and
open questions. Missing parameters yield a draft. The optional model receives the
reviewed brief and notes, returns a restricted JSON proposal, and fills absent
fields before local constant resolution. Explicit profile fields win. Model
parameter provenance is marked LLM-assumed. The API key is read from the environment
for a confirmed request. Provenance records request and response hashes where
applicable. Review the bundle before sharing as it can contain paths and notes.

## Decisions

The versioned catalog separates method bindings, citations, rules and evidence
status. Run `bayesmith rules lint` for consistency checks. Introspection in a
short-lived Python process checks live signatures and constructs sampler classes.
An unusable GP binding falls back to TPE. An unusable required binding stops generation.
Without Optuna installed, generation emits a warning and the runner requires installation.

Optuna 5.0.0 is the runnable backend. A smooth numeric profile of one to ten
dimensions selects GPSampler with its built-in Matérn 5/2 ARD kernel and log expected
improvement. Other profiles use multivariate TPE. The dimensional cutoff is a
heuristic. Startup observations include the baseline. The target is the minimum
of ten, dimensions plus two and one third of the budget rounded down, with a
floor of one. Infeasible proposals and failures can leave too few observations
for model-guided sampling. Increase the budget or tighten the search space.

## Evaluation

The generated runner asks for one point at a time, enqueuing the baseline first.
Optuna records actual parameter values, including stepped integers. The generator
and runner share the same limited numeric expression language. Known-invalid and duplicate points skip execution. After a skip the runner tries
up to 128 seeded random draws on the declared distributions to find an unseen
feasible point for the next proposal. Logs label these as `feasible_random`.
Three consecutive skips and another unsuccessful draw batch stop the search.
This heuristic can miss a narrow feasible region. Repeats for timing belong
inside one trial. The runner uses `--budget` as a total, including prior proposals. The evaluator and its child commands share a process group
so the runner can terminate them at the trial deadline on POSIX. Commands use
argument arrays, optional taskset affinity, child-only nice and build job hints.
Users must isolate their source copies and respect job limits in custom scripts.
A build writes a temporary executable, published on success under a hash of
parameters, evaluator settings, build jobs and declared source contents. Use a
fresh bundle after changing the compiler or undeclared dependencies.

The benchmark supplies one correctness-checked scalar per invocation. After
warmup, the median is used. Failures retain their status. Before any success
they are excluded from training. Subsequently the optimizer receives the worst
valid result shifted in the unfavorable direction by 15% of the larger of observed
range, 1% of the absolute worst value and 1e-12. This is an unvalidated heuristic.
A feasibility classifier could model failures separately in a future adapter.

## Results and limits

The SQLite study and JSONL records belong together. The runner refuses accidental
overwrites and inconsistent resumes. It checks trial IDs, parameters, values,
the study fingerprint, Optuna version, runner source and declared build inputs.
An interrupted write can still require manual recovery. Verification produces
a machine-readable `results.json` and a Markdown report. Resume may change the proposal sequence.
The trial budget counts all proposals. Wall time applies per invocation and the
runner checks the deadline between optimizer calls. Reports exclude imputed and
failed records. The illustrative bootstrap resamples observed gains relative to a
fixed baseline. Different sampled configurations cannot establish significance
for the selected winner. Fresh paired measurements are planned.

See [backend policy](adr/0001-backend-selection-and-tier-policy.md),
[introspection](adr/0002-schema-validation-and-component-introspection.md) and
[standalone modules](adr/0003-standalone-python.md).
