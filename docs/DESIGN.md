# Bayesmith 1.1 design

## Generation

The CLI parses a Markdown brief with optional YAML, read-only source constants,
notes and environment facts. A validated ProblemProfile records assumptions and
open questions. Missing parameters yield a draft. The optional model receives the
reviewed brief and notes, returns a restricted JSON proposal, and fills absent
fields before local constant resolution. Explicit profile fields win. Model
parameter provenance is marked LLM-assumed. The provider key is read from the environment
for a confirmed request. Provenance records request and response hashes where
applicable. Review the bundle before sharing as it can contain paths and notes.

Gemini uses a fixed Google generateContent endpoint and `GEMINI_API_KEY`.
Other chat endpoints use `BAYESMITH_API_KEY`. Google Search is an explicit
per-request opt-in. Grounding metadata is unverified context and cannot
modify the catalog. Search is unavailable for offline and chat imports.
The default model schema excludes executable code. The explicit
`--target model` schema accepts a single benchmark source file plus structured
Make/CMake and linking preferences. Model code is untrusted. The build step
requires `--reviewed`. The fixed compiler commands use argument lists.
`--share-context` adds bounded project excerpts and environment facts only to
an explicitly approved API request.

Built-in OpenBLAS and cuBLASLt templates use local probes to resolve the
actual search space and baseline. The generated config has empty parameters
until the build succeeds. Build receipts record the probe, source copy digest
and executable inputs. Real studies check the receipt before running.
The native OpenBLAS hook stays inside the private build. Model-authored
benchmarks and target build systems still require a trusted environment.

## Decisions

The versioned catalog separates method bindings, citations, rules and evidence
status. Run `bayesmith rules lint` for consistency checks. Introspection in a
short-lived Python process checks live signatures and constructs sampler classes.
An unusable GP binding falls back to TPE. An unusable required binding stops generation.
Without Optuna installed, generation emits a warning and the runner requires installation.

Optuna 5.0.0 owns SQLite storage and ask/tell for all paths. A model or YAML
strategy can narrow the choice to a compatible backend, kernel and acquisition.
Without a proposal the planner prefers Optuna GPSampler for smooth scalar
numeric spaces up to ten dimensions, BoTorch for pairs of numeric objectives
up to 15 dimensions and multivariate TPE otherwise. Optuna GP uses its
native Matérn 5/2 kernel and logEI. The default startup count is a third
of the budget rounded down, raised to three, then capped at ten, dimensions
plus two and the budget. A specified startup count includes the baseline.
Failures can leave too few observations for model-guided sampling.

## Numeric GP candidates

For BoTorch and scikit-learn, the runner draws a seeded scrambled Sobol
pool of 512 points, maps each to its integer lattice or linear/log range,
and filters constraints and duplicates. During startup it takes the first
feasible point. Subsequently it scores up to 128 feasible points, then
enqueues the selected point in Optuna. An empty pool stops the search and
does not prove infeasibility. The explicit kernels have a separate length
scale per dimension. GP fitting and ranking run in the optimizer process.
They can be costly for large budgets and are outside evaluator timeouts.

BoTorch fits independent SingleTaskGP models to observed objectives,
negating minimized objectives internally. Scalar searches use qLogEI or
qLogNEI. For two objectives, qLogNEHVI is the default and qNEHVI is available
explicitly. Both use 64 Monte Carlo samples at q=1. The reference for each
utility is the worst observation minus 10% of its range, with the range
floored at 1e-6. It changes between proposals, so hypervolume values are
not comparable across iterations. The scikit-learn path uses the predicted
utility plus twice its standard deviation. These engineering choices are
heuristics. The [method catalog](../src/bayesmith/catalog/) lists sources.

## Evaluation

The generated runner asks for one point at a time, enqueuing the baseline first.
Optuna records actual parameter values, including stepped integers. The generator
and runner share the same limited numeric expression language. Known-invalid and duplicate points skip execution. After a skip the runner tries
up to 128 seeded random draws on the declared distributions to find an unseen
feasible point for the next proposal. Logs label these as `feasible_random`.
Three consecutive skips and another unsuccessful draw batch stop the search.
This heuristic can miss a narrow feasible region. Repeats for timing belong
inside one trial. The runner uses `--budget` as a total, including prior proposals. The build, warmups and repeats share a single trial deadline. The evaluator
and its commands share a private process group so the runner can terminate
workers at the deadline on POSIX. Workers that detach into another session
are outside this group. Commands use
argument arrays, optional taskset affinity, child-only nice and build job hints.
Users must isolate their source copies and respect job limits in custom scripts.
A build writes a temporary executable, published on success under a hash of
parameters, evaluator settings, build jobs and declared source contents. Use a
fresh bundle after changing the compiler or undeclared dependencies.

A benchmark returns one scalar or an `objectives` mapping of two named finite
numbers. After warmup, each metric uses its own median. GP pool studies and
all two-objective studies exclude failures from training. For scalar Optuna
studies the following penalty policy applies. Build errors use `BUILD_FAIL`. Other nonzero
benchmark exits use `RUNTIME_FAIL`, with `CRASH` and `SEGFAULT` for signals. Before any success
they are excluded from training. Subsequently the optimizer receives the worst
valid result shifted in the unfavorable direction by 15% of the larger of observed
range, 1% of the absolute worst value and 1e-12. This is an unvalidated heuristic.
A feasibility classifier could model failures separately in a future adapter.

## Results and limits

The SQLite study and JSONL records belong together. The runner refuses accidental
overwrites and inconsistent resumes. It checks trial IDs, parameters, values,
the study fingerprint, Optuna version, runner source and declared build inputs.
Only one runner can hold the configuration lock at a time. After Ctrl+C or
SIGTERM, `--resume` can retry a single unfinished evaluation with its recorded
parameters. A benchmark may have performed side effects before interruption.
Review them before retrying. Partial parameter draws and mismatches between
completed trials and log entries require manual recovery. Verification produces
a machine-readable `results.json` and a Markdown report. Resume may change the proposal sequence.
The trial budget counts all proposals. Wall time applies per invocation and the
runner checks the deadline between optimizer calls. Reports exclude imputed and
failed records. Two-objective reports preserve tied nondominated points,
respect each metric's direction and leave `best` null. For scalar studies,
the illustrative bootstrap resamples observed gains relative to a
fixed baseline. Different sampled configurations cannot establish significance
for the selected winner. For built scalar targets, `verify --pairs N` runs fresh comparisons in alternating order outside the study. Median gains and wins describe that workload only.

See [backend policy](adr/0001-backend-selection-and-tier-policy.md),
[introspection](adr/0002-schema-validation-and-component-introspection.md) and
[standalone modules](adr/0003-standalone-python.md).
