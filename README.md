# Bayesmith 1.1

Turn an engineer’s tuning brief into a standalone Bayesian optimization experiment.
You specify what can change, what counts as correct, and what to measure.
Bayesmith generates a plan with citations, an editable configuration, a resumable
Optuna study, an evaluator and a report script. You review and run them.

[Plan from plain English](#plan-from-plain-english-with-gemini) ·
[Try two objectives offline](#try-two-objectives-offline) ·
[Compare backends](#what-the-planner-chooses)

## Install from GitHub and run a real study

Start in an empty directory on Linux or WSL with Python 3.12 and Bash.
The [v1.1.0 release](https://github.com/Vasudeva-bit/Bayesmith/releases/tag/v1.1.0)
includes a wheel with the CLI, examples and harness templates. These commands
need no checkout, API key or Python code of your own.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'bayesmith[optuna,llm] @ https://github.com/Vasudeva-bit/Bayesmith/releases/download/v1.1.0/bayesmith-1.1.0-py3-none-any.whl' 'sktime==0.40.1'
bayesmith --version
bayesmith demo sktime
```

The demo tunes the seasonal period and trailing window of an sktime
forecaster. It runs 12 proposals, then compares the selected settings with
the baseline on a held-out year. Read `outputs/sktime-airline/holdout.json`
and `outputs/sktime-airline/VERIFICATION_REPORT.md`. Lower mean absolute
error is better. Repeat with `bayesmith demo sktime --out outputs/second-run`.

For a different workload, omit `'sktime==0.40.1'` during installation.
Use `bayesmith example list` and `bayesmith example copy sktime_airline --out .`
to inspect the bundled examples. [Adapting to another project](#adapt-this-to-another-project)
explains what your own benchmark must provide.

### Run with Docker

The Linux amd64 image includes CPU PyTorch, BoTorch, scikit-learn, the model client and the forecasting dependencies. Run this from
an empty directory to retain the reports on the host. After pulling the image,
the demo works offline.

```sh
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  ghcr.io/vasudeva-bit/bayesmith:1.1.0 demo sktime
```

## Develop from a checkout

Python 3.10+ on Linux or WSL is the target. From this checkout,
use a fresh virtual environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[optuna]'
bayesmith --version
bayesmith example list
bayesmith validate-brief --brief examples/openblas_gemm_pqr/brief.md
bayesmith generate --brief examples/openblas_gemm_pqr/brief.md \
  --code examples/openblas_gemm_pqr/fixtures --out outputs/gemm-harness
cat outputs/gemm-harness/PLAN.md
bayesmith check-harness outputs/gemm-harness
```

The repository ignores `outputs/`. Keep each study in its own directory there.
Generated bundles are standalone snapshots. Generate into a new directory after
upgrading Bayesmith to use new runner features. Keep existing studies intact.

The smoke check runs up to five synthetic trials in a temporary copy. Repeating
it starts over. To keep results and run up to 200 total proposals, use the
following commands from the repository root. The fixed hard cap stays in place.

```sh
(
  cd outputs/gemm-harness &&
  python run_study.py --mode synthetic --budget 200 --resume &&
  python verify.py --mode synthetic &&
  cat VERIFICATION_REPORT.md
)
```

Use a higher `--budget` with `--resume` to extend a study. This overrides the total
for one invocation. Invalid and duplicate proposals count toward the budget but skip
evaluation. After a skip the runner tries to find a fresh feasible point. A synthetic score gain
demonstrates the search process and says nothing about actual GEMM throughput.

## Tune a real Python library with sktime

The [airline example](examples/sktime_airline/) tunes forecast accuracy. It uses
[sktime’s NaiveForecaster](https://www.sktime.net/docs/api-reference/sktimeforecastingnaivenaiveforecaster/)
with the mean strategy on the [bundled airline series](https://www.sktime.net/docs/api-reference/sktimedatasetsload-airline/).
The engineer identifies two knobs, the seasonal period and the trailing window.
Bayesmith handles the search, constraints, trial records and selection.

If you installed the release above, `bayesmith demo sktime` already runs
this example. To run from the repository root instead, use a separate
Python 3.12 environment.

```sh
python3.12 -m venv outputs/forecast-env
(
  . outputs/forecast-env/bin/activate &&
  python -m pip install '.[optuna]' -r examples/sktime_airline/requirements.txt &&
  bash examples/sktime_airline/run.sh
)
```

The script creates a fresh bundle under `outputs/sktime-airline/`. Pass a different
output directory as its first argument to repeat the experiment. It evaluates
12 proposals against three expanding training windows, each followed by a year
of validation. Lower mean absolute error (MAE) is better. The benchmark then
compares the baseline and selected configuration on 1960, which was excluded
from selection. Keep that final year out of further tuning decisions.

- `results.json` records the baseline, winner, scores, direction and trial counts.
- `holdout.json` records the independent comparison for this example.
- `trials.jsonl` records the three validation errors, proposal source and status.
- `VERIFICATION_REPORT.md` summarizes the search. An improvement is never required.

The [GitHub Actions workflow](.github/workflows/sktime.yml) runs on pushes, pull
requests and manual dispatch. It checks the scores and selected parameters,
publishes a job summary and saves an artifact. It requires no API key.

### Adapt this to another project

Copy the example’s [brief](examples/sktime_airline/brief.md) and
[benchmark](examples/sktime_airline/benchmark.py). Describe your knobs, valid
bounds, objective and baseline. The benchmark is the small piece that knows how
to call your library. It reads a JSON object from `sys.argv[1]`, checks the result
and prints a finite number or a JSON object such as
`{"objective": 4.21, "metrics": {"unit": "ms"}}` on its final line.
For incorrect output print `{"status": "CORRECTNESS_FAIL"}`. Only supply trusted
scripts. Generation copies the script without executing it. Install dependencies
in the environment used to run the study. Package any required helpers separately.

```sh
bayesmith generate --brief my/brief.md --benchmark my/measure.py --out outputs/my-study
cd outputs/my-study
cat PLAN.md
python run_study.py --mode real --budget 20
python verify.py --mode real
```

The Python adapter defaults to one measurement without warmup for deterministic
objectives. For hardware timing, configure warmup, repeated measurements and
CPU affinity before running. Keep the machine, workload and thread limits fixed.
Validate selected settings on the target hardware. Shared CI timings can vary.

## Talk demo with a real compiler

After the quickstart, use GCC to benchmark the bundled blocked matrix multiply.
The example helper copies the C source into the fresh harness and configures eight
proposals. Review its commands before running.

```sh
bayesmith generate --brief examples/openblas_gemm_pqr/brief.md \
  --code examples/openblas_gemm_pqr/fixtures --out outputs/gemm-real
python examples/openblas_gemm_pqr/configure_demo.py outputs/gemm-real
cd outputs/gemm-real
cat config.yaml
python run_study.py --mode real
python verify.py --mode real
cat VERIFICATION_REPORT.md
```

Show the P/Q/R baseline and cache constraint in `PLAN.md`, then compare rejected
proposals in `trials.jsonl` with the compiled binaries under `build_cache/`.
Each timed run checks every output element. The report shows the best **observed**
valid configuration. Independent repeats and held-out shapes are still needed.

This small single-precision C kernel is independent of OpenBLAS. The example’s
historical PR table describes its authors’ setup. The fixtures, bounds, and panel
limit are illustrative. Confirm precision, buffer limits, topology and correctness
before adapting them to a library.

## Plan from plain English with Gemini

Describe the scope you already identified. Include the knobs, valid ranges,
baseline, correctness checks, measurement noise and budget when known.
The default planner stays offline. `--provider gemini` enables a reviewed
[Gemini API](https://ai.google.dev/api/generate-content) request. Get a key
from [Google AI Studio](https://aistudio.google.com/apikey). Availability,
quotas and charges depend on the model and account.

The following example works from a clean directory after installing the
release. It uses the packaged sktime workload so you can test a model-generated
plan without writing a benchmark. The key stays out of shell history in Bash.

```sh
bayesmith example copy sktime_airline
read -rsp 'Gemini API key: ' GEMINI_API_KEY && export GEMINI_API_KEY
echo
bayesmith generate --provider gemini --backend optuna --max-trials 12 \
  --prompt 'Tune sktime NaiveForecaster with the mean strategy. Minimize validation_MAE. Use exactly two parameters. sp is categorical with choices 1, 3, 6, 12 and baseline 1. window_length ranges from 12 to 60 in steps of 6 with baseline 36. Require window_length % sp == 0. Use TPE and at most 12 proposals. Reserve 1960 for the holdout.' \
  --benchmark sktime_airline/benchmark.py --out outputs/forecast-plan
unset GEMINI_API_KEY
cat outputs/forecast-plan/PLAN.md
cat outputs/forecast-plan/config.yaml
```

Confirm the names, baseline, legal ranges, objective and trial budget before
running the study. Model proposals can be wrong. Keep study directories separate.

```sh
(
  cd outputs/forecast-plan &&
  python run_study.py --mode real &&
  python verify.py --mode real &&
  python benchmark.py --holdout
)
```

- Use `--prompt -` to enter the scope at the terminal, or `--brief FILE` for longer text and YAML. Supply exactly one input. The existing rule-only path still understands simple parameter declarations offline.
- The default model is `gemini-3.1-flash-lite`. Override it with `--model MODEL_ID`. Review the exact request before confirming. The model receives the brief, notes, schema and backend preference. Scanned files, environment files and benchmark scripts stay local.
- `--research` explicitly enables [Google Search grounding](https://ai.google.dev/gemini-api/docs/google-search) for a compatible Gemini model. Queries can expose details from the request and may cost extra. A model might return no sources. Inspect `retrieved_sources` in `provenance.json`. Web results never register executable methods. Incompatible requests fail without retrying.
- `--max-trials N` caps the initial generated budget even if a model suggests more. It does not increase a smaller budget. You can later revise it deliberately in the runner.
- With no `--benchmark`, the generator still creates a synthetic study. To evaluate a new target, supply a trusted benchmark or configure a command in `config.yaml`. A language model cannot establish your correctness check or the fastest configuration from prose alone.

### Try two objectives offline

The zlib example ships with a sample model response and a small benchmark.
It searches compression levels, checks round trips, and minimizes both bytes
and elapsed nanoseconds. For CPU-only Linux, you can install CPU PyTorch
first to avoid a large GPU dependency download.

```sh
python -m pip install 'torch>=2.5' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'bayesmith[botorch] @ https://github.com/Vasudeva-bit/Bayesmith/releases/download/v1.1.0/bayesmith-1.1.0-py3-none-any.whl'
bayesmith example copy pareto
bayesmith generate --brief pareto/brief.md --llm-json pareto/response.json \
  --local-only --benchmark pareto/benchmark.py --out outputs/compression
cat outputs/compression/PLAN.md
(
  cd outputs/compression &&
  python run_study.py --mode real &&
  python verify.py --mode real &&
  cat VERIFICATION_REPORT.md
)
```

The benchmark prints a JSON object such as
`{"objectives":{"bytes":13800,"time_ns":1250000}}` on its last line.
Both names must match the brief. The report keeps each measured configuration
for which no other configuration is at least as good on both metrics and
strictly better on one. See `pareto_front` in `results.json`. The `best` field
is null because choosing a point depends on your tradeoff. Repeat timing on
your target hardware. The tiny search space is for demonstration.

### Offline JSON and other model APIs


A model can translate prose into parameter ranges, objectives, constraints,
landscape, trial budget and questions. The CLI validates the response. Explicit YAML
fields take precedence. The model cannot provide executable code or select arbitrary
framework imports. The harness runs without API access.

For a talk without network access, try the included prose and example model response.
Use the exported prompt with your preferred model to replace the sample JSON.

```sh
mkdir -p outputs
bayesmith prompt --brief examples/prose/brief.md > outputs/prompt.txt
bayesmith generate --brief examples/prose/brief.md --planner llm --local-only \
  --llm-json examples/prose/response.json --out outputs/prose-study
bayesmith check-harness outputs/prose-study
```

For a live OpenAI-compatible Chat Completions endpoint, install the optional client
and set `MODEL`, `CHAT_URL` (full endpoint URL), and, if required, `BAYESMITH_API_KEY`
in your environment. Use a trusted provider. Review the complete request before
confirming. Only the brief, optional notes, instructions, schema and model name go
in the body. Remove sensitive material from those files first. The client accepts
HTTPS or loopback HTTP, disables redirects, and sends the key as a bearer token.
`--local-only` blocks API calls.

```sh
python -m pip install -e '.[optuna,llm]'
bayesmith generate --brief examples/prose/brief.md --planner llm \
  --model "$MODEL" --endpoint "$CHAT_URL" --out outputs/api-study
```

## Brief format

Provide a Markdown problem statement with optional sections for `Problem`, `Black-box nature`, `Hardware / environment`, `Constraints`, `Validity`, and `Notes from engineers`. A fenced YAML block is the authoritative structured profile. It can define parameters, objective direction, pre-evaluation expressions, hardware cache topology, workloads, failure modes, budgets, assumptions and questions. Natural language extraction is deliberately conservative; missing information becomes a visible assumption/question.

```yaml
problem: compiler flag tuning
parameters:
  - {name: unroll, type: stepped_integer, bounds: [1, 32], step: 1, baseline: 4}
pre_eval_constraints:
  - {name: safe, expression: "unroll <= 16", rationale: "known compiler limit"}
objectives: [{name: runtime_ms, direction: minimize}]
budget_trials: 40
failure_modes: [{mode: timeout, behavior: rare}]
validity_oracle: "Compare output with reference data at a declared tolerance."
```

Input code is read-only. Numeric constants are scanned from files up to 1 MB, with common generated/vendor directories skipped. Code constants are scanned with line numbers and file provenance, matching parameters to resolve baseline values and source references. Notes are retained as scope context; environment YAML fills hardware context facts with topological validation (per-domain vs aggregate cache sizes). Pass `--interactive` to prompt for clarification on open questions before generating.

## What the planner chooses

A brief or model response can specify a `strategy`. Explicit YAML fields
take precedence over model suggestions. Use `--backend` to require a particular
backend. Bayesmith rejects incompatible choices before writing a bundle.
Check `PLAN.md` for the selected method, rationale, evidence and fallback,
and `config.yaml` for the actual settings. Use `bayesmith inspect-backends`
to see which optional libraries are available.

| Backend | Search space | Surrogate and acquisition | Install extra |
|---|---|---|---|
| `optuna` | Mixed, discrete or numeric, one or two objectives | Multivariate TPE, no separate GP kernel | `optuna` |
| `optuna` | Numeric, one objective | GPSampler with Matérn 5/2 ARD and logEI | `gp` |
| `sklearn` | 1–15 numeric dimensions, one objective | GaussianProcessRegressor with learned white noise and UCB | `sklearn` |
| `botorch` | 1–15 numeric dimensions, one objective | SingleTaskGP with qLogEI or noisy qLogNEI | `botorch` |
| `botorch` | 1–15 numeric dimensions, two objectives | Independent GPs with qLogNEHVI or explicit qNEHVI | `botorch` |

The last three rows accept `matern52`, `matern32` or `rbf` kernels.
For example, a noisy single-objective brief can include this YAML field.

```yaml
strategy: {backend: botorch, surrogate: gp, kernel: matern32, acquisition: qLogNEI, startup_trials: 4}
```

Without a strategy, smooth numeric scalar problems up to ten dimensions
prefer Optuna GP. Two numeric objectives up to 15 dimensions prefer BoTorch.
Other profiles use Optuna TPE. SMAC3 is inspection-only. All runners use
Optuna for storage and evaluate one candidate at a time. A fresh study can
select TPE with `--use-catalog-fallback`. A study cannot change samplers on resume.

For two competing metrics the default BoTorch choice is qLogNEHVI for
numerical stability. Hypervolume acquisitions do not apply to a scalar
objective. The GP engines rank a bounded pool of feasible candidates.
The selections and budgets are heuristics. They do not certify the best
kernel, fewest trials or an improvement. See the [BoTorch acquisition
reference](https://botorch.readthedocs.io/en/stable/acquisition.html),
[scikit-learn GP guide](https://scikit-learn.org/stable/modules/gaussian_process.html)
and [design notes](docs/DESIGN.md).
A brief without parameters produces a draft on the default offline path.

The method catalog distinguishes `established`, `heuristic`, and `hypothesis`; `bayesmith rules lint` checks reference and rationale integrity. Read [docs/DESIGN.md](docs/DESIGN.md) and [ADR 0001](docs/adr/0001-backend-selection-and-tier-policy.md) for implementation boundaries.

## Generated bundle and safety

`PLAN.md`, `provenance.json`, and `config.yaml` make recommendations and assumptions reviewable. The runner
checks analytical constraints before any build, including the baseline. It records
failures and excludes imputed results from comparisons. Real benchmarks supply the
measurements and correctness check. See the generated README for argument placeholders,
parameter mappings, caching, and how to increase the budget with `--resume`.
Run only trusted bundles and commands inside an isolated workspace. Subprocesses
inherit your permissions. The timeout and job settings do not provide sandboxing.

`verify.py` summarizes the trial log. Its bootstrap describes the mean across
observations. It cannot demonstrate a significant improvement for the selected
winner. Paired verification and automated discovery are on the [roadmap](ROADMAP.md).

## Examples

- `examples/pareto/` supplies a two-objective zlib benchmark and offline proposal.
- `examples/sktime_airline/` tunes a seasonal forecast and checks a held-out year.

- `examples/prose/` contains a worker-pool brief and illustrative offline JSON response.

- `examples/openblas_gemm_pqr/`: OpenBLAS P/Q/R brief, source fixtures and two evaluator-mode sketches.
- `examples/synthetic_noisy_cliff/`: stepped noisy cliff profile.
- `examples/gpu_tile_search/`: many-invalid-config GPU tile profile.
- `examples/db_config/`: expensive mixed database configuration profile.

Use `bayesmith example list` and `bayesmith example copy NAME --out DIR` to copy one.

## Testing and contributing

Run `python -m pip install -e '.[dev,optuna,llm]'` and then
`python -m pytest -ra --cov=bayesmith --cov-fail-under=80` in a virtual environment.
[Contributing](CONTRIBUTING.md) describes the checks that run on pull requests,
including generated harnesses, the compiled GCC example and sktime.
See the [changelog](CHANGELOG.md) and [security policy](SECURITY.md).

For scripts, `bayesmith validate-brief --brief PATH --json` reports the parsed
profile, baseline feasibility and proposed rules. Use `bayesmith rules lint --json`
for catalog counts. Both commands return a nonzero exit code on invalid input.
An infeasible baseline is a valid profile with `baseline_feasible` set to false.
The runner refuses to start until the baseline is feasible.

## Related work

Bayesmith is not the first BO harness generator or autotuner. Optuna provides general-purpose samplers and study storage; BoTorch/Ax provide GP-based optimization tools; SMAC targets algorithm configuration; Kernel Tuner, OpenTuner and ytopt support empirical program/kernel tuning. BaCO focuses on Bayesian compiler optimization. LLAMBO studies LLM-assisted BO, while Honegumi RAG Assistant is a 2025 working paper describing natural-language generation of Ax-based BO code, and 2026 work such as LMABO studies LLM selection of acquisition strategies. These systems have different goals and evidence levels; links below are for context, not a comparative performance claim.

Bayesmith's intended emphasis is systems/HPC tuning inputs with build-parameterized evaluation, explicit noise/failure/validity concerns, safe resource defaults, and an auditable cited rule plan. That focus is a design choice, not a novelty or superiority claim.

- [Optuna samplers](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html)
- [BoTorch documentation](https://botorch.org/docs/introduction)
- [SMAC3 repository](https://github.com/automl/SMAC3)
- [Kernel Tuner paper](https://doi.org/10.1016/j.future.2018.08.004)
- [OpenTuner paper](https://doi.org/10.1145/2628071.2628092)
- [ytopt project](https://github.com/ytopt-team/ytopt)
- [BaCO paper](https://doi.org/10.1145/3623278.3624770)
- [LLAMBO (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/84b8d9fcb4e262fcd429544697e1e720-Paper-Conference.pdf)
- [Honegumi RAG Assistant (working paper)](https://doi.org/10.26434/chemrxiv-2025-f1wcr)
- [LMABO (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f1b7a29fe9759d4c9d23f78738e40b42-Abstract-Conference.html)
- [scikit-optimize upstream archive](https://github.com/scikit-optimize/scikit-optimize) (not selected as a default)

## Future features

See [ROADMAP.md](ROADMAP.md) for planned or under-consideration work: code scope discovery, multi-turn clarification, safe run mode and noise probing, evidence-backed patch generation, additional backends and optimization regimes, domain packs, meta-benchmarks, reviewed community rule packs, and IDE/MCP integration.

## Contributing, testing and sponsorship

Contributions, testing proposals, new benchmarks, hardware/OS coverage and failure reports are very welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [issue templates](.github/ISSUE_TEMPLATE/). Sponsorship in any form is welcome.
