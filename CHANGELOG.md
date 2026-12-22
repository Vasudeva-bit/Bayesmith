# Changelog

## 1.1.0

- Generate plans and benchmarks through Gemini, OpenAI or Anthropic.
  Enter a one-time key with `--ask-key`, or use `--provider auto` to select
  a configured cloud provider. Review the destination before sending.
- Replay a live Qwen-generated bz2 benchmark offline with
  `bayesmith example copy bz2_compression`. Save your own model replies
  with `--save-response`. Set `--model-timeout` for slower endpoints and
  request JSON or schema output from compatible servers with `--response-format`.
- Generate a private OpenBLAS SGEMM or DGEMM build and tune P/Q/R against
  the detected defaults. Try experimental cuBLASLt algorithm selection on a
  compatible NVIDIA GPU.
- Inspect local project context, opt in to sharing selected excerpts and
  request a reviewable Python, C, C++ or CUDA benchmark with `--target model`.
- Use `build`, `run`, `verify --pairs` and `report` to test a target from the CLI.
- Generate from an inline prompt or a brief with reviewed Gemini requests,
  opt-in Google Search, offline JSON or an OpenAI-compatible endpoint.
- Validate proposed strategies and cap the initial budget with `--max-trials`.
- Add BoTorch and scikit-learn GP candidate selection with explicit kernels
  and acquisitions. Optuna continues to provide persistent study storage.
- Support two named objectives, vector measurements, checked resumes and
  Pareto reports. Try the bundled zlib benchmark without an API key.
- Existing bundles retain their original runtime. Generate a fresh directory
  to use the new features.

## 1.0.0

- Run the real forecasting example with `bayesmith demo sktime` from a wheel
  or the GitHub Container Registry image.
- Added pull request checks for Python 3.10–3.14, coverage, formatting, typing,
  package contents and the installed CLI without optional dependencies.
- Added JSON output for brief validation and catalog lint. Brief validation now
  reports baseline feasibility and proposed rules.
- Added scanned constants for step sizes and constraints, checks for ambiguous
  cache topology, and support for a single fenced model response.
- Adjusted startup sampling for small budgets and validated catalog predicates
  and backend capabilities.
- Generated studies can retry an interrupted evaluation after checking storage.
  Build, warmup and measurements share one deadline. Runtime failures and
  crashes have distinct statuses. Regenerate into a fresh directory to use
  these changes. Existing studies should keep their original scripts.

- Generate an engineer-reviewed, standalone Optuna study from a tuning brief.
- Use offline planning, a reviewed JSON proposal or a confirmed model request.
- Run synthetic checks, real benchmarks and descriptive verification. Examples
  include blocked GEMM and sktime forecasting with a held-out year.
