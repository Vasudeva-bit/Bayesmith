# Changelog

## 1.1.0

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
