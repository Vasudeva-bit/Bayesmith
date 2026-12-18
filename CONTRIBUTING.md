# Contributing

We welcome bug reports, workload examples, rule and citation reviews, and
tests on new hardware. Please read the [code of conduct](CODE_OF_CONDUCT.md)
and [security policy](SECURITY.md).

The CLI, documented brief fields and generated bundle formats are the v1
interfaces for users. Python modules are still evolving. Keep planning
offline by default and leave execution under the engineer's control.

## Run the checks

From a fresh virtual environment on Linux or WSL, run the following commands.

```sh
python -m pip install -e '.[dev,optuna,llm]'
ruff check src tests examples
ruff format --check src tests examples
mypy src/bayesmith
bayesmith rules lint
python -m pytest -ra --cov=bayesmith --cov-fail-under=80
```

The suite uses temporary directories and fake API responses. It needs no API
key. Install `.[gp]` to include the optional GP sampler test. To reproduce a
failure quickly, run a specific file such as `python -m pytest tests/test_runtime.py -x`.

The coverage gate combines lines and branches for the installed generator.
Standalone templates are copied into temporary bundles and run in subprocesses,
outside that percentage. Tests check their outputs, interruption recovery,
worker cleanup, caching and reporting. Strict type checking includes the templates.

CI runs on pushes and pull requests with Python 3.10 through 3.14. The 3.12 job
also exercises GP sampling. Separate jobs check the source archive and wheel,
a core-only install, a compiled GCC benchmark and a real sktime forecast.
Merge enforcement depends on the repository's required checks.

## Submit a change

- Include a regression test that demonstrates the previous failure. For a
  change to generated scripts, exercise a newly generated bundle.
- Include the commands you ran, the outcome and any compatibility impact.
  Update the docs and [changelog](CHANGELOG.md) for user-visible changes.
- For catalog changes, cite primary sources, test rule selection and identify
  the evidence as established, heuristic or hypothetical.
- For workload changes, describe the baseline, validity check, environment,
  dependency versions and resource limits. Report negative results too.
  Elapsed time and optimization gains vary across machines.

Use the issue templates for bugs, benchmark proposals and catalog suggestions.
The [README](README.md) includes commands for both real examples.
