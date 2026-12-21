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

## Publish a release

Update `__version__` in `src/bayesmith/__init__.py`, the changelog and the
installation examples. Add a **new** file named `.github/releases/vX.Y.Z.md`
that matches the package version. Its first push to this repository's `main`
branch requests publication. Editing existing notes or opening a pull request
does not publish anything. Keep this file out of ordinary development pushes.

CI tests the package, checks the wheel with GCC, and runs the sktime demo
offline inside the Linux amd64 image. It pushes the versioned image to GHCR
and attaches the wheel, source distribution and `SHA256SUMS` to a GitHub Release
at the tested commit. It uses GitHub's workflow token. The release job needs
write access to repository contents and packages.

For the first GHCR publication, check the package's visibility in GitHub
Package settings. Make it public if anonymous downloads are intended.
Confirm the wheel installation and image pull from a clean environment.

If publication failed before creating a tag, fix the cause and run **CI**
manually on `main` with the matching `release_tag`. Check for a partial image or
draft release first. The job refuses to reuse an existing Git tag. If a
published release needs changes, use a new version.

## Exercise the 1.1 GP adapters

Install CPU PyTorch and then `python -m pip install -e '.[dev,llm,gp,botorch,sklearn]'`.
Run `python -m pytest tests/test_v11.py`. These tests fit actual models and
mock provider traffic. They need no API keys. The release image also runs
`tests/check_release.py` offline against the installed wheel.
