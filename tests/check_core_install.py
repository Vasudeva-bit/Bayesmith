"""Run outside the checkout with the wheel installed in a clean environment."""

import json
import subprocess
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from bayesmith import __version__
from bayesmith.planner.rule_engine import lint_catalog


def cli(*args):
    return subprocess.run(
        ["bayesmith", *args], check=True, text=True, capture_output=True, timeout=20
    ).stdout


assert find_spec("optuna") is None
assert find_spec("httpx") is None
assert cli("--version").strip() == __version__ == version("bayesmith")
assert json.loads(cli("rules", "lint", "--json"))["rules"] == len(lint_catalog().rules) > 0
assert not json.loads(cli("inspect-backends"))["optuna"]["installed"]
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    cli("example", "copy", "prose", "--out", root)
    brief = root / "prose/brief.md"
    assert json.loads(cli("validate-brief", "--brief", brief, "--json"))["profile"]["problem"]
    bundle = root / "study"
    cli(
        "generate",
        "--brief",
        brief,
        "--out",
        bundle,
        "--planner",
        "llm",
        "--local-only",
        "--llm-json",
        root / "prose/response.json",
    )
    assert "Backend warning" in (bundle / "PLAN.md").read_text()
    assert (bundle / "run_study.py").is_file()
    assert json.loads((bundle / "provenance.json").read_text())["profile"]["parameters"]
print(f"Verified core-only Bayesmith {__version__}")
