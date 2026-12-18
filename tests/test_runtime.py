"""Exercise the copied scripts as an engineer would, including real process groups."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest
import yaml

from bayesmith.codegen.generator import generate
from bayesmith.schemas.contract import TrialInput, TrialRecord, TrialResult

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires process groups")


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    from bayesmith.schemas.profile import Parameter, ProblemProfile

    root = tmp_path_factory.mktemp("runtime")
    brief = root / "brief.md"
    brief.write_text("Runtime tests")
    profile = ProblemProfile(
        problem="runtime", parameters=[Parameter(name="x", bounds=[1, 50], baseline=2)]
    )
    return generate(profile, str(brief), str(root / "template"))


@pytest.fixture
def bundle(template, tmp_path):
    import shutil

    return shutil.copytree(template, tmp_path / "study")


def configure(bundle, command, **settings):
    config = bundle / "config.yaml"
    cfg = yaml.safe_load(config.read_text())
    cfg.update(warmup=0, repeats=1, budget_trials=1)
    cfg["evaluator"].update(command=command, **settings)
    config.write_text(yaml.safe_dump(cfg))
    return cfg


def evaluate(bundle, x=2):
    trial = TrialInput(trial_id=0, params={"x": x}, is_baseline=True)
    (bundle / "input.json").write_text(trial.model_dump_json())
    out = subprocess.run(
        [sys.executable, "evaluator.py", "--trial-json", "input.json"],
        cwd=bundle,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return TrialResult.model_validate_json(out.stdout)


def study(bundle, *args):
    return subprocess.run(
        [sys.executable, "run_study.py", "--mode", "real", *args],
        cwd=bundle,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("raise SystemExit(3)", "RUNTIME_FAIL"),
        ("raise SystemExit(139)", "SEGFAULT"),
        ("raise SystemExit(134)", "CRASH"),
        ("import os,signal; os.kill(os.getpid(),signal.SIGTERM)", "CRASH"),
        ("print('nan')", "CORRECTNESS_FAIL"),
    ],
)
def test_runtime_failures_are_not_build_failures(bundle, code, status):
    configure(bundle, [sys.executable, "-c", code])
    result = evaluate(bundle)
    assert result.status == status
    assert result.objective is None


def test_cache_hit_and_invalidation(bundle):
    src = bundle / "score.txt"
    src.write_text("5")
    build = """import os,sys
from pathlib import Path
assert os.environ["MAKEFLAGS"]=="-j4"
Path(sys.argv[1]).write_text("print("+Path("score.txt").read_text()+")")
"""
    configure(
        bundle,
        ["{python}", "{artifact}"],
        mode="build_per_trial",
        build_inputs=["score.txt"],
        build_command=["{python}", "-c", build, "{artifact}"],
    )
    first = evaluate(bundle)
    assert first.objective == 5
    assert not first.cache_hit
    assert evaluate(bundle).cache_hit
    src.write_text("9")
    changed = evaluate(bundle)
    assert not changed.cache_hit
    assert changed.objective == 9
    assert not evaluate(bundle, x=3).cache_hit


def test_failed_build_does_not_publish_artifact(bundle):
    configure(
        bundle,
        ["{artifact}"],
        mode="build_per_trial",
        build_command=[
            "{python}",
            "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).touch(); sys.exit(1)",
            "{artifact}",
        ],
    )
    assert evaluate(bundle).status == "BUILD_FAIL"
    assert not list((bundle / "build_cache").iterdir())


def test_warmup_and_repeats_share_one_deadline(bundle):
    cfg = configure(bundle, ["{python}", "-c", "import time; time.sleep(0.4); print(5)"])
    cfg.update(warmup=1, repeats=2, per_trial_timeout_seconds=1)
    (bundle / "config.yaml").write_text(yaml.safe_dump(cfg))
    assert evaluate(bundle).status == "TIMEOUT"


def test_failed_study_cannot_report_a_winner(bundle):
    cfg = configure(bundle, ["{python}", "-c", "raise SystemExit(3)"])
    cfg.update(budget_trials=2, constraint_environment={"limit": 50})
    cfg["profile"]["pre_eval_constraints"] = [{"name": "bound", "expression": "x <= LIMIT"}]
    (bundle / "config.yaml").write_text(yaml.safe_dump(cfg))
    failed = study(bundle)
    assert failed.returncode != 0
    assert "No successful evaluations" in failed.stderr
    subprocess.run(
        [sys.executable, "verify.py", "--mode", "real"], cwd=bundle, check=True, timeout=10
    )
    report = json.loads((bundle / "results.json").read_text())
    assert report["outcome"] == "INSUFFICIENT_VALID_TRIALS"
    assert report["best"] is None
    assert report["status_counts"]["RUNTIME_FAIL"] >= 1


def wait_for(path, process):
    until = time.monotonic() + 15
    while not path.exists():
        if process.poll() is not None or time.monotonic() > until:
            process.kill()
            pytest.fail(f"Child failed to start: {process.communicate()}")
        time.sleep(0.02)


@pytest.mark.parametrize(("signum", "previous"), [(signal.SIGINT, 0), (signal.SIGTERM, 1)])
def test_interrupt_and_resume(bundle, signum, previous):
    (bundle / "bench.py").write_text("""from pathlib import Path
import sys,time
if Path('pause').exists():
    Path('started').touch()
    time.sleep(60)
print(sys.argv[1])
""")
    configure(bundle, ["{python}", "bench.py", "{x}"])
    if previous:
        assert study(bundle).returncode == 0
    (bundle / "pause").touch()
    cmd = [
        sys.executable,
        "run_study.py",
        "--mode",
        "real",
        "--resume",
        "--budget",
        str(previous + 1),
    ]
    with subprocess.Popen(
        cmd, cwd=bundle, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as p:
        wait_for(bundle / "started", p)
        if previous:
            conflict = study(bundle, "--resume")
            assert conflict.returncode != 0
            assert "already running" in conflict.stderr
        p.send_signal(signum)
        _, stderr = p.communicate(timeout=10)
        assert "interrupted" in stderr
    (bundle / "pause").unlink()
    done = study(bundle, "--resume", "--budget", str(previous + 1))
    assert done.returncode == 0, done.stderr
    rows = [
        TrialRecord.model_validate_json(line)
        for line in (bundle / "trials.jsonl").read_text().splitlines()
    ]
    assert len(rows) == previous + 1
    assert rows[0].params == {"x": 2}
    assert rows[-1].proposal_source == "retry"
    assert all(r.status == "OK" for r in rows)


@pytest.mark.parametrize("via_runner", [False, True])
def test_timeout_reaps_descendants_and_build_scratch(bundle, via_runner):
    # An inherited file lock proves the grandchild exited, even if it is a zombie.
    import fcntl

    child = """import fcntl,time
f=open('worker','w')
fcntl.flock(f,fcntl.LOCK_EX)
open('locked','w').close()
time.sleep(60)
"""
    build = """import subprocess,sys,time
open(sys.argv[1],'w').close()
subprocess.Popen([sys.executable,'-c',sys.argv[2]])
time.sleep(60)
"""
    cfg = configure(
        bundle,
        ["{artifact}"],
        mode="build_per_trial",
        build_command=["{python}", "-c", build, "{artifact}", child],
    )
    cfg["per_trial_timeout_seconds"] = 2
    (bundle / "config.yaml").write_text(yaml.safe_dump(cfg))
    if via_runner:
        assert study(bundle).returncode != 0
        row = TrialRecord.model_validate_json((bundle / "trials.jsonl").read_text())
        assert row.status == "TIMEOUT"
    else:
        assert evaluate(bundle).status == "TIMEOUT"
    assert (bundle / "locked").exists()
    with (bundle / "worker").open() as worker:
        until = time.monotonic() + 2
        while True:
            try:
                fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    pytest.fail("worker survived timeout")
                time.sleep(0.02)
    assert not list((bundle / "build_cache").iterdir())


@pytest.mark.parametrize(
    "bad", [{"cwd": "missing"}, {"parameter_env": {"missing": "TEST"}}, {"runtime_env": {"X": 123}}]
)
def test_invalid_evaluator_before_storage(bundle, bad):
    configure(bundle, ["{python}", "-c", "print(1)"], **bad)
    failed = study(bundle)
    assert failed.returncode != 0
    assert "evaluator." in failed.stderr
    assert not (bundle / "study.db").exists()


def test_minimize_and_tie_with_imputed_outlier(bundle):
    cfg = configure(bundle, ["{python}"])
    cfg["profile"]["objectives"][0]["direction"] = "minimize"
    (bundle / "config.yaml").write_text(yaml.safe_dump(cfg))
    rows = [
        {
            "trial_id": i,
            "status": "OK",
            "mode": "real",
            "direction": "minimize",
            "study_hash": "abc",
            "sampler": "TPESampler",
            "params": {"x": i},
            "objective": v,
            "imputed": i == 2,
        }
        for i, v in enumerate([8, 4, -100, 4])
    ]
    log = bundle / "trials.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cmd = [sys.executable, "verify.py", "--mode", "real"]
    subprocess.run(cmd, cwd=bundle, check=True)
    assert json.loads((bundle / "results.json").read_text())["best"]["trial_id"] == 1
    log.write_text('{"bad":')
    failed = subprocess.run(cmd, cwd=bundle, check=False, text=True, capture_output=True)
    assert failed.returncode != 0
    assert "Corrupt trials.jsonl at line 1" in failed.stderr
