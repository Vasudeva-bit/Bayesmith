"""Tests for brief parsing, engineer notes, and environment ingestion."""

from __future__ import annotations

from pathlib import Path

from bayesmith.ingest.brief_parser import parse_brief
from bayesmith.ingest.env import parse_env
from bayesmith.ingest.notes import parse_notes


def test_parse_prose_declarations(tmp_path: Path) -> None:
    brief = tmp_path / "prose.md"
    brief.write_text(
        "# Problem\n"
        "Tuning matrix kernels.\n"
        "unroll: stepped_integer 4..64 step 4 baseline 16\n"
        "threads: integer 1..32 baseline 4\n"
    )
    profile, _ = parse_brief(brief)
    params = {p.name: p for p in profile.parameters}
    assert "unroll" in params
    assert params["unroll"].type == "stepped_integer"
    assert params["unroll"].bounds == [4, 64]
    assert params["unroll"].step == 4
    assert params["unroll"].baseline == 16
    assert "threads" in params
    assert params["threads"].type == "integer"
    assert params["threads"].bounds == [1, 32]
    assert params["threads"].baseline == 4


def test_parse_notes_filtering(tmp_path: Path) -> None:
    notes_file = tmp_path / "notes.txt"
    notes_file.write_text(
        "# Heading to ignore\n"
        "- First observation\n"
        "* Second note with bullet\n"
        "> Quote remark\n"
        "\n"
        "Direct unbulleted line\n"
    )
    notes = parse_notes(notes_file)
    assert len(notes) == 4
    assert notes[0] == "First observation"
    assert notes[1] == "Second note with bullet"
    assert notes[2] == "Quote remark"
    assert notes[3] == "Direct unbulleted line"


def test_parse_env_hardware_context(tmp_path: Path) -> None:
    env_file = tmp_path / "env.yaml"
    env_file.write_text(
        "hardware_context:\n"
        "  cpu_model: 'AMD EPYC 9654'\n"
        "  l2_per_core_bytes: 1048576\n"
        "  l3_bytes_per_sharing_domain: 33554432\n"
        "  num_l3_domains: 12\n"
    )
    hw = parse_env(env_file)
    assert hw.cpu_model == "AMD EPYC 9654"
    assert hw.l2_per_core_bytes == 1048576
    assert hw.l3_bytes_per_sharing_domain == 33554432
    assert hw.num_l3_domains == 12


def test_parse_all_bundled_examples(examples_dir: Path) -> None:
    examples = [
        "openblas_gemm_pqr/brief.md",
        "synthetic_noisy_cliff/brief.md",
        "gpu_tile_search/brief.md",
        "db_config/brief.md",
    ]
    for rel_path in examples:
        brief_file = examples_dir / rel_path
        assert brief_file.is_file(), f"Missing example brief: {brief_file}"
        profile, _text = parse_brief(brief_file)
        assert profile.problem
        assert len(profile.parameters) > 0
        assert profile.budget_trials > 0
