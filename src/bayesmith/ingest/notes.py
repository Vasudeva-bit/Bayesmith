"""Ingestion and normalization of engineer notes."""

from __future__ import annotations

from pathlib import Path


def parse_notes(source: str | Path | None) -> list[str]:
    """Parse engineer notes from text or file into normalized bullet entries."""
    if source is None:
        return []

    text: str
    if isinstance(source, Path) or (isinstance(source, str) and Path(source).is_file()):
        try:
            text = Path(source).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = str(source)
    else:
        text = str(source)

    lines: list[str] = []
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if cleaned.startswith(("- ", "* ", "> ")):
            cleaned = cleaned[2:].strip()
        if cleaned:
            lines.append(cleaned)
    return lines
