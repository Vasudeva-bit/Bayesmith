"""Environment facts ingestion and HardwareContext validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from bayesmith.schemas.profile import HardwareContext


def parse_env(source: str | Path | None) -> HardwareContext:
    """Parse environment facts YAML into a validated HardwareContext object."""
    if source is None:
        return HardwareContext()

    text: str
    if isinstance(source, Path) or (isinstance(source, str) and Path(source).is_file()):
        try:
            text = Path(source).read_text(encoding="utf-8")
        except OSError:
            return HardwareContext()
    else:
        text = str(source)

    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return HardwareContext()

    if not isinstance(raw, dict):
        return HardwareContext()

    data: dict[str, Any] = raw.get("hardware_context", raw)
    # Ensure known fields are typed properly
    fields = HardwareContext.model_fields.keys()
    known = {k: v for k, v in data.items() if k in fields}
    extra = {k: v for k, v in data.items() if k not in fields}
    if extra:
        known.setdefault("extra", {}).update(extra)

    return HardwareContext.model_validate(known)
