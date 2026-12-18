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

    if isinstance(source, Path) or (
        "\n" not in source and len(source) < 240 and Path(source).is_file()
    ):
        text = Path(source).read_text(encoding="utf-8")
    else:
        text = source
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict) or not isinstance(raw.get("hardware_context", raw), dict):
        raise yaml.YAMLError("environment YAML must contain a hardware mapping")
    data: dict[str, Any] = raw.get("hardware_context", raw)
    # Ensure known fields are typed properly
    fields = HardwareContext.model_fields.keys()
    known = {k: v for k, v in data.items() if k in fields}
    extra = {k: v for k, v in data.items() if k not in fields}
    if "extra" in known and not isinstance(known["extra"], dict):
        raise yaml.YAMLError("environment extra must contain a mapping")
    if extra:
        known.setdefault("extra", {}).update(extra)

    return HardwareContext.model_validate(known)
