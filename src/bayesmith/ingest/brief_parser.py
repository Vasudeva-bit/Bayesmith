"""Parse Markdown briefs with optional YAML profile blocks and code integration."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from bayesmith.ingest.code_scanner import resolve_symbolic_expression, scan_code
from bayesmith.ingest.env import parse_env
from bayesmith.ingest.notes import parse_notes
from bayesmith.schemas.profile import HardwareContext, ProblemProfile


def parse_brief(
    path: str | Path,
    code_paths: list[str] | None = None,
    notes: str | None = None,
    env_path: str | None = None,
    proposal: dict[str, Any] | None = None,
    *,
    inline_text: str | None = None,
    scanned_constants: dict[str, dict[str, Any]] | None = None,
) -> tuple[ProblemProfile, str]:
    text = inline_text if inline_text is not None else Path(path).read_text(encoding="utf-8")
    blocks = re.findall(r"```(?:yaml|yml)\s*\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    data: dict[str, Any] = {}
    for block in blocks:
        loaded = yaml.safe_load(block) or {}
        if not isinstance(loaded, dict):
            raise yaml.YAMLError("YAML profile must be a mapping")
        if data.keys() & loaded.keys():
            raise ValueError("Duplicate profile fields across YAML blocks")
        data.update(loaded)
    if not text.strip():
        raise ValueError("brief is empty")

    sections: dict[str, str] = {}
    heading = None
    for line in text.splitlines():
        if line.startswith("# "):
            heading = line[2:].strip().lower().replace(" / ", "_").replace(" ", "_")
            sections[heading] = ""
        elif heading:
            sections[heading] += line + "\n"

    if not data:
        problem_text = sections.get("problem", "") or text
        params = []
        # Parse simple prose declarations such as "P: integer 64..512 step 16 baseline 256".
        for match in re.finditer(
            r"\b([A-Za-z_]\w*)\s*:\s*(?:stepped[_ -]?integer|integer)\s+(\d+)\s*\.\.\s*(\d+)(?:\s+step\s+(\d+))?(?:\s+baseline\s+(\d+))?",
            problem_text,
            re.IGNORECASE,
        ):
            name, lo, hi, step, base = match.groups()
            p: dict[str, Any] = {
                "name": name,
                "type": "stepped_integer" if step else "integer",
                "bounds": [int(lo), int(hi)],
            }
            if step:
                p["step"] = int(step)
            if base:
                p["baseline"] = int(base)
            params.append(p)

        data = {
            "problem": (problem_text.strip() or Path(path).stem).splitlines()[0][:200],
            "parameters": params,
        }

    for key in (
        "parameters",
        "pre_eval_constraints",
        "engineer_notes",
        "environment_scope",
        "assumptions_made",
        "open_questions",
    ):
        if key in data and not isinstance(data[key], list):
            raise ValueError(f"{key} must be a list")
    if proposal is not None:
        if not blocks and not data.get("parameters"):
            data.pop("parameters", None)
        for field, value in proposal.items():
            if field in ("assumptions_made", "open_questions"):
                data.setdefault(field, []).extend(value)
            elif field not in data:
                data[field] = value
                data.setdefault("assumptions_made", []).append(f"Review model-proposed {field}.")
    data.setdefault("problem", Path(path).stem)

    assumptions = list(data.get("assumptions_made", []))
    questions = list(data.get("open_questions", []))

    if not data.get("parameters"):
        assumptions.append(
            "No tunable parameters were parsed; define them in a YAML profile block."
        )
        questions.append(
            "What parameter names, types, bounds, steps, and baseline values should be tuned?"
        )

    # Ingest engineer notes using parser module
    parsed_notes = parse_notes(notes)
    if parsed_notes:
        data.setdefault("engineer_notes", []).extend(parsed_notes)

    # Ingest environment facts using env parser
    if env_path:
        env_hw = parse_env(Path(env_path))
        existing_hw = HardwareContext.model_validate(data.get("hardware_context", {}))
        # Merge, giving env_path precedence for specified hardware facts
        merged_hw_data = existing_hw.model_dump(exclude_none=True)
        merged_hw_data.update(env_hw.model_dump(exclude_none=True, exclude={"extra"}))
        merged_hw_data["extra"] = {**existing_hw.extra, **env_hw.extra}
        data["hardware_context"] = merged_hw_data

    # Hardware cache topology guard: distinguish per-domain from aggregate L3
    hw_raw = HardwareContext.model_validate(data.get("hardware_context", {})).model_dump(
        exclude_none=True
    )
    data["hardware_context"] = hw_raw
    if isinstance(hw_raw, dict):
        l3_domain = hw_raw.get("l3_bytes_per_sharing_domain")
        l3_agg = hw_raw.get("l3_aggregate_bytes")
        num_domains = hw_raw.get("num_l3_domains")
        if l3_agg and not l3_domain and num_domains:
            derived_domain = l3_agg // num_domains
            hw_raw["l3_bytes_per_sharing_domain"] = derived_domain
            assumptions.append(
                f"Derived per-domain L3 cache ({derived_domain} bytes) from aggregate ({l3_agg} bytes) divided by {num_domains} domains. Confirm with lscpu/CPUID."
            )
        elif l3_agg and not l3_domain:
            questions.append("What is the per-domain L3 capacity or number of L3 domains?")
        elif l3_domain and l3_agg:
            assumptions.append(
                f"Using per-domain L3 ({l3_domain} bytes), not aggregate multi-domain L3 ({l3_agg} bytes), for cache footprint limits."
            )

    # Ingest code constants and resolve symbolic references
    if code_paths or scanned_constants is not None:
        symbols = (
            scanned_constants if scanned_constants is not None else scan_code(code_paths or [])
        )
        data.setdefault("environment_scope", []).append(
            f"Read-only code scan found {len(symbols)} constants."
        )
        # Only import referenced numeric constants. Explicit hardware facts take precedence.
        reserved = {k.upper() for k in (*HardwareContext.model_fields, *hw_raw["extra"])}
        reserved.update(
            str(p.get("name", "")).upper()
            for p in data.get("parameters", [])
            if isinstance(p, dict)
        )
        for constraint in data.get("pre_eval_constraints", []) or []:
            if isinstance(constraint, dict):
                for token in re.findall(r"\b[A-Za-z_]\w*\b", str(constraint.get("expression", ""))):
                    if token in symbols and token.upper() not in reserved:
                        hw_raw["extra"][token] = symbols[token]["value"]
                        reserved.add(token.upper())
                        assumptions.append(f"Confirm {token} from {symbols[token]['source_ref']}.")
        for p in data.get("parameters", []):
            if isinstance(p, dict):
                for field in ("step", "multiple_of"):
                    reference = p.get(field)
                    if isinstance(reference, str) and reference in symbols:
                        value, source = resolve_symbolic_expression(
                            reference, {reference: symbols[reference]}
                        )
                        p[field] = value
                        assumptions.append(f"Confirm {p.get('name')} {field} from {source}.")
                p_name = str(p.get("name", ""))
                matching_keys = [
                    f"GEMM_DEFAULT_{p_name.upper()}",
                    f"GEMM_{p_name.upper()}",
                    p_name.upper(),
                ]
                for k in matching_keys:
                    if k in symbols and not p.get("source_ref"):
                        if p.get("baseline") is not None and p["baseline"] != symbols[k]["value"]:
                            questions.append(
                                f"Confirm {p_name} baseline. Brief and {symbols[k]['source_ref']} disagree."
                            )
                            break
                        p["source_ref"] = symbols[k]["source_ref"]
                        if p.get("baseline") is None:
                            p["baseline"] = symbols[k]["value"]
                            p["provenance"] = "read-from-code"
                        break

    data["assumptions_made"] = assumptions
    data["open_questions"] = questions

    profile = ProblemProfile.model_validate(data)
    for param in profile.parameters:
        if param.baseline is None:
            profile.assumptions_made.append(
                f"Confirm inferred baseline {param.name} = {param.initial()}."
            )
    if "objectives" not in data:
        profile.assumptions_made.append("Confirm default objective: maximize performance.")
    return profile, text
