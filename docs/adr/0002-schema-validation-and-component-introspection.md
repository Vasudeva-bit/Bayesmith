# ADR 0002: Formal Schema Validation and Isolated Component Introspection

**Status:** Accepted for v1

## Decision

1. Formalize all catalog structures (methods, rules, references), capability matrices, plans, and evaluation contracts with strict Pydantic v2 schemas (`extra="forbid"` on data models; cross-reference validation on full catalog load).
2. When Optuna is installed, check planned component bindings in subprocesses. If the optional GP binding or a dependency fails, drop the suggestion, record it in `dropped_suggestions` and `provenance.json`, insert a warning callout in `PLAN.md`, and switch to the Tier-1 fallback without crashing code generation.
3. Establish a namespace with original and uppercase hardware keys for pre-evaluation constraint expressions that makes hardware topology context (e.g. `L2_PER_CORE_BYTES`, `l2_per_core_bytes`) seamlessly available during AST validation and runtime evaluation.

## Context

In early prototypes, catalog linting and rule selection used ad-hoc dictionaries and inline code mappings. Furthermore, constraints referencing hardware facts risked mismatching variable casing between validation and evaluation environments. Component imports could silently fail or produce broken harnesses if framework APIs changed between library releases.

## Consequences

- Catalog validity is verified automatically via `bayesmith rules lint` and in CI via schema validation.
- Required bindings without a working fallback stop generation. A missing Optuna installation produces an explicit warning.
- Evaluation contracts between `run_study.py` and `evaluator.py` adhere to a single UPPER_SNAKE status enumeration and deterministic JSON exchange format.
