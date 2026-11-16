# Roadmap

Items are planned or under consideration, not commitments.

1. **Planned:** automatic host-code tuning-scope discovery, with payoff/tractability ranking and safety classification.
2. **Shipped in v1:** interactive clarification (`bayesmith generate --interactive`) to directly resolve open questions and record engineer assumptions before harness generation. Dialogic multi-turn clarification planned for future releases.
3. **Planned:** safe run mode with sandboxing, resource caps, noise probing, initial surrogate checks, and automated interleaved verification loops.
4. **Under consideration:** evidence-backed patch/PR generation under strict allowlisted paths and unchanged-dependency policy.
5. **Planned:** runnable BoTorch and SMAC3 adapters with discrete candidate optimization and feasibility classifiers; more backends, multi-fidelity, multi-objective, and contextual tuning.
6. **Under consideration:** domain packs for HPC libraries, GPU kernels, collectives, MD/PDE, databases, compiler flags, and LLM serving.
7. **Planned:** meta-benchmark suite comparing rule-selected methods with strong simple baselines.
8. **Planned:** community rule packs and reviewed citation promotion.
9. **Under consideration:** MCP and IDE-agent integration.
10. **Under consideration:** other community priorities.

Also implemented in v1: robust empirical bootstrap statistical verification with minimum attainable p-value reporting (`verify.py`); process-group-isolated evaluation contract with robust median statistics and build caching (`evaluator.py`); data-driven rule engine and Pydantic catalog validation (`bayesmith rules lint`); and symbolic constant resolution distinguishing per-domain from aggregate cache topologies.
