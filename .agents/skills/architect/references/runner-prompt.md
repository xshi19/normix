# Architect runner prompt

Use the design task and Phase A evidence. Follow the [design template](rationale-template.md).
Cite the governing ADRs, topical rationale and relevant `ARCHITECTURE.md` section.

- Start with the quickstart and two or three realistic calls. Derive types and signatures from caller needs.
- Sketch immutable `eqx.Module` fields, static configuration, sufficient-statistic pytrees and natural and expectation layouts.
- Trace each main access pattern from inputs to outputs. Identify who owns each invariant and where callers could bypass it.
- Compare a second shape. Prefer one owner for each state and one supported path for each operation.
- Keep bodies as `NotImplementedError`. State intent and invariants in docstrings. Use pseudocode for tricky logic.
- Check F1, F2, F4, F5, F10 and S2. Respect BC3 and the documented F6 transition for constructor constraints.
- Preserve backend, placement and transformation guarantees. Identify each proposed exception, its rationale and any missing authority.
- Examine repeated workarounds and long call chains. Verify that simplifying them preserves the mathematical contract.
