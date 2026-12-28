---
name: tdd
description: >-
  Use for reproducible bugs with a cheap test, or requests for TDD,
  failing tests or regression tests. If a test needs heavy fixtures,
  a GPU or clearer reproduction steps, explain the gap and run the
  closest practical check.
---

# TDD bug fix

## Workflow

- Identify the expected behavior and the smallest public call that breaks it.
  Keep the reported distribution and exact parameter values, especially near extremes.
- Extend an existing parametrized case in `tests/test_<distribution>.py` when possible.
  Check round trips, gradient consistency and sample statistics against `expectation_params` for related coverage.
  Use `.cursor/rules/testing-guidelines.mdc` for tolerances and [running-tests](../running-tests/SKILL.md) for markers.
  Numerical regressions usually use `contract`. Reserve `slow` for expensive cases.
- Write the test against the observable contract before editing production code.
  Run `uv run pytest tests/test_x.py -k <case> -v` with the actual file and case.
  If the test passes or fails for another reason, correct the reproduction first.
- Read [validation and root causes](../../../dev-notes/skill-overlays/principles.md#validation-and-root-causes).
  Make the smallest fix at the cause. If a regime switch produces NaN, repair the switch.
- Rerun the regression and then the full test file. Run `uv run pytest tests/` before committing.

## When a failing test is impractical

Explain the limitation. Run a reproduction script, a property check over a parameter grid or a benchmark comparison.
Skip permanent tests that depend on implementation details, fragile seeds or disproportionate sampling.

## Guardrails

- Never weaken an assertion or loosen a tolerance to make a fix pass.
- If the contract changes, justify any tolerance change in the commit message.
- For a flaky numerical test, fix the seed and explain the tolerance.

## Final report

Give the failure before the fix, the passing result after it and the nearby checks.
If you could not show the original failure, report the substitute check and its limits.
