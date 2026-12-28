# Reviewer prompt template

Supply the same intent and code to each reviewer. Include only the assigned lens for each delegated review.

## Intent

{INTENT}

Separate the user goal, base contract, proposed mechanism and authority to change the contract.
Challenge the mechanism and any conflict with the constraints.
Check the cited decisions and their scope before treating a proposed contract change as accepted.

## Code under review

{DIFF_AND_CONTEXT}

## Lenses

- **Correctness.** Trace reachable public calls. Check empty inputs, support boundaries, near-degenerate parameters and error propagation.
- **Numerical.** Check cancellation, overflow, underflow, discarded branches, formula switches and exact faces.
  Verify floors against BC1 and the permitted sites in `tests/test_lint_contracts.py`.
  Check shared constants, Cholesky solves, traced control flow and static fields.
  Test supported `jit`, `vmap`, forward and reverse derivatives against independent references.
  Apply BC7 and BC8 per output and derivative order. Check that custom JVPs match the primal.
- **Mathematical.** Verify the derivation, signs, parameter coordinates and domain assumptions against theory or the cited source.
- **Root cause.** Identify guards that mask a broken invariant or a wrong approximation regime.
- **Structure.** Check the exponential-family triad, constructors, single-observation core and immutable pytrees.
  Check module boundaries, constructor validation and distribution dispatch. Avoid speculative abstractions.
- **Verification.** Identify the test that would catch a regression. Check the original failure, markers, tolerances and oracle independence.
- **Complexity.** Look for redundant wrappers, speculative configuration and dead code. Demonstrate the impact.

## Findings format

Run the smallest reproducer against the reviewed revision. For plans, use a prototype or probe the current tree.
Supply the command, inputs, script and observed output. State the expected behavior and cite its source.

Give the location, traced failure path and user impact. Include a concrete alternative when useful.
Omit unsupported findings. List missing evidence separately. Report “no verified findings” if none survive.

Use `critical` for reachable failures, wrong mathematics or unintended nonfinite results.
Use `warning` for violations with limited impact and `nit` for minor demonstrated violations.
