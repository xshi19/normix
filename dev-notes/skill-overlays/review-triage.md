# review-triage: normix attachment

Read this file with [`review-triage`](../../.agents/skills/review-triage/SKILL.md).

## User-impact paths

A finding has a real path to user impact when it changes results or failures that users see in MLE, EM, or VI fits, gradients and other derivatives, `jit` or `vmap` execution, or the Gamma and inverse-Gamma degenerate boundaries.

## Default Low or contract-TBD

- Higher-order automatic differentiation at divergent poles.
- Inputs near `1e300`.

Rate these Low unless the contract promises the behavior. When the contract is silent, mark the finding contract-TBD and ask the owner instead of treating it as a Blocker.

## Complexity alarm

A review fix that adds a new `custom_jvp` or `custom_linear_solve`, or a new encoding trick, triggers the complexity alarm. Reject that patch and revisit the contract or the design with the owner.
