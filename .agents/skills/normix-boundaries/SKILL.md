---
name: normix-boundaries
description: Use when changing a parameter boundary, floor, asymptotic switch, or moment existence condition in normix.
---

# Preserve distribution boundaries

Apply Rules A–C in `dev-notes/design/exponential_family.md`.
Preserve every supported input and the exact law on each valid face.
Derive separate error bounds for each value and supported derivative.

## Why

A floor can hide a divergent moment or give two backends different E-step statistics.
A constant limiting partition can lose a finite slope.

## Patterns

- Classify the original float64 parameters once for both backends. Reject positive subnormal rates before testing for zero.
- Reject invalid constructor inputs eagerly or with traced `eqx.error_if`. Keep rounding tolerances inside fitting.
- Return infinite partitions and NaN normalized quantities for finite off-domain inputs. Keep MD1 for valid laws.
- Return zero for Gamma modes through shape one, including the GIG Gamma face.
- Leave exact GH faces unchanged under `regularize_a_eq_b` (BC6).
- Use dummy arguments only in discarded branches. Preserve the analytical IG and NIG normalizers.
- Check shifted orders before using a moment limit. Test both neighbors of each switch.
- Check `PERMITTED_FLOORS` in `tests/test_lint_contracts.py`. Keep `GIG_INIT_RATE_THETA_MAX` and `KKT_ACTIVE_GAP` inside inversion.
- Restrict `B_POST_FLOOR` to E12. Keep GIG and factor fit bounds out of exact rescaling.
- Count binding model constraints in the M-step. Verify the original residual after a solve.
- Use `tests/contracts/boundary.py` for exact faces, approach grids, moment poles and rejection cases.
- Compare both backends with independent references. Check finite derivatives against analytical identities.
- Check mixture embeddings, marginal density and rescaling targets. Report missing accelerator evidence separately.

### Autodiff checks

- Apply BC7 before changing a boundary formula or approximation switch.
- Determine which derivatives exist for each output in the caller's coordinates. A variance derivative can require a third cumulant.
- Before masking a shared intermediate, check each affected output through every supported order. A zero slope can hide nonzero curvature.
- Distinguish tangential derivatives, inward normal derivatives, signed divergence and undefined limits.
- Check the selected formula's derivatives even when every discarded branch has safe inputs.
- If direct differentiation loses accuracy, use a shared `custom_jvp` on the smallest mathematical primitive.
- Keep the tangent rule linear. Never branch on numerical tangent or cotangent values.
- Reject unreviewed `custom_vjp` rules in distribution mathematics (NF007).
- Check `jvp`, `jacfwd`, `grad`, `jacrev` and supported nested derivatives under `jit` and `vmap`.
- If a moment or derivative diverges, test each finite scalar projection separately. Distinguish absent inputs from numerical zero tangents.
- Check equivalent public paths against an independent analytical reference. Test one-sided limits against independent estimates over a range of inward steps.
- Preserve analytical specializations, native JAX execution, CPU value agreement and S11 inversion semantics.
