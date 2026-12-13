# Design Rationale

User-facing design documentation for normix — the **why** behind the API and
algorithms. For class and method reference see the {doc}`API Reference <../api/index>`.

```{toctree}
:maxdepth: 1
:caption: Topics

exponential_family
mixtures
em_framework
solvers_and_bessel
why_not_gradient_descent
quadrature_scenarios
symmetric_and_student_t
symmetric_and_student_t_agy
symmetric_and_student_t_gpt63
```

## Quick lookups

| Question | Where to read |
|---|---|
| Why two classes for each mixture distribution? | {doc}`mixtures` § 1 |
| Why three classmethod tiers for the log-partition? | {doc}`exponential_family` § 2 |
| What does `'det_sigma_x'` regularisation do? | {doc}`em_framework` § 5 |
| Is batch EM traceable? | {doc}`em_framework` § 6 |
| Why CPU backend for Bessel and GIG solve? | {doc}`solvers_and_bessel` § 3–4 |
| Is `jax.grad(log_kv)` the same as `log_kv_moments.d_arg`? | {doc}`solvers_and_bessel` § 3.1; {doc}`../tutorials/core/03_bessel_and_log_kv` |
| Why not Adam / L-BFGS on the observed NLL? | {doc}`why_not_gradient_descent` |
| How should normix fit symmetric mixtures and the multivariate Student-t? | {doc}`symmetric_and_student_t`; independent second design: {doc}`symmetric_and_student_t_agy`; independent third design: {doc}`symmetric_and_student_t_gpt63` |

## See also

- {doc}`Mathematical Background <../theory/index>` — formal derivations
- {doc}`API Reference <../api/index>` — module and class reference
- {doc}`Quickstart <../getting_started/quickstart>` — install and first fit
