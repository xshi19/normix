"""Warm- and cold-start GIG ``η → θ`` timing.

Source: ``benchmarks/bench_gig_solvers.py``. Easy = symmetric GIG;
hard = ``a ≫ b`` (the ill-conditioned case η-rescaling targets).
Warm ``theta0`` is a neighbouring valid GIG, not the exact solution.
The JAX path still hits the cached Newton kernel.
Cold starts include seed generation and the JAX multi-start solve.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from benchmarks import require_requested_device
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from normix.distributions.generalized_inverse_gaussian import (
    GeneralizedInverseGaussian as GIG,
)

_RVS_N = 10_000
_RVS_SEED = 0
_REPEAT = (1, 3, 3.0)

_CASES = {
    "easy": (0.5, 1.0, 1.0),
    "hard": (0.5, 10.0, 0.1),
}


class GIGFromExpectation:
    """``GIG.from_expectation`` with a warm start, jax vs cpu."""

    params = [["jax", "cpu"], list(_CASES)]
    param_names = ["backend", "case"]
    timeout = 180.0
    warmup_time = 0.0

    def setup(self, backend: str, case: str) -> None:
        require_requested_device()
        p, a, b = _CASES[case]
        gig = GIG(
            p=jnp.asarray(p, dtype=jnp.float64),
            a=jnp.asarray(a, dtype=jnp.float64),
            b=jnp.asarray(b, dtype=jnp.float64),
        )
        self.eta = gig.expectation_params()
        neighbour = GIG(
            p=jnp.asarray(p + 0.25, dtype=jnp.float64),
            a=jnp.asarray(a * 1.5, dtype=jnp.float64),
            b=jnp.asarray(b * 0.5, dtype=jnp.float64),
        )
        self.theta0 = neighbour.natural_params()
        warm = GIG.from_expectation(
            self.eta, theta0=self.theta0, backend=backend
        )
        jax.block_until_ready(warm.p)

    def time_from_expectation(self, backend: str, case: str) -> None:
        gig = GIG.from_expectation(
            self.eta, theta0=self.theta0, backend=backend
        )
        jax.block_until_ready(gig.p)


class GIGFromExpectationCold:
    """Cold-start inversion after compilation, including eager dispatch."""

    params = [["newton", "lbfgs", "bfgs"], ["eager", "jit"]]
    param_names = ["method", "mode"]
    timeout = 180.0
    warmup_time = 0.0

    def setup(self, method: str, mode: str) -> None:
        require_requested_device()
        self.eta = GIG(0.5, 1.0, 1.0).expectation_params()

        def invert(eta):
            return GIG.from_expectation(eta, method=method).natural_params()

        self.invert = jax.jit(invert) if mode == "jit" else invert
        try:
            self.invert(self.eta).block_until_ready()
        except jax.errors.ConcretizationTypeError as exc:
            raise NotImplementedError("cold-start jit is unsupported at this commit") from exc

    def time_from_expectation(self, method: str, mode: str) -> None:
        self.invert(self.eta).block_until_ready()


class Sampling:
    """Steady-state Devroye TDR ``GIG.rvs`` (default method), n=10_000.

    Jitted in ``setup`` so the timed body is the kernel, not dispatch.
    """

    timeout = 180.0
    warmup_time = 0.0
    rounds = 1
    repeat = _REPEAT

    def setup(self) -> None:
        require_requested_device()
        gig = GIG(
            p=jnp.asarray(0.5, dtype=jnp.float64),
            a=jnp.asarray(1.0, dtype=jnp.float64),
            b=jnp.asarray(1.0, dtype=jnp.float64),
        )

        def _rvs():
            return gig.rvs(_RVS_N, seed=_RVS_SEED, method="devroye")

        self._rvs = jax.jit(_rvs)
        self._rvs().block_until_ready()

    def time_gig_rvs(self) -> None:
        self._rvs().block_until_ready()


class SamplingEager:
    """Eager Devroye ``GIG.rvs`` after one warmup, n=10_000.

    ``setup`` pays the trace. The timed call uses another seed and must
    hit the cache inside ``_gig_rvs_devroye``.
    """

    timeout = 180.0
    warmup_time = 0.0
    rounds = 1
    repeat = _REPEAT

    def setup(self) -> None:
        require_requested_device()
        self.gig = GIG(
            p=jnp.asarray(0.5, dtype=jnp.float64),
            a=jnp.asarray(1.0, dtype=jnp.float64),
            b=jnp.asarray(1.0, dtype=jnp.float64),
        )
        jax.block_until_ready(
            self.gig.rvs(_RVS_N, seed=_RVS_SEED, method="devroye")
        )

    def time_gig_rvs_eager(self) -> None:
        jax.block_until_ready(
            self.gig.rvs(_RVS_N, seed=_RVS_SEED + 1, method="devroye")
        )
