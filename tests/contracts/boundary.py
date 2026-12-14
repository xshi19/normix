"""Check a distribution along a scalar path against an independent oracle."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike


APPROACH_GRID = (
    1e-4, 1e-8, 1e-12, 1e-16, 1e-32, 1e-100, 1e-300,
    np.finfo(np.float64).tiny, np.nextafter(0., 1.), 0.,
)

type Slope = tuple[Callable[[jax.Array], jax.Array], np.ndarray, np.ndarray]


@dataclass(frozen=True)
class BoundaryCase:
    """Describe one vector observable, its error budget and optional finite slopes."""

    name: str
    value: Callable[[jax.Array], jax.Array]
    cpu: Callable[[float], ArrayLike]
    oracle: Callable[[float], ArrayLike]
    rtol: float
    atol: float
    grad_rtol: float
    extra: tuple[float, ...] = ()
    check: Callable[[np.ndarray, np.ndarray], None] | None = None
    slopes: Callable[[np.ndarray], Iterable[Slope]] | None = None


def check_boundary(case: BoundaryCase, grid: tuple[float, ...] = APPROACH_GRID) -> None:
    """Check scalar, batched, compiled and CPU values, then finite reverse derivatives."""
    t = np.array(sorted(set(grid) | set(case.extra), reverse=True), dtype=np.float64)
    x = jnp.asarray(t, dtype=jnp.float64)
    reference = np.stack([case.oracle(float(u)) for u in t])

    def close(actual, expected, label):
        """Require exact exceptional-value masks before checking finite errors."""
        message = f"{case.name} ({label}), grid={t}"
        for classify in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(classify(actual), classify(expected), err_msg=message)
        np.testing.assert_allclose(actual, expected, rtol=case.rtol, atol=case.atol,
                                   equal_nan=True, err_msg=message)

    scalar = np.stack([case.value(u) for u in x])
    cpu = np.stack([case.cpu(u) for u in t])
    close(scalar, reference, "scalar")
    close(cpu, reference, "cpu")
    batch = jax.vmap(case.value)
    eager = np.asarray(batch(x))
    compiled = np.asarray(jax.jit(batch)(x))
    close(eager, reference, "vmap")
    close(compiled, reference, "jit")
    if case.check is not None:
        for values in (scalar, eager, compiled, cpu):
            case.check(t, values)
    close(eager, scalar, "vmap vs scalar")
    close(compiled, eager, "jit vs vmap")
    close(eager, cpu, "vmap vs cpu")

    if case.slopes is not None:
        for projection, points, expected in case.slopes(t):
            grad = jax.vmap(jax.grad(projection))
            for evaluate in (grad, jax.jit(grad)):
                actual = np.asarray(evaluate(jnp.asarray(points, dtype=jnp.float64)))
                assert np.isfinite(actual).all(), f"{case.name} at {points}"
                np.testing.assert_allclose(actual, expected, rtol=case.grad_rtol, atol=0.,
                                           err_msg=f"{case.name} at {points}")
