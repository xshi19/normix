"""Check distribution values and derivatives against independent boundary oracles."""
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


def _assert_close(actual, expected, case, message):
    """Require exact exceptional-value masks before checking finite errors."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, message
    for classify in (np.isfinite, np.isposinf, np.isneginf, np.isnan):
        np.testing.assert_array_equal(classify(actual), classify(expected), err_msg=message)
    np.testing.assert_allclose(actual, expected, rtol=case.rtol, atol=case.atol,
                               equal_nan=True, err_msg=message)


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
        _assert_close(actual, expected, case, f"{case.name} ({label}), grid={t}")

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


@dataclass(frozen=True)
class BoundaryADCase:
    """Compare a scalar or vector observable with independent derivatives.

    Each row of points is one scalar or vector input. Jacobian and Hessian
    axes follow JAX order, with output axes first. Directions and projections
    default to the input and output bases. An optional approach gives the
    index of a zero rate and the positive rates to test beside each face.
    """

    name: str
    value: Callable[[jax.Array], jax.Array]
    points: np.ndarray
    jacobian: Callable[[np.ndarray], ArrayLike]
    hessian: Callable[[np.ndarray], ArrayLike] | None = None
    directions: tuple[ArrayLike, ...] = ()
    projections: tuple[ArrayLike, ...] = ()
    rtol: float = 1e-10
    atol: float = 1e-12
    approach: tuple[int, tuple[float, ...]] | None = None


def _rate_grid(points, axis, rates):
    """Keep exact faces and strictly positive approach points in one batch."""
    grid = np.asarray(rates, dtype=np.float64)
    assert grid.size and np.all(np.isfinite(grid) & (grid >= np.finfo(float).tiny))
    flat = points.reshape(len(points), -1)
    assert np.all(flat[:, axis] == 0.)
    interior = np.repeat(flat, len(grid), axis=0)
    interior[:, axis] = np.tile(grid, len(points))
    return np.concatenate([flat, interior]).reshape(-1, *points.shape[1:])


def assert_boundary_rate_limit(
    value: Callable[[jax.Array], jax.Array], point: ArrayLike, axis: int,
    expected: ArrayLike, steps: tuple[float, ...], *, rtol: float, atol: float,
) -> None:
    """Check finite inward secant slopes over a sweep with a caller-supplied error budget."""
    points = _rate_grid(np.asarray([point], dtype=np.float64), axis, steps)
    values = np.stack([value(p) for p in jnp.asarray(points)])
    assert np.isfinite(expected).all()
    for step, increment in zip(steps, values[1:] - values[0], strict=True):
        np.testing.assert_allclose(increment / step, expected, rtol=rtol, atol=atol,
                                   err_msg=f"axis={axis}, point={point}, step={step}")


def _probes(vectors, shape):
    """Use coordinate vectors unless the case supplies specific probes."""
    probes = vectors if len(vectors) else np.eye(int(np.prod(shape)))
    return jnp.asarray(probes, dtype=jnp.float64).reshape(len(probes), *shape)


def _project(matrix, vectors):
    """Exclude unselected coordinates from the oracle, including divergent ones."""
    products = []
    for v in np.asarray(vectors).reshape(len(vectors), -1):
        active = v != 0.
        with np.errstate(invalid="ignore"):
            products.append(matrix[..., active] @ v[active])
    return np.stack(products, axis=1)


def check_boundary_autodiff(case: BoundaryADCase) -> None:
    """Check forward, reverse and nested derivatives on each supported path."""
    points = np.asarray(case.points, dtype=np.float64)
    if case.approach is not None:
        points = _rate_grid(points, *case.approach)
    x = jnp.asarray(points, dtype=jnp.float64)
    jacobian = np.stack([case.jacobian(p) for p in points])
    inputs = points.shape[1:]
    outputs = jnp.shape(case.value(x[0]))
    assert jacobian.shape == (len(x), *outputs, *inputs), case.name
    matrix = jacobian.reshape(len(x), int(np.prod(outputs)), -1)
    directions = _probes(case.directions, inputs)
    projections = _probes(case.projections, outputs)

    def close(actual, expected, label):
        _assert_close(actual, expected, case, f"{case.name} ({label}), points={points}")

    def check(label, evaluate, expected=None, *, symmetric=False):
        scalar = np.stack([evaluate(p) for p in x])
        if expected is not None:
            close(scalar, expected, label)
        batch = jax.vmap(evaluate)
        if symmetric and inputs:
            close(scalar, scalar.swapaxes(-1, -2), f"{label} symmetry")
        compiled = jax.jit(evaluate)
        for mode, actual in (("jit", np.stack([compiled(p) for p in x])),
                             ("vmap", batch(x)), ("jit(vmap)", jax.jit(batch)(x))):
            if expected is not None:
                close(actual, expected, f"{mode} {label}")
            close(actual, scalar, f"{mode} vs scalar {label}")
            if symmetric and inputs:
                close(actual, actual.swapaxes(-1, -2), f"{mode} {label} symmetry")
        return scalar

    check("jacfwd", jax.jacfwd(case.value), jacobian)
    check("jacrev", jax.jacrev(case.value), jacobian)
    check("value", case.value)

    def push(p):
        return jax.vmap(lambda v: jax.jvp(case.value, (p,), (v,))[1])(directions)

    def pull(p):
        _, pullback = jax.vjp(case.value, p)
        return jax.vmap(lambda u: pullback(u)[0])(projections)

    def projected(p, u):
        return jnp.vdot(u, case.value(p))

    gradients = jax.vmap(jax.grad(projected), (None, 0))
    forward = _project(matrix, directions).reshape(len(x), len(directions), *outputs)
    reverse = _project(matrix.swapaxes(-1, -2), projections).reshape(len(x), len(projections), *inputs)
    jv = check("jvp", push, forward)
    jtu = check("vjp", pull, reverse)
    check("grad", lambda p: gradients(p, projections), reverse)

    finite = np.isfinite(matrix).all(axis=(1, 2))
    if finite.any():
        u = np.asarray(projections).reshape(len(projections), -1)
        v = np.asarray(directions).reshape(len(directions), -1)
        left = jv.reshape(len(x), len(v), -1)[finite] @ u.T
        right = jtu.reshape(len(x), len(u), -1)[finite] @ v.T
        close(left, right.swapaxes(-1, -2), "adjoint identity")

    if case.hessian is not None:
        expected = np.stack([case.hessian(p) for p in points])
        check("hessian", jax.hessian(case.value), expected, symmetric=True)
        check("forward over reverse", jax.jacfwd(jax.jacrev(case.value)), expected, symmetric=True)
        check("reverse over forward", jax.jacrev(jax.jacfwd(case.value)), expected, symmetric=True)
