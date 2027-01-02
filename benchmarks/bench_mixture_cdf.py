"""Compare the conditional-normal CDF kernel with the PINV ``QuantileTable``.

Run ``uv run python benchmarks/bench_mixture_cdf.py --save``. For each model and
batch size the script times building the prepared object, evaluating ``cdf``
and ``ppf`` on it. At the first batch size it also times the fused
build-and-evaluate call that a stateless ``model.cdf`` or ``model.ppf`` performs. Compile time covers tracing, lowering
and XLA compilation. Run time is the median of synchronized warm calls.
Accuracy uses the frozen references in ``tests/data/mixture_cdf_reference.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from benchmarks.utils import fmt_time, hdr, save_result, system_info
from normix import (
    UnivariateGeneralizedHyperbolic, UnivariateNormalInverseGamma,
    UnivariateNormalInverseGaussian, UnivariateVarianceGamma,
)
from normix.mixtures._cdf_quadrature import _MixtureQuadrature

SIZES = (1, 10, 100, 1000, 10000)
BUILDERS = {"table": lambda m: m.quantile_table(), "kernel": _MixtureQuadrature.from_model}


def _models() -> dict:
    common = dict(mu=0.0, sigma=1.0)
    return {
        "GH": UnivariateGeneralizedHyperbolic.from_classical(**common, gamma=-0.5, p=-0.7, a=1.5, b=2.0),
        "NIG": UnivariateNormalInverseGaussian.from_classical(**common, gamma=-0.3, mu_ig=1.0, lam=1.0),
        "VG": UnivariateVarianceGamma.from_classical(**common, gamma=0.4, alpha=2.0, beta=2.0),
        "NInvG": UnivariateNormalInverseGamma.from_classical(**common, gamma=-0.5, alpha=1.5, beta=1.0),
    }


def _apply(method: str, name: str, prepared, arg):
    fn = getattr(prepared, name)
    if method == "kernel" and jnp.ndim(arg):
        return jax.vmap(fn)(arg)
    return fn(arg)


def _measure(fn, *args) -> dict:
    start = time.perf_counter()
    compiled = jax.jit(fn).lower(*args).compile()
    compile_s = time.perf_counter() - start
    jax.block_until_ready(compiled(*args))
    start = time.perf_counter()
    jax.block_until_ready(compiled(*args))
    once = time.perf_counter() - start
    repeats = int(np.clip(0.5 / max(once, 1e-6), 3, 200))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(compiled(*args))
        samples.append(time.perf_counter() - start)
    return {"compile_s": compile_s, "run_s": float(np.median(samples))}


def _probabilities(n: int):
    if n == 1:
        return jnp.asarray(0.05)
    return jnp.asarray(np.linspace(0.001, 0.999, n))


def timing(name: str, model, sizes) -> list[dict]:
    rows = []
    kernel = _MixtureQuadrature.from_model(model)
    solve = jax.jit(lambda k, q: _apply("kernel", "ppf", k, q))
    hdr(name)
    print(f"  {'method':7} {'call':10} {'n':>6} {'compile':>9} {'run':>9}")
    for method, build in BUILDERS.items():
        entries = [("build", 0, _measure(lambda m, b=build: b(m), model))]
        prepared = jax.jit(build)(model)
        for n in sizes:
            q = _probabilities(n)
            for call, arg in (("cdf", solve(kernel, q)), ("ppf", q)):
                entries.append((call, n, _measure(
                    lambda o, v, c=call, m=method: _apply(m, c, o, v), prepared, arg)))
                if n == sizes[0]:
                    entries.append((f"build+{call}", n, _measure(
                        lambda mod, v, c=call, m=method, b=build: _apply(m, c, b(mod), v), model, arg)))
        for call, n, cost in entries:
            rows.append({"model": name, "method": method, "call": call, "n": n, **cost})
            print(f"  {method:7} {call:10} {n:6d} {fmt_time(cost['compile_s']):>9} {fmt_time(cost['run_s']):>9}",
                  flush=True)
    return rows


def accuracy() -> list[dict]:
    data = json.loads((ROOT / "tests" / "data" / "mixture_cdf_reference.json").read_text())
    rows = []
    hdr("Maximum relative error against frozen references")
    print(f"  {'(p, a, b, gamma)':32} {'table cdf':>10} {'kernel cdf':>11} {'table ppf':>10} {'kernel ppf':>11}")
    for case in data["values"]:
        p, a, b, g = case["params"]
        model = UnivariateGeneralizedHyperbolic.from_classical(mu=0.0, gamma=g, sigma=1.0, p=p, a=a, b=b)
        x, ref = np.array(case["x"]), np.array(case["cdf"])
        row = {"params": case["params"]}
        for method, build in BUILDERS.items():
            prepared = jax.jit(build)(model)
            for call, arg, truth in (("cdf", x, ref), ("ppf", ref, x)):
                got = np.asarray(_EVAL[method, call](prepared, jnp.asarray(arg)))
                error = np.abs(got / truth - 1)
                row[f"{method}_{call}"] = float(np.max(np.where(np.isnan(error), np.inf, error)))
        rows.append(row)
        print(f"  {str(tuple(case['params'])):32} {row['table_cdf']:10.1e} {row['kernel_cdf']:11.1e} "
              f"{row['table_ppf']:10.1e} {row['kernel_ppf']:11.1e}")
    return rows


_EVAL = {(m, c): jax.jit(lambda o, v, m=m, c=c: _apply(m, c, o, v)) for m in BUILDERS for c in ("cdf", "ppf")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="GH,NInvG", help=f"comma-separated subset of {','.join(_models())}")
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)))
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    models = _models()
    data = {"accuracy": accuracy(),
            "timing": [row for name in args.models.split(",") for row in timing(name, models[name], sizes)]}
    if args.save:
        print(save_result("mixture_cdf", data))
    if args.output:
        args.output.write_text(json.dumps({"system": system_info(), **data}, indent=2) + "\n")


if __name__ == "__main__":
    main()
