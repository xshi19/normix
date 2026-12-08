"""Run the ghyp and normix fits and cross-score the fitted parameters."""

import csv
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_enable_compilation_cache", False)

import normix
from normix import GeneralizedHyperbolic, NormalInverseGaussian
from benchmarks.ghyp_comparison.conversion import from_ghyp

HERE = Path(__file__).resolve().parent


def model_from_file(path, d, family):
    p, a, b, *normal = np.loadtxt(path)
    params = dict(
        mu=normal[:d],
        gamma=normal[d : 2 * d],
        sigma=np.reshape(normal[2 * d :], (d, d)),
    )
    if family == "NIG":
        return NormalInverseGaussian.from_classical(
            **params, mu_ig=np.sqrt(b / a), lam=b
        )
    return GeneralizedHyperbolic.from_classical(**params, p=p, a=a, b=b)


def classical(model):
    if isinstance(model, NormalInverseGaussian):
        p, a, b = -0.5, model.lam / model.mu_ig**2, model.lam
    else:
        p, a, b = model.p, model.a, model.b
    return dict(
        p=float(p),
        a=float(a),
        b=float(b),
        mu=model.mu.tolist(),
        gamma=model.gamma.tolist(),
        sigma=model.sigma().tolist(),
    )


def unit_mean_params(model):
    params = classical(model)
    m = float(model.subordinator().mean())
    params["a"] *= m
    params["b"] /= m
    for key in ("gamma", "sigma"):
        params[key] = (m * np.array(params[key])).tolist()
    return params


def write_params(model, path):
    params = classical(model)
    packed = np.concatenate(
        [np.ravel(params[key]) for key in ("p", "a", "b", "mu", "gamma", "sigma")]
    )
    np.savetxt(path, packed)


def stopping_check(start, x, options, path):
    fit = start.fit(x, tol=1e-9, **options)
    write_params(fit.model, path)
    return {
        "tol": 1e-9,
        "iterations": fit.n_iter,
        "converged": fit.converged,
        "ll_normix": float(jax.vmap(fit.model.log_prob)(x).sum()),
    }


def density_check():
    fixture = HERE.parents[1] / "tests" / "data" / "ghyp_logpdf.json"
    errors = {}
    for name, case in json.loads(fixture.read_text()).items():
        x, reference = np.array(case["x"]), np.array(case["logpdf"])
        errors[name] = {}
        for route in ("chi.psi", "alpha.bar", "alpha.delta"):
            model = from_ghyp(name[:-1], case[route])
            actual = jax.vmap(model.log_prob)(x)
            errors[name][route] = float(np.max(np.abs(actual - reference)))
    return errors


def fit_case(work, family, d, x):
    name = f"{family}{d}"
    start = model_from_file(work / f"{name}-start.txt", d, family)
    jax.block_until_ready((start, x))
    jax.clear_caches()
    options = dict(
        max_iter=300,
        e_step_backend="jax",
        m_step_backend="jax",
        regularization="a_eq_b",
        track_ll=True,
    )
    timings = []
    for _ in range(2):
        before = perf_counter()
        fit = start.fit(x, tol=1e-6, **options)
        jax.block_until_ready((fit.model, fit.param_changes, fit.log_likelihoods))
        timings.append(perf_counter() - before)
    write_params(fit.model, work / f"{name}-python.txt")
    r_model = model_from_file(work / f"{name}-R.txt", d, family)
    with (work / f"{name}-R.csv").open() as f:
        info = next(csv.DictReader(f))
    return {
        "ghyp": {
            "seconds": float(info["seconds"]),
            "iterations": int(info["n_iter"]),
            "converged": info["converged"] == "TRUE",
            "code": int(info["error_code"]),
            "ll_ghyp": float(info["ll"]),
            "ll_normix": float(jax.vmap(r_model.log_prob)(x).sum()),
            "params_unit_mean": unit_mean_params(r_model),
        },
        "normix": {
            "cold_seconds": timings[0],
            "warm_seconds": timings[1],
            "iterations": fit.n_iter,
            "converged": fit.converged,
            "solver_failed": fit.solver_failed,
            "diverged": fit.diverged,
            "ll_normix": float(jax.vmap(fit.model.log_prob)(x).sum()),
            "params_unit_mean": unit_mean_params(fit.model),
            "stopping_check": stopping_check(
                start, x, options, work / f"{name}-tight.txt"
            ),
        },
    }


def compare(work):
    subprocess.run(["Rscript", HERE / "compare.R", "fit", work], check=True)
    data = np.loadtxt(work / "returns.csv", delimiter=",", skiprows=1)
    fits = {}
    for d in (1, 3):
        x = jax.device_put(data[:, :d])
        for family in ("NIG", "GH"):
            fits[f"{family}{d}"] = fit_case(work, family, d, x)
    subprocess.run(["Rscript", HERE / "compare.R", "score", work], check=True)
    for name, pair in fits.items():
        pair["normix"]["ll_ghyp"] = float(
            (work / f"{name}-python-cross.txt").read_text()
        )
        pair["normix"]["stopping_check"]["ll_ghyp"] = float(
            (work / f"{name}-tight-cross.txt").read_text()
        )
        r = pair["ghyp"]["params_unit_mean"]
        py = pair["normix"]["params_unit_mean"]
        pair["max_abs_param_difference"] = {
            key: float(np.max(np.abs(np.array(r[key]) - py[key]))) for key in r
        }
    r_version, ghyp_version = (work / "versions.txt").read_text().splitlines()
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    return {
        "environment": dict(
            cpu=cpu,
            logical_cpus=os.cpu_count(),
            backend=jax.default_backend(),
            python=platform.python_version(),
            jax=jax.__version__,
            normix=normix.__version__,
            R=r_version,
            ghyp=ghyp_version,
        ),
        "data": dict(
            dataset="smi.stocks",
            columns=["Novartis", "CS", "Nestle"],
            observations=len(data),
            units="percentage log returns",
        ),
        "fits": fits,
        "grid_max_abs_logpdf_difference": density_check(),
    }


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.json"
    with TemporaryDirectory() as directory:
        results = compare(Path(directory))
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
