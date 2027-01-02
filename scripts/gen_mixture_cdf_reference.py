r"""Generate reference tail probabilities and derivatives for scalar normal mixtures.

Writes ``tests/data/mixture_cdf_reference.json``. Run with mpmath available:

    uv run --with mpmath python scripts/gen_mixture_cdf_reference.py

The integral :math:`P(X\le x)=E[\Phi((x-\gamma Y)/\sqrt Y)]` is evaluated with
dense fixed panels in :math:`\log Y`, split at many roots of the conditional
score. Normalizers come from 40-digit mpmath. All cases use :math:`\mu=0` and
:math:`\sigma=1`. Derivatives are of :math:`\log P(X\le x)` in ``(x, gamma, p, a, b)``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "mixture_cdf_reference.json"
mp.mp.dps = 40
np.seterr(all="ignore")
GL_X, GL_W = np.polynomial.legendre.leggauss(12)
_HALF = np.geomspace(0.25, 40, 30)
LEVELS = np.concatenate([-_HALF[::-1], [0.], _HALF])
TARGETS = (0.2, 1e-3, 1e-6, 1e-10)

CASES = [
    (-0.7, 1.5, 2.0, -0.5),
    (3.0, 2.0, 2.0, 0.0),
    (1.0, 2.0, 1.0, 0.8),
    (-0.5, 1e-4, 1.0, 1.0),
    (-0.5, 1e-6, 1.0, -1.0),
    (-0.5, 1e-20, 1.0, -1.0),
    (-0.25, 1e-30, 0.5, 0.0),
    (-0.5, 1e-8, 1e-8, -1.0),
    (0.0, 1e-20, 1.0, -1.0),
    (0.0, 1e-100, 1.0, 0.0),
    (0.003, 1e-60, 1.0, 1.0),
    (-2.0, 100.0, 100.0, -100.0),
    (10.0, 1.0, 1.0, -1000.0),
    (-3.0, 1e8, 1.0, 1.0),
    (1.3, 2.0, 1e-15, 0.5),
    (-1.5, 0.0, 2.0, -0.5),
    (-1.01, 0.0, 2.0, 1.0),
    (-1.001, 0.0, 2.0, -1.0),
    (-0.3, 0.0, 2.0, -1.0),
    (-0.5, 0.0, 2.0, -3.0),
    (-0.05, 0.0, 0.1, 20.0),
    (-5.0, 0.0, 10.0, -1000.0),
    (0.1, 0.2, 0.0, 0.0),
    (0.05, 0.1, 0.0, 20.0),
    (0.3, 0.6, 0.0, -1.0),
    (1.2, 2.0, 0.0, 1.0),
    (2.0, 4.0, 0.0, -300.0),
    (30.0, 60.0, 0.0, -2.0),
]
GRADIENT_CASES = [
    (-0.7, 1.5, 2.0, -0.5),
    (1.0, 2.0, 1.0, 0.8),
    (-0.5, 1e-4, 1.0, -1.0),
    (-1.5, 1e-12, 2.0, 0.0),
    (1.3, 2.0, 1e-15, 0.5),
    (-1.5, 0.0, 2.0, -0.5),
    (-1.2, 0.0, 2.0, 0.7),
    (1.2, 2.0, 0.0, 1.0),
    (2.0, 4.0, 0.0, -300.0),
]


class Law:
    def __init__(self, p, a, b, g):
        self.p, self.A, self.B, self.g = p, a / 2, b / 2, g
        P, A, B = mp.mpf(p), mp.mpf(a), mp.mpf(b)
        if a == 0:
            log_z, self.u0 = mp.loggamma(-P) + P * mp.log(B / 2), math.log(self.B / -p)
        elif b == 0:
            log_z, self.u0 = mp.loggamma(P) - P * mp.log(A / 2), math.log(p / self.A)
        else:
            k = mp.sqrt(A) * mp.sqrt(B)
            log_z = mp.log(2) + P / 2 * mp.log(B / A) + mp.log(mp.besselk(P, k))
            self.u0 = 0.5 * (math.log(b) - math.log(a)) + math.asinh(p / float(k))
        self.log_z = float(log_z)
        peak = float(self.logf(self.u0))
        self.lo, self.hi = self._edge(-1, peak - 160), self._edge(1, peak - 160)
        step = min(0.25, 2 / math.sqrt(math.hypot(p, math.sqrt(a) * math.sqrt(b))))
        self.base = np.linspace(self.lo, self.hi, max(8, math.ceil((self.hi - self.lo) / step)) + 1)

    def logf(self, u):
        out = self.p * np.asarray(u) - self.log_z
        if self.A:
            out = out - self.A * np.exp(u)
        if self.B:
            out = out - self.B * np.exp(-u)
        return out

    def _edge(self, side, level):
        d, cap = 1.0, 680.0 - side * self.u0
        while d < cap and self.logf(self.u0 + side * d) > level:
            d *= 2
        end = self.u0 + side * min(d, cap)
        if self.logf(end) > level:
            return end
        return brentq(lambda u: max(float(self.logf(u)), -1e300) - level, *sorted((self.u0, end)))

    def roots(self, x):
        g, c = self.g, LEVELS
        if g == 0:
            r = x / c
            return 2 * np.log(r[np.isfinite(r) & (r > 0)])
        disc = np.sqrt(np.maximum(c * c + 4 * g * x, 0.0))
        out = []
        for s in (1, -1):
            qq = -0.5 * (c + s * disc)
            for r in (qq / g, -x / qq):
                out.append(2 * np.log(r[np.isfinite(r) & (r > 0)]))
        if x * g < 0:
            out.append(math.log(-x / g) + np.linspace(-6, 6, 25))
        return np.concatenate(out)

    def nodes(self, x):
        extra = self.roots(x)
        cuts = np.unique(np.concatenate([self.base, extra[(extra > self.lo) & (extra < self.hi)]]))
        mid, half = 0.5 * (cuts[1:] + cuts[:-1]), 0.5 * np.diff(cuts)
        u = (mid[:, None] + half[:, None] * GL_X).ravel()
        return u, (half[:, None] * GL_W).ravel() * np.exp(self.logf(u))

    def score(self, x, u):
        r = np.exp(0.5 * u)
        return x / r - self.g * r

    def cdf(self, x):
        u, w = self.nodes(x)
        total = float(np.dot(w, ndtr(self.score(x, u))))
        if self.A == 0:
            limit = 0.5 if self.g == 0 else float(ndtr(self.score(x, self.hi)))
            total += math.exp(self.logf(self.hi)) / -self.p * limit
        if self.B == 0:
            limit = 0.5 if x == 0 else float(ndtr(self.score(x, self.lo)))
            total += math.exp(self.logf(self.lo)) / self.p * limit
        return total

    def ppf(self, q):
        h = 1e-3 * math.exp(0.5 * self.u0)

        def f(t):
            return math.log(max(self.cdf(h * math.sinh(t)), 1e-320)) - math.log(q)

        lo, hi = -4.0, 4.0
        while f(lo) > 0:
            lo *= 2
        while f(hi) < 0:
            hi *= 2
        return h * math.sinh(brentq(f, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=500))

    def gradient(self, x):
        u, w = self.nodes(x)
        r = np.exp(0.5 * u)
        y, z = r * r, self.score(x, u)
        phi, dens = ndtr(z), np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        F = (w * phi).sum()
        c = (phi - F) * w

        def cov(t):
            return (c * (t - (w * t).sum())).sum()

        out = [(w * dens / r).sum(), -(w * dens * r).sum(), cov(u), -cov(y) / 2, -cov(1 / y) / 2]
        return [float(v / F) for v in out]


def main():
    values, gradients = [], []
    for case in CASES:
        law = Law(*case)
        xs = [law.ppf(q) for q in TARGETS]
        values.append({"params": case, "x": xs, "cdf": [law.cdf(x) for x in xs]})
    for case in GRADIENT_CASES:
        law = Law(*case)
        xs = [law.ppf(q) for q in (0.3, 1e-6)]
        gradients.append({"params": case, "x": xs, "dlogcdf": [law.gradient(x) for x in xs]})
    OUT.write_text(json.dumps({"dps": 40, "generated_by": "scripts/gen_mixture_cdf_reference.py",
                               "order": ["p", "a", "b", "gamma"], "values": values,
                               "gradients": gradients}, indent=1) + "\n")


if __name__ == "__main__":
    main()
