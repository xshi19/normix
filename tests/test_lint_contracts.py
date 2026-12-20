"""Project lint and numerical source contracts. Historical examples run in shallow clones."""
import ast
import doctest
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _ruff(*args, source=None):
    return subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--no-cache", *args],
        cwd=ROOT, input=source, capture_output=True, text=True,
    )


def test_project_ruff():
    result = _ruff("normix/", "tests/")
    assert result.returncode == 0, result.stdout + result.stderr


# acdad61 replaced the production kve path. SciPy remains an independent test oracle.
@pytest.mark.parametrize("api", ["kv", "kve"])
def test_bessel_import_policy(api):
    old = f"from scipy.special import {api} as bessel\nvalue = bessel(0.5, 1.0)\n"
    new = "from normix.utils.bessel import log_kv\nvalue = log_kv(0.5, 1.0)\n"
    for path, source, banned in [
        ("normix/utils/bessel.py", old, True),
        ("normix/example.py", new, False),
        ("tests/test_bessel_contract.py", old, False),
    ]:
        result = _ruff("--stdin-filename", path, "-", source=source)
        assert result.returncode == int(banned), result.stdout + result.stderr
        if banned:
            assert "TID251" in result.stdout and f"scipy.special.{api}" in result.stdout


def _bind_import(node, names):
    if isinstance(node, ast.Import):
        for alias in node.names:
            root = alias.name.split(".")[0]
            names[alias.asname or root] = alias.name if alias.asname else root
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            module = "." * node.level + (node.module or "")
            names[alias.asname or alias.name] = f"{module}.{alias.name}"


def _name(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id, "")
    if isinstance(node, ast.Attribute):
        return f"{_name(node.value, names)}.{node.attr}"
    return ""


def _scaled_cdfs(tree):
    def scan(node, names):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.pop(node.name, None)
            names = names.copy()
        elif isinstance(node, ast.Lambda):
            names = names.copy()
        if isinstance(node, ast.arg):
            names.pop(node.arg, None)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.pop(node.id, None)
        _bind_import(node, names)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            calls = {_name(x.func, names) for x in (node.left, node.right) if isinstance(x, ast.Call)}
            if (calls & {"math.exp", "numpy.exp", "jax.numpy.exp"}
                    and calls & {"scipy.stats.norm.cdf", "jax.scipy.stats.norm.cdf"}):
                yield node.lineno
        for child in ast.iter_child_nodes(node):
            yield from scan(child, names)

    return list(scan(tree, {}))


def _doctest_x64(tree):
    findings = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = ast.get_docstring(node, clean=False)
        if not doc or ">>>" not in doc:
            continue
        names = {}
        enabled = False
        for example in doctest.DocTestParser().get_examples(doc):
            if example.options.get(doctest.SKIP):
                continue
            for stmt in ast.parse(example.source).body:
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    _bind_import(stmt, names)
                    modules = ([stmt.module or ""] if isinstance(stmt, ast.ImportFrom)
                               else [alias.name for alias in stmt.names])
                    if not enabled and any(m.split(".")[0] == "normix" for m in modules):
                        findings.append(node.body[0].lineno + example.lineno + stmt.lineno - 1)
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    call = stmt.value
                    if (_name(call.func, names) == "jax.config.update" and len(call.args) == 2
                            and isinstance(call.args[0], ast.Constant)
                            and call.args[0].value == "jax_enable_x64"):
                        enabled = isinstance(call.args[1], ast.Constant) and call.args[1].value is True
    return findings


def _missing_callbacks(tree):
    loops = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name == "_multistart_loop"]
    assert len(loops) == 1, "Locate the multistart retry path in solvers.py"
    solver = "normix.fitting.solvers.solve_bregman"
    names = {"solve_bregman": solver}
    for node in tree.body:
        _bind_import(node, names)
    for node in ast.walk(loops[0]):
        _bind_import(node, names)

    calls = [node for node in ast.walk(loops[0])
             if isinstance(node, ast.Call) and _name(node.func, names) == solver]
    assert calls, "Check derivative forwarding at the new solver entry point"
    findings = []
    for call in calls:
        forwarded = {kw.arg for kw in call.keywords
                     if isinstance(kw.value, ast.Name) and kw.value.id == kw.arg}
        if not {"grad_fn", "hess_fn"} <= forwarded:
            findings.append(call.lineno)
    return findings


def _production_sources():
    """Parse each production module with a repository-relative identifier."""
    for path in sorted((ROOT / "normix").rglob("*.py")):
        yield path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(), filename=str(path))


def test_production_numerical_contracts():
    """Check stability, doctest precision and solver callbacks in production."""
    findings = []
    for relative, tree in _production_sources():
        for line in _scaled_cdfs(tree):
            findings.append(f"{relative}:{line}: use exp(log_scale + log_ndtr(t))")
        for line in _doctest_x64(tree):
            findings.append(f"{relative}:{line}: enable jax_enable_x64 before importing normix")
    path = Path("normix/fitting/solvers.py")
    for line in _missing_callbacks(ast.parse((ROOT / path).read_text())):
        findings.append(f"{path}:{line}: forward grad_fn and hess_fn to solve_bregman")
    assert not findings, "\n".join(findings)


# 02d2a8e repaired the inverse Gaussian CDF when its exponential scale overflows.
@pytest.mark.parametrize(("expression", "bad"), [
    ("jnp.exp(a) * jax.scipy.stats.norm.cdf(t)", True),
    ("phi(t) * jnp.exp(a)", True),
    ("jnp.exp(a + jax.scipy.special.log_ndtr(t))", False),
    ("custom.exp(a) * phi(t)", False),
])
def test_scaled_cdf_examples(expression, bad):
    imports = "import jax\nimport jax.numpy as jnp\nfrom jax.scipy.stats.norm import cdf as phi\n"
    assert bool(_scaled_cdfs(ast.parse(imports + expression))) == bad


def test_unrelated_cdf_in_local_scope():
    source = """import numpy as np
from scipy.stats import norm
def scaled(norm):
    return np.exp(a) * norm.cdf(t)
"""
    assert not _scaled_cdfs(ast.parse(source))


# 8bfcaa1 made the Bessel symmetry example meet its 1e-10 tolerance in isolation.
@pytest.mark.parametrize(("setup", "late", "bad"), [
    ("", "", True),
    (">>> jax.config.update('jax_enable_x64', True)", "", False),
    (">>> jax.config.update('jax_enable_x64', False)", "", True),
    ("Enable jax_enable_x64 first.", ">>> jax.config.update('jax_enable_x64', True)", True),
])
def test_doctest_precision_examples(setup, late, bad):
    doc = f">>> import jax\n{setup}\n>>> from normix import log_kv\n{late}"
    assert bool(_doctest_x64(ast.parse(repr(doc)))) == bad


# e51c1a7 omitted both callbacks on the final retry. 7c5deac (#173) restored them.
@pytest.mark.parametrize(("retry", "bad"), [
    ("solve_bregman(f, eta, starts[0])", True),
    ("solvers.solve_bregman(f, eta, starts[0], grad_fn=grad_fn, hess_fn=None)", True),
    ("solve_bregman(f, eta, starts[0], grad_fn=grad_fn, hess_fn=hess_fn)", False),
])
def test_multistart_callback_examples(retry, bad):
    source = f"""from normix.fitting import solvers
def _multistart_loop(f, eta, starts, *, grad_fn, hess_fn):
    for t0 in starts:
        solve_bregman(f, eta, t0, grad_fn=grad_fn, hess_fn=hess_fn)
    return {retry}
"""
    assert bool(_missing_callbacks(ast.parse(source))) == bad


_EPS = {"LOG_EPS", "TINY"}
_BOUNDS = _EPS | {"GIG_CLAMP_LO", "GIG_CLAMP_HI", "THETA_FLOOR",
                  "B_POST_FLOOR", "SAFE_DENOMINATOR", "D_FLOOR"}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_ASSIGNMENTS = (ast.Assign, ast.AnnAssign, ast.NamedExpr)


def _scope_nodes(scope):
    """Walk one scope, visiting each right side before its assignment binds names."""
    for node in ast.iter_child_nodes(scope):
        if isinstance(node, _ASSIGNMENTS):
            yield from _scope_nodes(node)
            yield node
            continue
        yield node
        if not isinstance(node, _SCOPES):
            yield from _scope_nodes(node)


def _floor_name(node, names):
    """Resolve imports, local aliases, signed bounds and the two literal epsilons."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _floor_name(node.operand, names)
    if isinstance(node, ast.Constant):
        return {1e-30: "LOG_EPS", 1e-300: "TINY"}.get(node.value, "")
    if isinstance(node, ast.Attribute) and node.attr in {"tiny", "eps"}:
        return node.attr
    name = _name(node, names)
    module, _, attr = name.rpartition(".")
    if module.endswith(".constants") or module in {"constants", "normix.utils"}:
        return attr
    return name


def _zero_tests(nodes):
    """Collect parameters compared for equality to zero or nonpositivity."""
    zero = set()
    for node in nodes:
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = node.left, node.comparators[0]
            for x, y, op in ((left, right, ast.LtE), (right, left, ast.GtE)):
                if (isinstance(node.ops[0], (ast.Eq, op))
                        and isinstance(y, ast.Constant) and y.value == 0):
                    zero.add(ast.unparse(x))
    return zero


def _floor_call(node, names, zero):
    """Prefer a paired endpoint diagnostic over a generic clamp or argument."""
    module, _, func = _floor_name(node.func, names).rpartition(".")
    args = [*node.args, *(kw.value for kw in node.keywords)]
    keys = {_floor_name(arg, names) for arg in args}
    clamp = (not module and func in {"min", "max"}) or (
        module in {"numpy", "jax.numpy", "xp"} and func in {"maximum", "minimum", "clip"})
    if clamp:
        small = any(isinstance(a, ast.Constant) and isinstance(a.value, float)
                    and 0 < a.value < 1 for a in args)
        bounded = keys & (_BOUNDS | {"floor"})
        if zero and (bounded or small or keys & {"tiny", "eps"}):
            for arg in args:
                if any(ast.unparse(x) in zero for x in ast.walk(arg)
                       if isinstance(x, (ast.Name, ast.Attribute, ast.Subscript))):
                    return "NF005"
        if bounded:
            return "NF003"
    if keys & _EPS or any(kw.arg == "floor" for kw in node.keywords):
        return "NF002"


def _bindings(node):
    """Yield simple local bindings, including annotated assignments."""
    if isinstance(node, _ASSIGNMENTS):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and node.value is not None:
                yield target.id, node.value


def _floor_sites(tree):
    """Yield qualified scope, line, rule and expression for each floor site."""
    def scan(scope, path, names):
        """Resolve bindings locally and pair zero tests only within this scope."""
        nodes = list(_scope_nodes(scope))
        zero = _zero_tests(nodes)

        def key(expr):
            """Read an expression in the current import and alias environment."""
            return _floor_name(expr, names)

        def split(expr):
            """Identify selection between the two generic epsilons."""
            return isinstance(expr, ast.IfExp) and {key(expr.body), key(expr.orelse)} == _EPS

        for node in nodes:
            rule = None
            expr = node
            if isinstance(node, _SCOPES):
                name = getattr(node, "name", "<lambda>")
                names.pop(name, None)
                yield from scan(node, (*path, name), names.copy())
            elif isinstance(node, ast.arg):
                names[node.arg] = node.arg if node.arg in {"xp", "floor"} else ""
                if node.arg == "floor":
                    rule, expr = "NF002", ast.Name(id="floor")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                _bind_import(node, names)
            elif isinstance(node, _ASSIGNMENTS):
                for name, value in _bindings(node):
                    names[name] = "floor" if split(value) else key(value)
            elif isinstance(node, ast.If):
                other = {k: v for stmt in node.orelse for k, v in _bindings(stmt)}
                for stmt in node.body:
                    for name, value in _bindings(stmt):
                        choice = ast.IfExp(node.test, value, other.get(name, ast.Name(id=name)))
                        if split(choice):
                            yield ".".join(path), node.lineno, "NF001", ast.unparse(choice)
            elif split(node):
                rule = "NF001"
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                if {key(node.left), key(node.right)} & _EPS:
                    rule = "NF004"
            elif isinstance(node, ast.Compare):
                if any(key(x) in _EPS for x in (node.left, *node.comparators)):
                    rule = "NF006"
            elif isinstance(node, ast.Call):
                rule = _floor_call(node, names, zero)
            if rule:
                yield ".".join(path), node.lineno, rule, ast.unparse(expr)

    names = {name: name for name in _BOUNDS | {"min", "max", "xp", "tiny", "eps"}}
    yield from scan(tree, (), names)


def _site(path, scope, rule, expression):
    """Match expression structure independently of formatting and line numbers."""
    return path, scope, rule, ast.dump(ast.parse(expression, mode="eval"))


_GAMMA = "normix/distributions/gamma.py"
_GH = "normix/distributions/generalized_hyperbolic.py"
_GIG = "normix/distributions/generalized_inverse_gaussian.py"
_INVG = "normix/distributions/inverse_gamma.py"
_IG = "normix/distributions/inverse_gaussian.py"
_NIG = "normix/distributions/normal_inverse_gaussian.py"
_ENB = "normix/finance/diversification.py"
_SOLVERS = "normix/fitting/solvers.py"
_FACTOR = "normix/mixtures/factor.py"
_JOINT = "normix/mixtures/joint.py"
_MARGINAL = "normix/mixtures/marginal.py"
_GAMMAINC = "normix/utils/gammainc.py"
_BESSEL = "normix/utils/bessel.py"
_STUDENT = "normix/distributions/student_t.py"

PERMITTED_FLOORS = {
    _site(_GAMMA, "_newton_digamma.body", "NF003",
          "jnp.maximum(alpha - f / fp, LOG_EPS)"): ("solver", "Newton iterate"),
    _site(_GAMMA, "_newton_digamma_cpu", "NF006", "abs(fp) < 1e-30"): ("solver", "Newton derivative guard"),
    _site(_GH, "GeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(j_nig.lam / j_nig.mu_ig ** 2, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GH, "GeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(j_nig.lam, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GH, "GeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(2.0 * j_vg.beta, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GH, "GeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(2.0 * j_ninvg.beta, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GH, "FactorGeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(nig.lam / nig.mu_ig ** 2, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GH, "FactorGeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(nig.lam, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GH, "FactorGeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(2.0 * vg.beta, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GH, "FactorGeneralizedHyperbolic.default_init", "NF003",
          "jnp.clip(2.0 * ninvg.beta, GIG_CLAMP_LO, GIG_CLAMP_HI)"): ("solver", "E17 fit seed"),
    _site(_GIG, "GeneralizedInverseGaussian._from_expectation_unchecked", "NF003",
          "jnp.minimum(theta0_scaled[1], THETA_FLOOR)"): ("solver", "GIG warm start"),
    _site(_GIG, "GeneralizedInverseGaussian._from_expectation_unchecked", "NF003",
          "jnp.minimum(theta0_scaled[2], THETA_FLOOR)"): ("solver", "GIG warm start"),
    _site(_GIG, "GeneralizedInverseGaussian._initial_guesses", "NF003",
          "jnp.minimum(seeds[:, 1:], THETA_FLOOR)"): ("solver", "GIG multistart seeds"),
    _site(_SOLVERS, "_reparam_coeffs", "NF003",
          "jnp.maximum(hi_safe - lo_safe, LOG_EPS)"): ("solver", "bound span"),
    _site(_SOLVERS, "_setup_reparam.to_phi", "NF003",
          "jnp.clip((theta - lo_safe) / span, LOG_EPS, 1.0 - LOG_EPS)"): ("solver", "logit initialization"),
    _site(_SOLVERS, "_setup_reparam.to_phi", "NF003",
          "jnp.maximum(-theta, LOG_EPS)"): ("solver", "negative exponential initialization"),
    _site(_SOLVERS, "_setup_reparam.to_phi", "NF003",
          "jnp.maximum(theta, LOG_EPS)"): ("solver", "positive exponential initialization"),
    _site(_SOLVERS, "_jax_newton_raw._lm_step", "NF003",
          "jnp.maximum(jnp.max(jnp.abs(g)), LOG_EPS)"): ("solver", "initial damping"),
    _site(_FACTOR, "FactorNormalMixture._floored_posterior_gig_params", "NF003",
          "jnp.maximum(b_post, B_POST_FLOOR)"): ("model", "E12"),
    _site(_FACTOR, "FactorNormalMixture._mstep_factor_params", "NF003",
          "jnp.minimum(denom, -SAFE_DENOMINATOR)"): ("solver", "M-step denominator"),
    _site(_FACTOR, "FactorNormalMixture._mstep_factor_params", "NF003",
          "jnp.maximum(diag_R, D_FLOOR)"): ("model", "BC3 factor M-step"),
    _site(_FACTOR, "FactorNormalMixture.default_init", "NF003",
          "jnp.maximum(top_vals - rest_mean, D_FLOOR)"): ("solver", "initial loadings"),
    _site(_FACTOR, "FactorNormalMixture.default_init", "NF003",
          "jnp.maximum(jnp.diag(S) - jnp.sum(F ** 2, axis=1), D_FLOOR)"): ("solver", "initial diagonal"),
    _site(_JOINT, "JointNormalMixture._floored_posterior_gig_params", "NF003",
          "jnp.maximum(b_post, B_POST_FLOOR)"): ("model", "E12"),
    _site(_JOINT, "JointNormalMixture._mstep_normal_params", "NF003",
          "jnp.maximum(jnp.abs(D), SAFE_DENOMINATOR)"): ("solver", "M-step denominator"),
    _site(_GAMMAINC, "gammaincinv", "NF003",
          "jnp.clip(q_b, 1e-300, 1.0 - 1e-300)"): ("solver", "quantile seed probability"),
    _site(_GAMMAINC, "gammaincinv", "NF003", "jnp.maximum(x0, LOG_EPS)"): ("solver", "quantile seed"),
}

LEGACY_FLOORS = Counter([
    _site(_GAMMA, "Gamma.mode", "NF003", "jnp.maximum((self.alpha - 1.0) / self.beta, LOG_EPS)"),
    _site(_GAMMA, "Gamma.from_expectation", "NF003",
          "jnp.maximum(jnp.asarray(alpha, dtype=jnp.float64), LOG_EPS)"),
    _site(_GAMMA, "Gamma.from_expectation", "NF003", "jnp.maximum(alpha / eta2, LOG_EPS)"),
    _site(_GAMMA, "Gamma.from_expectation", "NF003", "jnp.maximum(alpha / eta_target[1], LOG_EPS)"),
    _site(_GH, "GeneralizedHyperbolic._build_rescaled", "NF003",
          "jnp.clip(j.a / scale, GIG_CLAMP_LO, GIG_CLAMP_HI)"),
    _site(_GH, "GeneralizedHyperbolic._build_rescaled", "NF003",
          "jnp.clip(j.b * scale, GIG_CLAMP_LO, GIG_CLAMP_HI)"),
    _site(_GH, "FactorGeneralizedHyperbolic._build_rescaled", "NF003",
          "jnp.clip(self.a / scale, GIG_CLAMP_LO, GIG_CLAMP_HI)"),
    _site(_GH, "FactorGeneralizedHyperbolic._build_rescaled", "NF003",
          "jnp.clip(self.b * scale, GIG_CLAMP_LO, GIG_CLAMP_HI)"),
    _site(_GIG, "_gig_rvs_boundary", "NF003", "jnp.maximum(p, LOG_EPS)"),
    _site(_GIG, "_gig_rvs_boundary", "NF005", "jnp.maximum(a / 2.0, LOG_EPS)"),
    _site(_GIG, "_gig_rvs_boundary", "NF003", "jnp.maximum(-p, LOG_EPS)"),
    _site(_GIG, "_gig_rvs_boundary", "NF005", "jnp.maximum(b / 2.0, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._gig_layout_eta_split", "NF003", "jnp.maximum(p, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._gig_layout_eta_split", "NF003", "jnp.maximum(a / 2.0, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._gig_layout_eta_split", "NF003", "jnp.maximum(-p, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._gig_layout_eta_split", "NF003", "jnp.maximum(b / 2.0, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_from_theta", "NF002",
          "GeneralizedInverseGaussian._unpack_safe(theta, jnp, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_from_theta", "NF003", "jnp.maximum(p, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_from_theta", "NF003",
          "jnp.maximum(a / 2.0, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_from_theta", "NF003", "jnp.maximum(-p, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_from_theta", "NF003",
          "jnp.maximum(b / 2.0, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._unpack_safe", "NF002", "floor"),
    _site(_GIG, "GeneralizedInverseGaussian._unpack_safe", "NF003", "xp.maximum(-2.0 * theta[1], floor)"),
    _site(_GIG, "GeneralizedInverseGaussian._unpack_safe", "NF003", "xp.maximum(-2.0 * theta[2], floor)"),
    _site(_GIG, "GeneralizedInverseGaussian._grad_log_partition", "NF002",
          "cls._unpack_safe(theta, jnp, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._hessian_log_partition", "NF002",
          "cls._unpack_safe(theta, jnp, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_cpu", "NF003", "max(p, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_cpu", "NF003", "max(a / 2.0, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_cpu", "NF003", "max(-p, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_cpu", "NF003", "max(b / 2.0, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._log_partition_cpu", "NF002", "cls._unpack_safe(theta, np, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._grad_log_partition_cpu", "NF002",
          "cls._unpack_safe(theta, np, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._hessian_log_partition_cpu", "NF002",
          "cls._unpack_safe(theta, np, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._eta_psi_from_pab_jax", "NF003",
          "jnp.maximum(jnp.asarray(a, dtype=jnp.float64), LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._eta_psi_from_pab_jax", "NF003",
          "jnp.maximum(jnp.asarray(b, dtype=jnp.float64), LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._expectation_params_batch_cpu", "NF003", "np.maximum(a, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._expectation_params_batch_cpu", "NF003", "np.maximum(b, TINY)"),
    _site(_GIG, "GeneralizedInverseGaussian._psi_from_log_k", "NF002", "floor"),
    _site(_GIG, "GeneralizedInverseGaussian._psi_from_log_k", "NF003", "xp.maximum(a, floor)"),
    _site(_GIG, "GeneralizedInverseGaussian._psi_from_log_k", "NF003", "xp.maximum(b, floor)"),
    _site(_GIG, "GeneralizedInverseGaussian.raw_moment", "NF003", "jnp.maximum(self.a, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian.raw_moment", "NF003", "jnp.maximum(self.b, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian.raw_moments", "NF003", "jnp.maximum(self.a, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian.raw_moments", "NF003", "jnp.maximum(self.b, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._cdf_or_ppf._degen", "NF003", "jnp.maximum(p, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._cdf_or_ppf._degen", "NF003", "jnp.maximum(a / 2.0, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._cdf_or_ppf._degen", "NF003", "jnp.maximum(-p, LOG_EPS)"),
    _site(_GIG, "GeneralizedInverseGaussian._cdf_or_ppf._degen", "NF003", "jnp.maximum(b / 2.0, LOG_EPS)"),
    _site(_INVG, "InverseGamma.from_expectation", "NF003",
          "jnp.maximum(jnp.asarray(alpha, dtype=jnp.float64), LOG_EPS)"),
    _site(_INVG, "InverseGamma.from_expectation", "NF003", "jnp.maximum(alpha / -eta1, LOG_EPS)"),
    _site(_IG, "InverseGaussian._log_partition_from_theta", "NF003", "jnp.maximum(b, LOG_EPS)"),
    _site(_IG, "InverseGaussian._grad_log_partition", "NF003", "jnp.maximum(-2.0 * theta[1], LOG_EPS)"),
    _site(_IG, "InverseGaussian._grad_log_partition", "NF003", "jnp.maximum(a, LOG_EPS)"),
    _site(_IG, "InverseGaussian._hessian_log_partition", "NF003", "jnp.maximum(-2.0 * theta[0], LOG_EPS)"),
    _site(_IG, "InverseGaussian._hessian_log_partition", "NF003", "jnp.maximum(-2.0 * theta[1], LOG_EPS)"),
    _site(_IG, "InverseGaussian._hessian_log_partition", "NF003", "jnp.maximum(sqrt_ab, LOG_EPS)"),
    _site(_IG, "InverseGaussian.from_expectation", "NF003", "jnp.maximum(mu, LOG_EPS)"),
    _site(_IG, "InverseGaussian.from_expectation", "NF003", "jnp.maximum(lam, LOG_EPS)"),
    _site(_NIG, "JointNormalInverseGaussian._log_partition_from_theta", "NF004", "2.0 * sqrt_ab + LOG_EPS"),
    _site(_NIG, "JointNormalInverseGaussian._log_partition_from_theta", "NF004", "b + LOG_EPS"),
    _site(_NIG, "JointNormalInverseGaussian._log_partition_from_theta", "NF004", "a + LOG_EPS"),
    _site(_NIG, "JointNormalInverseGaussian.from_natural", "NF003", "jnp.maximum(a_ig, 1e-30)"),
    _site(_ENB, "MinimumTorsion.decompose", "NF003", "jnp.maximum(jnp.max(h), LOG_EPS)"),
    _site(_ENB, "MinimumTorsion.decompose", "NF003", "jnp.maximum(jnp.max(jnp.abs(S)), LOG_EPS)"),
    _site(_ENB, "MinimumTorsion.decompose", "NF003", "jnp.maximum(jnp.max(S_psd), LOG_EPS)"),
    _site(_ENB, "PCATorsion.decompose", "NF003", "jnp.maximum(jnp.max(jnp.abs(lam)), LOG_EPS)"),
    _site(_ENB, "_enb_core", "NF003", "jnp.maximum(total, LOG_EPS)"),
    _site(_ENB, "_enb_core", "NF003", "jnp.maximum(p, LOG_EPS)"),
    _site(_ENB, "_enb_core", "NF006", "total > LOG_EPS"),
    _site(_ENB, "VarianceENB.evaluate_covariance", "NF006", "total > LOG_EPS"),
    _site(_FACTOR, "FactorNormalMixture._check_init_args", "NF003",
          "jnp.maximum(jnp.asarray(D, dtype=jnp.float64), D_FLOOR)"),
    _site(_FACTOR, "FactorNormalMixture._e_step_subordinator_cpu", "NF002",
          "GIG._psi_from_log_k(log_k, p_post, a_post, b_post, floor=TINY, xp=jnp)"),
    _site(_MARGINAL, "NormalMixture._e_step_subordinator_cpu", "NF002",
          "GIG._psi_from_log_k(log_k, p_post, a_post, b_post, floor=TINY, xp=jnp)"),
    _site(_GAMMAINC, "gammaincinv.body", "NF003", "jnp.maximum(x - f / jnp.exp(log_fp), LOG_EPS)"),
])


def _source_diagnostics(sources, scan, baseline, label, advice):
    """Consume one exception per occurrence and report both sides of a mismatch."""
    remaining = baseline.copy()
    for path, tree in sources:
        for scope, line, rule, expression in scan(path, tree):
            site = _site(path, scope, rule, expression)
            if remaining[site]:
                remaining[site] -= 1
            else:
                yield f"{path}:{line}: {scope} {rule} {expression} — {advice}"
    for path, scope, rule, expression in remaining.elements():
        yield f"{path}: {scope} {rule} stale {label} entry — remove {expression}"


def _floor_diagnostics(sources, permitted, legacy):
    return _source_diagnostics(
        sources, lambda path, tree: _floor_sites(tree), Counter(permitted.keys()) + legacy,
        "floor", "preserve the input or review a solver, model or discarded-branch guard",
    )


def test_no_unreviewed_parameter_floors():
    """Freeze reviewed safeguards and require removal of obsolete legacy entries."""
    assert all(category in {"solver", "model", "dummy"} and reason
               for category, reason in PERMITTED_FLOORS.values())
    assert LEGACY_FLOORS.keys().isdisjoint(PERMITTED_FLOORS)
    findings = list(_floor_diagnostics(_production_sources(), PERMITTED_FLOORS, LEGACY_FLOORS))
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize(("source", "rules"), [
    ("floor = TINY if xp is np else LOG_EPS", ["NF001"]),
    ("if xp is np:\n    floor = TINY\nelse:\n    floor = LOG_EPS\n"
     "xp.maximum(a, floor)", ["NF001", "NF003"]),
    ("guard = LOG_EPS\nif xp is np: guard = TINY", ["NF001"]),
    ("guard = TINY if xp is np else LOG_EPS\nxp.maximum(a, guard)", ["NF001", "NF003"]),
    ("def kernel(a, floor): return xp.maximum(a, floor)", ["NF002", "NF003"]),
    ("kernel(a, floor=guard)", ["NF002"]),
    ("kernel(a, TINY)", ["NF002"]),
    ("jnp.clip(j.a / scale, GIG_CLAMP_LO, GIG_CLAMP_HI)", ["NF003"]),
    ("jnp.log((b + LOG_EPS) / (a + LOG_EPS))", ["NF004", "NF004"]),
    ("jnp.log(TINY + a)", ["NF004"]),
    ("jnp.where(x == 0, limit, jnp.maximum(x, 1e-12))", ["NF005"]),
    ("a = max(x, LOG_EPS)\nif 0 >= x: a = limit", ["NF005"]),
    ("tiny = np.finfo(float).tiny\nnp.where(x <= 0, 0., np.maximum(x, tiny))", ["NF005"]),
    ("def mean(a): return jnp.maximum(a, LOG_EPS)", ["NF003"]),
    ("np.clip(x, 1e-300, 1.)", ["NF003"]),
    ("from numpy import clip as bound\nbound(x, 1e-300, 1.)", ["NF003"]),
    ("from normix.utils.constants import TINY as guard\nlower = guard\nmin(x, lower)", ["NF003"]),
    ("bound = -THETA_FLOOR\nxp.minimum(x, bound)", ["NF003"]),
    ("total > LOG_EPS", ["NF006"]),
    ("1e-30 >= total", ["NF006"]),
    ("def f(np): return np.clip(x, GIG_CLAMP_LO, 1.)", []),
    ("from numpy import clip as bound\nbound = other\nbound(x, GIG_CLAMP_LO, 1.)", []),
    ("def outer(x):\n    if x == 0: return limit\n"
     "    def inner(x): return jnp.maximum(x, LOG_EPS)", ["NF003"]),
    ("def f(x):\n    guard = LOG_EPS\n    return lambda y: max(y, guard)", ["NF003"]),
    ("def f(x):\n    guard = LOG_EPS\n    return lambda guard: max(x, guard)", []),
    ("floor = len(items)\nmax(n, floor)", []),
    ("from math import floor\nfloor(x)", []),
    ("jnp.where(x > 0, jnp.log(jnp.where(x > 0, x, 1.0)), limit)", []),
    ("jnp.maximum(x, 0.)", []),
])
def test_parameter_floor_examples(source, rules):
    """Exercise historical floors, PR #204, B3 and safe alternatives in isolation."""
    imports = "import numpy as np\nimport jax.numpy as jnp\n"
    sites = _floor_sites(ast.parse(imports + source))
    assert [rule for _, _, rule, _ in sites] == rules


def test_floor_alias_self_reassignment():
    """The right side still sees the previous value of the floor alias."""
    source = """guard = LOG_EPS
guard = xp.maximum(a, guard)
xp.maximum(b, guard)
"""
    assert list(_floor_sites(ast.parse(source))) == [("", 2, "NF003", "xp.maximum(a, guard)")]


def test_e12_floor_exception():
    """Allow the reviewed posterior expression once, in its original method only."""
    source = """import jax.numpy as jnp
class JointNormalMixture:
    def _floored_posterior_gig_params(self):
        return jnp.maximum( b_post, B_POST_FLOOR )
"""
    key = _site(_JOINT, "JointNormalMixture._floored_posterior_gig_params",
                "NF003", "jnp.maximum(b_post, B_POST_FLOOR)")
    assert PERMITTED_FLOORS[key] == ("model", "E12")
    reviewed = {key: PERMITTED_FLOORS[key]}
    sources = [(_JOINT, ast.parse(source))]
    assert not list(_floor_diagnostics(sources, reviewed, Counter()))
    assert len(list(_floor_diagnostics(sources * 2, reviewed, Counter()))) == 1
    assert len(list(_floor_diagnostics([], reviewed, Counter()))) == 1
    assert len(list(_floor_diagnostics([], {}, Counter([key])))) == 1
    for changed in (source.replace("b_post", "b_prior"), source.replace("_floored", "_other")):
        findings = list(_floor_diagnostics([(_JOINT, ast.parse(changed))], reviewed, Counter()))
        assert len(findings) == 2
        assert "stale" in findings[1]


PERMITTED_CUSTOM_VJP = {}


def _custom_vjp_sites(path, tree):
    """Resolve reverse-only decorators and calls in distribution mathematics."""
    if not (path.startswith(("normix/distributions/", "normix/mixtures/", "normix/utils/"))
            or path in {"normix/exponential_family.py", "normix/divergences.py"}):
        return

    def scan(node, parents, names):
        decorators = getattr(node, "decorator_list", ())
        if isinstance(node, _SCOPES):
            name = getattr(node, "name", "<lambda>")
            parents = (*parents, name)
            for decorator in decorators:
                if _name(decorator, names) == "jax.custom_vjp":
                    yield ".".join(parents), decorator.lineno, "NF007", ast.unparse(decorator)
                yield from scan(decorator, parents, names)
            names.pop(name, None)
            names = names.copy()
        elif isinstance(node, ast.arg):
            names.pop(node.arg, None)
        elif isinstance(node, ast.Call):
            target = _name(node.func, names)
            if target == "functools.partial" and node.args:
                target = _name(node.args[0], names)
            if target == "jax.custom_vjp":
                yield ".".join(parents), node.lineno, "NF007", ast.unparse(node)
        _bind_import(node, names)
        for child in ast.iter_child_nodes(node):
            if child not in decorators:
                yield from scan(child, parents, names)
        for name, value in _bindings(node):
            names[name] = _name(value, names)

    yield from scan(tree, (), {"jax": "jax", "custom_vjp": "jax.custom_vjp",
                               "partial": "functools.partial", "functools": "functools"})


def test_no_unreviewed_custom_vjp():
    """Each reverse-only exception needs a decision, a limitation and a regression test."""
    assert all(decision and limitation and test
               for decision, limitation, test in PERMITTED_CUSTOM_VJP.values())
    findings = list(_source_diagnostics(
        _production_sources(), _custom_vjp_sites, Counter(PERMITTED_CUSTOM_VJP.keys()),
        "custom_vjp", "use ordinary JAX operations or a transposable custom_jvp (BC7)",
    ))
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize("source", [
    "import jax\n@jax.custom_vjp\ndef f(x): return x",
    "from jax import custom_vjp\n@custom_vjp\ndef f(x): return x",
    "from functools import partial\n@partial(jax.custom_vjp, nondiff_argnums=(1,))\ndef f(x, n): return x",
    "import jax as j\nimport functools as ft\n"
    "@ft.partial(j.custom_vjp)\ndef f(x): return x",
    "from jax import custom_vjp as reverse\n@reverse\ndef f(x): return x",
    "from functools import partial as bind\nfrom jax import custom_vjp as reverse\n"
    "@bind(reverse, nondiff_argnums=(1,))\ndef f(x, n): return x",
    "import jax\nf = jax.custom_vjp(f)",
    "from jax import custom_vjp as reverse\nf = reverse(f)",
    "def wrap(f):\n    import jax as j\n    return j.custom_vjp(f)",
])
def test_custom_vjp_examples(source):
    """Catch decorators, partial applications and direct calls through aliases."""
    for path in (_GIG, _FACTOR, _BESSEL, "normix/exponential_family.py", "normix/divergences.py"):
        assert [rule for _, _, rule, _ in _custom_vjp_sites(path, ast.parse(source))] == ["NF007"]


def test_custom_vjp_scope():
    """Ignore other APIs, local shadowing and unrelated modules."""
    source = """import jax
from other import custom_vjp
@jax.custom_jvp
def f(x): return x
@custom_vjp
def g(x): return x
def wrap(jax): return jax.custom_vjp(f)
"""
    assert not list(_custom_vjp_sites(_GIG, ast.parse(source)))
    assert not list(_custom_vjp_sites(_SOLVERS, ast.parse("import jax\nf = jax.custom_vjp(f)")))


LEGACY_NAMES = Counter([
    _site(_GIG, "GeneralizedInverseGaussian", "NM001", "_eta_psi_from_pab_jax"),
    _site(_SOLVERS, "", "NM001", "_multistart_jax"),
    _site(_FACTOR, "FactorNormalMixture", "NM001", "_e_step_subordinator_jax"),
    _site(_BESSEL, "", "NM001", "_is_jax"),
    _site(_BESSEL, "", "NM001", "_log_kv_quad_jax"),
    _site(_BESSEL, "", "NM001", "_moments_jax"),
    _site(_GAMMA, "", "NM003", "_reject_inadmissible_gamma_eta"),
    _site(_GAMMA, "", "NM003", "_newton_digamma"),
    _site(_GAMMA, "", "NM003", "_newton_digamma_cpu"),
    _site(_GH, "", "NM003", "_gig_or_previous"),
    _site(_GH, "", "NM003", "_cpu_gig_or_previous"),
    _site(_GH, "", "NM003", "_update_gig"),
    _site(_GIG, "", "NM003", "_gig_degeneracy_flags"),
    _site(_GIG, "", "NM003", "_log_gig_partition"),
    _site(_GIG, "", "NM003", "_log_gig_partition_ratio"),
    _site(_GIG, "", "NM003", "_gig_log_mode"),
    _site(_GIG, "", "NM003", "_gig_psi"),
    _site(_GIG, "", "NM003", "_gig_dpsi"),
    _site(_GIG, "", "NM003", "_gig_tdr_root"),
    _site(_GIG, "", "NM003", "_gig_tdr_setup"),
    _site(_GIG, "", "NM003", "_gig_tdr_propose"),
    _site(_GIG, "", "NM003", "_gig_rvs_boundary"),
    _site(_GIG, "", "NM003", "_gig_rvs_tdr"),
    _site(_GIG, "", "NM003", "_gig_rvs_devroye"),
    _site(_STUDENT, "", "NM003", "_digamma_gap"),
    _site(_STUDENT, "", "NM003", "_reciprocal_gap"),
    _site(_STUDENT, "", "NM003", "_log_distance"),
    _site(_STUDENT, "", "NM003", "_check_nu_bounds"),
    _site(_STUDENT, "", "NM003", "_check_nu_method"),
    _site(_STUDENT, "", "NM003", "_check_symmetric"),
    _site(_STUDENT, "", "NM003", "_solve_nu"),
    _site(_STUDENT, "", "NM003", "_nu_from_eta"),
    _site(_STUDENT, "", "NM003", "_normal_params"),
    _site(_STUDENT, "", "NM003", "_observations"),
    _site(_STUDENT, "", "NM003", "_beta_fraction"),
    _site(_STUDENT, "", "NM003", "_log_cosh"),
    _site(_STUDENT, "", "NM003", "_arcsinh_ratio"),
    _site(_STUDENT, "", "NM003", "_scaled_sinh"),
    _site(_STUDENT, "", "NM003", "_student_tail"),
    _site(_GIG, "GeneralizedInverseGaussian", "NM004", "_eta_psi_from_pab_jax"),
])


def _naming_sites(path, tree):
    """Check each definition in its enclosing class or function."""
    distribution = path.startswith("normix/distributions/")

    def scan(scope, parents):
        for node in _scope_nodes(scope):
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = node.name
            if not isinstance(node, ast.ClassDef):
                owner = ".".join(parents)
                if name.endswith("_jax"):
                    yield owner, node.lineno, "NM001", name
                if name.endswith("_impl"):
                    yield owner, node.lineno, "NM002", name
                if distribution and not parents:
                    yield owner, node.lineno, "NM003", name
                tokens = f"_{name}_"
                if distribution and ("_pab_" in tokens or "_eta_psi_" in tokens):
                    yield owner, node.lineno, "NM004", name
            yield from scan(node, (*parents, name))

    yield from scan(tree, ())


def test_naming_contracts():
    """Reject new violations and require removal of each obsolete entry."""
    findings = list(_source_diagnostics(
        _production_sources(), _naming_sites, LEGACY_NAMES,
        "naming", "use a descriptive name and keep distribution behavior on the class",
    ))
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize(("path", "source", "rules"), [
    (_SOLVERS, "def solve_jax(): pass", ["NM001"]),
    (_FACTOR, "class Model:\n    def fit_impl(self): pass", ["NM002"]),
    (_GAMMA, "def moment(): pass", ["NM003"]),
    (_GIG, "class Law:\n    def from_pab(self): pass", ["NM004"]),
    (_GIG, "class Law:\n    def eta_psi(self): pass", ["NM004"]),
    (_GIG, "class Law:\n    def beta_psi(self): pass", []),
    (_GIG, "async def _eta_psi_from_pab_jax(): pass", ["NM001", "NM003", "NM004"]),
    (_GIG, "class Law:\n    def moment_cpu(self):\n        def local(): pass", []),
    (_BESSEL, "def _eta_psi_cpu(): pass", []),
])
def test_naming_examples(path, source, rules):
    """Check suffixes package-wide and distribution names in their own scope."""
    assert [rule for _, _, rule, _ in _naming_sites(path, ast.parse(source))] == rules


@pytest.mark.parametrize(("scan", "source"), [
    (_custom_vjp_sites, "import jax\nf = jax.custom_vjp(f)"),
    (_naming_sites, "def moment(): pass"),
])
def test_source_baseline_counts(scan, source):
    """A single exception cannot cover a duplicate or survive a deletion."""
    tree = ast.parse(source)
    (scope, _, rule, expression), = scan(_GIG, tree)
    baseline = Counter([_site(_GIG, scope, rule, expression)])
    sources = [(_GIG, tree)]
    assert not list(_source_diagnostics(sources, scan, baseline, "test", ""))
    assert len(list(_source_diagnostics(sources * 2, scan, baseline, "test", ""))) == 1
    stale, = _source_diagnostics([], scan, baseline, "test", "")
    assert "stale" in stale
