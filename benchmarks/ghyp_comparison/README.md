# R ghyp comparison

From the normix repository root, run the following with R, ghyp 1.6.5 and the
project's uv environment. Set `R_LIBS_USER` if ghyp is in a personal library.

```bash
export R_LIBS_USER=~/Rlib
Rscript benchmarks/ghyp_comparison/generate_fixture.R
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 uv run python benchmarks/ghyp_comparison/compare.py
uv run pytest tests/test_ghyp_conversion.py -q
```

The generator writes `tests/data/ghyp_logpdf.json`. It calls `dghyp` at five
scalar points and on their bivariate Cartesian product. For each law it saves
the three lists from `coef()`. The Python test constructs normix models from
each list using `conversion.py`. Only regeneration and the fitting benchmark require R.

The benchmark writes `results.json` alongside the scripts. Pass an output path
as the last argument to save a separate run. `compare.R` loads `smi.stocks`
from ghyp and exports the observations and classical parameters at 17 significant
digits. Both packages fit all 1,769 rows. Multiplying the returns by 100 sets
the units to percentage points. The reported likelihoods use those units.

Both fits start from the same distribution. In R's alpha-bar parametrization,
the start has sample mean and covariance, zero skew, alpha-bar 1 and GH lambda 1.
The NIG shape is fixed at −0.5. ghyp uses its default optimizer and stopping
settings. Its `n.iter` counts objective evaluations for univariate Nelder–Mead and
MCECM iterations for multivariate fits.

normix uses the dense NIG or GH class in both dimensions. Both EM steps use
JAX in float64, with `regularization="a_eq_b"` to identify the mixing scale.
The scan has 300 slots. The timed fits use a stopping tolerance of 1e−6 nats
per observation. A separate fit uses 1e−9.

Initialization, file I/O, likelihood
scoring and the tighter fit are outside the Python timers. The cold and warm
times cover two synchronized calls with identical inputs. The script clears
in-memory compilation caches before the first call and disables persistent
compilation caching. Each time is a single measurement.

`ll_ghyp` and `ll_normix` are the sums of separately evaluated marginal
log-densities at the same parameters. The parameter tables normalize the
mixer to unit mean. `grid_max_abs_logpdf_difference` records the largest
absolute pointwise error for each fixture model and parametrization.
