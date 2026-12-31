"""Shared numerical constants for normix."""

# ── GIG-specific constants ─────────────────────────────────────────────

#: Double the Bessel quadrature node count for GIG statistics below this
#: value of √(ab). Only exact zero rates select a boundary law.
GIG_PSI_SMALL_Z_MAX: float = 1e-10

#: PINV knots for GIG. Linear interpolation must resolve the Gamma and
#: inverse-gamma limits to relative error below 1e-8 at shape two.
GIG_PINV_NODES: int = 131072

#: Gauss–Legendre nodes for the Gamma shape curvature on a GIG face.
GIG_SHAPE_QUAD_NODES: int = 128

# ── Optimisation constants ─────────────────────────────────────────────

#: Lower bound for solver coordinate transforms and initial damping.
SOLVER_LOG_MIN: float = 1e-30

#: Relative Tikhonov coefficient; Newton uses H + λ (tr H / n) I.
#: Finance QP `hess_reg` reuses this value as an absolute ridge.
HESSIAN_DAMPING: float = 1e-6

#: Relative tolerance for the Gamma shape equation. GIG faces may need a tighter solve.
GAMMA_NEWTON_TOL: float = 1e-12

#: Upper bound for GIG θ₂, θ₃ during warm-start initialisation.
GIG_INIT_RATE_THETA_MAX: float = -1e-8

#: Strict KKT active-set gap. Drop a coordinate within this distance of a
#: finite bound from the residual.
KKT_ACTIVE_GAP: float = 1e-8

#: Distance to a finite bound used to identify active coordinates at acceptance.
KKT_NEAR_GAP: float = 1e-2

#: Absolute tolerance on the free θ-space gradient residual at acceptance.
BREGMAN_INVERT_ATOL: float = 1e-5

# ── GIG parameter clamps ──────────────────────────────────────────────

#: Near-zero perturbation for θ₂, θ₃ in GIG multi-start initialisation
GIG_THETA_PERTURB: float = 1e-4

#: Fit bounds for GIG rates a, b. The GH M-step rejects out-of-range new
#: rates and keeps the previous value. Fit initialization clamps seed rates.
GIG_FIT_RATE_MIN: float = 1e-6
GIG_FIT_RATE_MAX: float = 1e6

#: Maximum allowed ``|p|`` from GIG solver before falling back
GIG_P_MAX: float = 50.0

# ── E-step constants ──────────────────────────────────────────────────

#: Floor for the E-step posterior scale when the prior GIG scale b = 0 (VG).
#: Positive prior scales, including those below this floor, are preserved.
B_POST_FLOOR: float = 1e-6

#: Minimum mixing-moment product when EM substitutes a divergent VG/NInvG moment.
EM_REFERENCE_PRODUCT: float = 11.0

#: Shape margin above the VG density or inverse-moment threshold in ``fit(alpha_min=...)``.
ALPHA_MIN_MARGIN: float = 0.1

# ── M-step constants ──────────────────────────────────────────────────

#: Regularisation added to Σ in the M-step Cholesky factorisation
SIGMA_REG: float = 1e-8

#: Cancellation tolerance ε ‖μ‖² ``|E[1/Y]|`` for location moments.
#: Above this threshold, statistic producers store moments with origin = μ.
MOMENT_CANCEL_ATOL: float = 1e-6

#: Magnitude floor for near-singular normal M-step denominators.
#: Limits the absolute value while keeping the sign.
MSTEP_DENOM_MIN: float = 1e-10

#: Positivity floor for the diagonal D in the factor-analysis M-step
#: (Σ = F Fᵀ + diag(D)). See `docs/theory/factor_analysis.md`.
FACTOR_FIT_D_MIN: float = 1e-8

# ── Initialisation constants ──────────────────────────────────────────

#: Regularisation added to empirical Σ during moment-based initialisation
SIGMA_INIT_REG: float = 1e-4

#: Half-width of the Taylor window for Rényi entropy about α = 1
#: (H_α = H − ½ V_H (α−1) + O((α−1)²)); keeps jax.grad(renyi) defined at α = 1
RENYI_TAYLOR_EPS: float = 1e-6

#: Use log beta for the Student-t gamma ratio once subtraction loses precision.
STUDENT_T_BETALN_MIN: float = 1024.0

#: Inclusive bounds for estimated Student-t degrees of freedom.
STUDENT_T_NU_BOUNDS = (1.0, 200.0)

#: Above this shape the digamma expansion through order six has sub-ulp remainder.
STUDENT_T_DIGAMMA_MIN: float = 128.0

#: Above this ratio, arcsinh equals its logarithm to within float64 rounding.
STUDENT_T_ASINH_LOG_MIN: float = 1e150

#: Pairs of terms in the Student-t incomplete beta continued fraction.
STUDENT_T_BETA_PAIRS: int = 48

#: Bisections in the inverse hyperbolic sine coordinate for Student-t quantiles.
STUDENT_T_PPF_STEPS: int = 64

# ── Bessel moment-quadrature kernel (S10) ─────────────────────────────

#: Gauss–Legendre nodes per whole-line integral (two equal panels at the mode).
#: Must be even. Sweep vs mpmath (n ∈ {64,96,128,192,256}): 192/40/2 is the
#: unique setting that holds the 1e-12 scaled-error contract on the frozen
#: table. 128/40/2 misses ∂_z at (0, 10^{-10}) (3.8e-11).
BESSEL_QUAD_NODES: int = 192

#: Target log-density drop at the window edge for every tilt ``|k|`` ≤ T.
BESSEL_QUAD_LOG_DROP: float = 40.0

#: Largest ``|k|`` for which the window is required to capture the tilted tail.
BESSEL_WINDOW_TILT: int = 2

#: Fixed bisection steps used to solve each window edge (jit/vmap-safe).
BESSEL_WINDOW_ITERS: int = 40

#: Absolute cap on ``|x|`` during window search (covers z down to ~1e-300).
BESSEL_WINDOW_HI_MAX: float = 800.0

#: Degeneracy floor on each GL panel half-width (mode-centered).
BESSEL_PANEL_FLOOR: float = 1e-12

# ── Diversification / torsion constants ───────────────────────────────

#: Relative spectral floor for Meucci torsion diagonalizations. Before
#: correlation scaling, diag(H) is floored at TORSION_SPECTRAL_FLOOR·max(diag H);
#: eigenvalues more negative than −TORSION_SPECTRAL_FLOOR·‖S‖_∞ mark the
#: decomposition invalid (ENB → NaN), while roundoff-scale negatives are
#: projected to zero. Relative so daily vs annualized returns share one value.
TORSION_SPECTRAL_FLOOR: float = 1e-12

# ── Mean-risk reachable set ───────────────────────────────────────────

#: Absolute tolerance on the largest portfolio constraint residual and on
#: return variation along a reachable line.
MEAN_RISK_REACH_ATOL: float = 1e-8


SCENARIO_QUAD_NODES: int = 512
SCENARIO_QUAD_PANELS: int = 8
SCENARIO_WINDOW_TILTS: tuple[float, ...] = (0.0, 1.0)
SCENARIO_LOG_Y_MAX: float = 700.0
CVAR_BISECT_STEPS: int = 60
