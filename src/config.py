"""All experiment parameters as module-level variables (meaning, unit, source in the comment)."""

# ---------------------------------------------------------------- exp 1: hypercycle theorem
EXP1_NU_UNIT = 1.0  # vol-of-vol nu of the unit-curvature chart (paper Fig. 1: deltas 0.20, 0.69 for |rho| = 0.2, 0.6)
EXP1_NU_SCALED = 0.35  # vol-of-vol nu for the scaled-curvature checks (not specified in the paper)
EXP1_X_K_PRECISION = 0.5  # CEV coordinate x_K of the strike line in the precision table (not specified; Fig. 1 value)
EXP1_RHO_PRECISION = -0.4  # correlation of the precision table (paper Sec. 3, numerical precision)
EXP1_ETA_RANGE_PRECISION = (0.01, 10.0)  # eta = sigma/nu range of the precision table (paper Sec. 3)
EXP1_N_ETA_PRECISION = 400  # points on the precision grid (not specified in the paper)
EXP1_X_K_FIG = 0.5  # x_K of Fig. 1 strike lines (paper Fig. 1)
EXP1_RHOS_FIG = (-0.6, -0.2, 0.2, 0.6)  # correlations of Fig. 1 (paper Fig. 1)
EXP1_ETA_RANGE_FIG = (0.01, 5.0)  # eta range of Fig. 1 (paper Fig. 1)
EXP1_N_POINTS_FIG = 60  # points per strike line in Fig. 1 (paper Fig. 1)
EXP1_INDEP_ETA_RANGE = (0.05, 7.0)  # eta range of the independent check (paper Sec. 3)
EXP1_INDEP_GRID_SIZES = (6, 400)  # grid sizes of the independent check (paper Sec. 3)
EXP1_INDEP_CASES = ((0.13976194237515863, (-0.7, -0.3, 0.5)), (0.5, (-0.6, -0.2, 0.4)))  # (x_K, rhos); first x_K = ln 1.15 (paper Sec. 3)
EXP1_SEED = 20260101  # seed of the random points of the Lemma 1 check (not specified in the paper)
PAPER_EXP1_STD_DELTA = 1.6e-15  # std of delta along the strike line, rho = -0.4 (paper Sec. 3)
PAPER_EXP1_RANGE_DELTA = 9.4e-15  # range of delta along the strike line, rho = -0.4 (paper Sec. 3)
PAPER_EXP1_FIG_RANGE = 8.1e-15  # max range of delta over the Fig. 1 lines (paper Sec. 3)
PAPER_EXP1_FIG_MAX_DEV = 5.8e-15  # max |delta - |artanh rho|| over the 240 Fig. 1 points (paper Sec. 3)
PAPER_EXP1_INDEP_SPREAD = 3.0e-15  # max spread in the independent check (paper Sec. 3)
PAPER_EXP1_FREE_SPREAD = 2.2e-16  # max spread of the subtraction-free form (paper Sec. 3)

# ---------------------------------------------------------------- exp 2: Hagan x-function decomposition
EXP2_F = 100.0  # forward (not specified in the paper)
EXP2_ALPHA = 0.25  # SABR alpha of the numerical checks (not specified in the paper; shared with exp 3)
EXP2_BETA = 0.6  # CEV exponent for the distance and identity checks (not specified in the paper)
EXP2_NU_LIST = (0.35, 0.5)  # vol-of-vol values (not specified in the paper)
EXP2_RHO_LIST = (-0.7, -0.4, 0.0, 0.4, 0.7)  # correlations of the distance cross-check (not specified)
EXP2_K_RANGE = (60.0, 150.0)  # strike range (not specified in the paper)
EXP2_N_STRIKES = 46  # number of log-spaced strikes (not specified in the paper)
EXP2_Z_RANGE = (-8.0, 8.0)  # z range of the Proposition 3 grid (paper Sec. 4)
EXP2_RHO_RANGE = (-0.95, 0.95)  # rho range of the Proposition 3 grid (paper Sec. 4)
EXP2_N_Z = 801  # z grid points (not specified in the paper)
EXP2_N_RHO = 39  # rho grid points (not specified in the paper)
EXP2_ARC_BETAS = (0.0, 0.3, 0.6, 0.9)  # CEV exponents of the arc-length residual check (not specified)
EXP2_BUDGET_BETAS = (0.3, 0.5, 0.7)  # CEV exponents of the Remark 4 error budget (paper: beta >= 0.3)
EXP2_BUDGET_ALPHAS = (0.25, 5.0)  # alpha values of the budget sensitivity; 5.0 gives ~20% ATM vol at beta = 0.3 (not specified)
EXP2_BUDGET_NUS = (0.35, 0.5)  # vol-of-vol values of the budget sensitivity (task grid)
EXP2_BUDGET_RHO = -0.4  # correlation of the budget (not specified)
EXP2_BUDGET_K_RANGES = ((60.0, 150.0), (30.0, 300.0), (20.0, 500.0))  # strike ranges: base and wide/long-horizon (not specified)
EXP2_N_STRIKES_RUN = 46  # strikes per range in the budget run
EXP2_N_STRIKES_PAPER = 46  # strikes per range in the paper-size run
PAPER_EXP2_DISTANCE_ERR = 3.0e-13  # max |nu d - |x_H|| on a dense grid (paper Sec. 4)
PAPER_EXP2_PROP3_ERR = 2.1e-13  # max |x_H - decomposition| on the z x rho grid (paper Prop. 3)
PAPER_EXP2_ARC_ERR = 1.1e-15  # residual of the arc-length identity (paper Eq. 15)
PAPER_EXP2_TRUNC_BP = 0.1  # series truncation cost in bp for beta >= 0.3 (paper Remark 4)
PAPER_EXP2_TOTAL_BP = 118.0  # Hagan-vs-geodesic discrepancy in bp (paper Remark 4)
PAPER_EXP2_Z_BP = 86.0  # part of the discrepancy from truncated u inside z, bp (paper Remark 4)

# ---------------------------------------------------------------- exp 3: gauge group of SABR parameters
EXP3_F = 100.0  # forward (paper Sec. 5 control check)
EXP3_ALPHA = 0.25  # alpha (paper Sec. 5)
EXP3_NU = 0.35  # nu (paper Sec. 5)
EXP3_RHO = -0.4  # rho (paper Sec. 5)
EXP3_BETA = 0.6  # beta (paper Sec. 5)
EXP3_A = 1.7  # gauge dilation A (paper Sec. 5)
EXP3_C = 0.35  # gauge translation C (paper Sec. 5)
EXP3_K_RANGE = (60.0, 150.0)  # strike range (paper Table 2)
EXP3_N_STRIKES = 46  # log-spaced strikes; the spacing is not specified in the paper
EXP3_TABLE2_ROWS = (  # (label, A, C, beta): Table 2 gauge elements
    ("general gauge", 1.7, 0.35, 0.6),
    ("translation only", 1.0, 0.7, 0.6),
    ("translation only, beta=1", 1.0, 0.7, 1.0),
    ("general gauge, beta=1", 1.7, 0.7, 1.0),
    ("dilation only", 2.2, 0.0, 0.6),
)
EXP3_NU_BETA1 = 0.35  # nu for the beta = 1 rows (not specified in the paper)
EXP3_RHO_BETA1 = -0.4  # rho for the beta = 1 rows (not specified in the paper)
EXP3_RHO_ALT = 0.1  # alternative correlation of the converse test (paper Sec. 5)
EXP3_N_STARTS = 12  # random restarts of the converse minimisation (not specified)
EXP3_SEED = 20260101  # seed of the restarts
EXP3_START_LOGA_RANGE = (-1.0, 1.0)  # range of starting log A (not specified)
EXP3_START_C_RANGE = (-3.0, 3.0)  # range of starting C (not specified)
PAPER_EXP3_PHI_DEV = 8.9e-15  # max |d - d'| over 46 strikes (paper Sec. 5)
PAPER_EXP3_TABLE2_BP = (13.7, 44.9, 1.1e-10, 2075.5, 5.8e-12)  # Table 2 max discrepancies in bp, row order of EXP3_TABLE2_ROWS
PAPER_EXP3_CONTROL = 3.9e-12  # control-check agreement (paper Sec. 5)
PAPER_EXP3_CONVERSE = 1.14  # best residual between rho = -0.4 and 0.1 (paper Sec. 5)
PAPER_EXP3_GAUGE_RESIDUAL = 5e-15  # residual for an actual gauge element (paper Sec. 5)
PAPER_EXP3_F_PRIME = 389.226  # F' for F = 100, A = 1.7, C = 0.35, beta = 0.6 (paper Sec. 5)
PAPER_EXP3_ALPHA_PRIME = 0.425  # alpha' for alpha = 0.25, A = 1.7 (paper Sec. 5)

# ---------------------------------------------------------------- exp 4: SPD(2) shape space

# Random SPD(2) pairs for the distance decomposition (paper Eq. 19, Sec. 3); the distribution is not specified.
EXP4_N_PAIRS = 3000  # number of random SPD(2) pairs (paper Sec. 3)
EXP4_EIG_RANGE = (0.1, 10.0)  # log-uniform eigenvalue range, Haar-random rotations (not specified in the paper)
EXP4_SEED = 4  # not specified in the paper
EXP4_K_FACTOR = 20.0  # range of k = sigma1/sigma2 along a fixed-rho ray: [1, EXP4_K_FACTOR] (paper Sec. 3)
EXP4_RHO_GRID = (0.2, 0.5, 0.9)  # correlations of the ray test (paper quotes rho = 0.9)
EXP4_N_K = 41  # number of k values per ray
EXP4_FD_STEP = 1e-6  # central finite-difference step of the metric check
EXP4_FD_POINTS = 20  # random base points of the finite-difference metric check
# Two-regime windows of Table 3. Regime volatilities, regime sequence and window stride are not specified in the paper;
# they were fitted (Nelder-Mead on Table 3 and the determinant swelling) with 20 windows of 63 days.
EXP4_RHO_CALM = 0.2  # equicorrelation of the calm regime (paper Sec. 3)
EXP4_RHO_CRISIS = 0.8  # equicorrelation of the crisis regime (paper Sec. 3)
EXP4_CALM_VOL = 0.135  # calm annual volatility scale (not specified in the paper)
EXP4_VOL_RATIO = 2.64  # crisis/calm volatility ratio (not specified in the paper)
EXP4_VOL_DISPERSION = -0.117  # asset i vol scale linspace(1-d, 1+d, 5)[i]; negative d: first asset most volatile
EXP4_N_WINDOWS = 20  # number of overlapping windows (paper Sec. 3)
EXP4_WINDOW = 63  # window length in days (paper Sec. 3)
EXP4_STRIDE = 21  # shift between consecutive windows in days (not specified in the paper)
EXP4_SEQ_LENGTH = 462  # length of the daily regime sequence (= 63 + 19 * 21)
EXP4_CRISIS_START = 13  # first crisis day (not specified in the paper)
EXP4_CRISIS_DURATION = 219  # number of crisis days (not specified in the paper)
EXP4_ASSETS = (2, 5)  # asset counts of Table 3 (paper Sec. 3)
EXP4_SENSITIVITY = (  # (calm vol, vol ratio, dispersion, crisis start, crisis duration) alternatives for the sensitivity table
    (0.135, 2.64, -0.117, 13, 219), (0.12, 2.25, 0.2, 13, 219), (0.15, 2.0, 0.0, 13, 219),
    (0.135, 2.64, -0.117, 100, 100), (0.135, 2.64, -0.117, 0, 231), (0.18, 2.25, 0.2, 63, 300),
)
PAPER_EXP4_DISTANCE_MAX_ABS_ERR = 2.40e-13
PAPER_EXP4_DISTANCE_MAX_REL_ERR = 2.91e-14
PAPER_EXP4_RAY_STD = 2.65e-16  # std of the ray-to-{rho=0} distance as k varies by a factor 20
PAPER_EXP4_RHO09_DISTANCE = 1.472219  # mean distance of the rho = 0.9 ray; tanh of it is 0.900000
PAPER_EXP4_SWELLING = {2: 1.696, 5: 2.467}  # det(Euclidean mean) / geometric mean of determinants
# Table 3: (reported %, realised %, error %) per scheme and asset count.
PAPER_EXP4_TABLE3 = {
    2: {"euclid": (27.14, 26.80, -1.3), "logeuclid": (21.35, 26.89, 25.9), "karcher": (21.43, 26.93, 25.7)},
    5: {"euclid": (21.67, 21.71, 0.1), "logeuclid": (16.02, 21.99, 37.3), "karcher": (16.29, 22.16, 36.0)},
}

# ---------------------------------------------------------------- exp 5: geodesic vs linear stress interpolation

# Calm -> crisis endpoints: equicorrelated regimes, correlation 0.2 -> 0.8 (paper Sec. 4). Volatilities are not stated
# in the paper; the crisis/calm ratio and the dispersion were chosen so that the Table 4 / Fig. 2b distortions match.
EXP5_CALM_VOL = 0.15  # calm annual volatility scale of asset 1 (only ratios matter for the distortions)
EXP5_VOL_RATIO = 2.25  # crisis volatility / calm volatility of every asset
EXP5_VOL_DISPERSION = 0.2  # asset i has vol scale linspace(1-d, 1+d, 5)[i] (same in both regimes)
EXP5_RHO_CALM = 0.2  # equicorrelation of the calm regime (paper Sec. 4)
EXP5_RHO_CRISIS = 0.8  # equicorrelation of the crisis regime (paper Sec. 4)
EXP5_ASSETS = (2, 5)  # number of assets in Table 4 (paper Sec. 4)
EXP5_T_STEP = 0.025  # interpolation grid step in t (paper Table 4)
EXP5_VAR_Z = 2.326  # Gaussian 99% quantile for VaR99 = z * sqrt(w'Sw), unit notional (convention not stated in the paper)
EXP5_FIG_T = (0.0, 0.25, 0.5, 0.75, 1.0)  # grid of Fig. 2(b)
EXP5_N_PAIRS = 20  # random SPD pairs for the collinearity and constant-speed checks (paper Sec. 4)
EXP5_N_PAIRS_CONVEX = 1000  # random 5x5 pairs for the convexity check
EXP5_RANDOM_EIG_RANGE = (0.1, 10.0)  # log-uniform eigenvalue range of the random SPD matrices (not specified in the paper)
EXP5_SENS_RATIOS = (2.0, 2.25, 2.5, 3.0)  # crisis/calm volatility ratios of the sensitivity table
EXP5_SENS_DISPERSIONS = (0.0, 0.2, 0.4)  # vol dispersions of the sensitivity table
EXP5_N_SEARCH = 20000  # random endpoint pairs for the non-monotone-risk search (Remark 6)
EXP5_SEED = 5  # seed of random pairs and search (not specified in the paper)
# Reference values reported in the paper (Table 4: max distortion in %, argmax t; Fig. 2).
PAPER_EXP5_TABLE4 = {"det_2": (66.9, 0.35), "det_5": (108.0, 0.325), "minvol_2": (27.2, 0.325), "var99_5": (36.1, 0.275)}
PAPER_EXP5_FIG2B = {"det_5": (0, 106, 91, 42, 0), "det_2": (0, 64, 58, 32, 0), "var99_5": (0, 36, 29, 16, 0), "var99_2": (0, 27, 24, 15, 0)}
PAPER_EXP5_LINEAR_DISTANCE_FRACTION = (0.52, 0.75, 0.90)  # fraction of the distance covered at t = 0.25, 0.5, 0.75 (Fig. 2a)
PAPER_EXP5_MIN_EIGENVALUE = 0.003  # smallest eigenvalue along the linear path, 5x5 case
PAPER_EXP5_COLLINEARITY_RESIDUAL = 1.4e-14
PAPER_EXP5_AFFINE_RESIDUAL = 4.6e-15  # geodesic arc length vs t
PAPER_EXP5_LINEAR_AFFINE_RESIDUAL = 0.22

# ---------------------------------------------------------------- exp 6: information geometry of SABR calibration
# Base SABR parameters theta_0 = (alpha, beta, nu, rho); source: paper Sec. 6 (Table 5 set-up).
EXP6_THETA0 = (0.25, 0.6, 0.5, -0.4)
# Forward and base maturity (years); only K/F matters. Source: paper Sec. 6.
EXP6_FORWARD = 1.0
EXP6_T = 1.0
# Wide strike set: 13 log-spaced strikes with K/F in [0.6, 1.6]; source: paper Sec. 6.
EXP6_N_STRIKES = 13
EXP6_K_RANGE = (0.6, 1.6)
# Hagan formula variant used for every smile (True: with the O(T) correction of eq. A.69); not specified in the paper.
EXP6_TIME_CORRECTION = True
# Maturity grid (years) for cosine / share / condition-number scans; paper range T in [0.1, 2] (cosines, shares)
# and [0.1, 5] (condition numbers); grid points themselves not specified in the paper.
EXP6_T_GRID_GEOMETRY = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
EXP6_T_GRID_COND = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
# Strike-set family for the condition-number scan (not enumerated in the paper): symmetric log-spaced sets,
# number of strikes N and K/F half-ranges [lo, hi]; not specified in the paper.
EXP6_COND_N_STRIKES = (5, 7, 9, 11, 13)
EXP6_COND_K_RANGES = ((0.9, 1.1), (0.8, 1.25), (0.7, 1.4), (0.6, 1.6), (0.55, 1.8), (0.5, 2.0))
# Ranges whose lower end lies in this interval form the 'comparable' subset reported next to the full family
# (the paper's narrowest 5-strike set and widest set are not given; not specified in the paper).
EXP6_COND_COMPARABLE_LO = (0.55, 0.7)
# Uniform strike grid (K/F) for the Breeden-Litzenberger density / Fisher-Rao metric: lower, upper, number of points;
# not specified in the paper. Fisher integral restricted to f > EXP6_FISHER_F_MIN.
EXP6_FISHER_GRID = (0.05, 8.0, 8000)
EXP6_FISHER_F_MIN = 1e-8
# Table 5: smile-deviation targets (bp, 1 bp = 1e-4 of vol); source: paper Table 5.
EXP6_TOLERANCES_BP = (5.0, 10.0, 25.0)
# Beta profiling grid for Table 5: beta in [0, 0.99] with this step (continuation, then linear interpolation of the
# tolerance crossing); the 0.99 upper limit follows the paper's grid limit, the step is not specified.
EXP6_PROFILE_BETA_MAX = 0.99
EXP6_PROFILE_BETA_STEP = 0.005
# Paper's search limit on beta in the 25 bp soft-direction walk (deviation there: 11.9 bp); Table 5.
EXP6_PAPER_WALK_BETA_LIMIT = 0.883
# Parameter bounds for the soft-direction walk and profiling: |rho| <= this; alpha, nu > 0; beta in [0, 1].
EXP6_RHO_BOUND = 0.999
# Three-tenor joint metric: tenor sets (years); not documented in the paper (two plausible sets are reported).
EXP6_MULTI_TENORS = ((0.25, 1.0, 2.0), (1.0 / 12.0, 0.25, 1.0), (0.5, 1.0, 2.0), (1.0, 2.0, 3.0))
# Remark 7: density negativity. theta, maturity (nu^2 T = 1.25) and uniform grid of 4000 strikes (K/F);
# the paper gives only nu^2 T = 1.25, the 4000 points, 761 negative points and minimum -1.14.
EXP6_REMARK7_THETA = (0.25, 0.6, 0.5, -0.4)
EXP6_REMARK7_T = 5.0
EXP6_REMARK7_N_GRID = 4000
EXP6_REMARK7_K_LO = 0.02
EXP6_REMARK7_K_HI_VALUES = (0.5695, 4.0)
# Paper reference numbers (Table 5, Sec. 6) for printing.
PAPER_EXP6 = {
    "fd_cs_rel_disagreement": 2.2e-11,
    "cos_fisher_range": (0.9944, 0.9998),
    "cond_all_range": (5.3e4, 1.5e8),
    "cond_wide13_range": (2.2e5, 3.6e7),
    "cond_T0.1": 4e7,
    "cond_T2": 3e5,
    "share_vega_range": (0.963, 0.975),
    "share_equal_range": (0.982, 0.989),
    "soft_vector_T1": (-0.006, -0.906, -0.158, 0.392),
    "beta_range_soft": {5.0: (0.416, 0.773), 10.0: (0.317, 0.858), 25.0: (0.119, 0.883)},
    "beta_range_profile": {5.0: (0.316, 0.871), 10.0: (0.015, 0.99), 25.0: (0.0, 1.0)},
    "multi_tenor_cond": (3.65e5, 3.6e4),
    "multi_tenor_share": (0.966, 0.973),
    "remark7_negative_points": 761,
    "remark7_min_density": -1.14,
}

# ---------------------------------------------------------------- exp 7: natural gradient calibration
# Synthetic noisy smile: true parameters theta_0 (alpha, beta, nu, rho), maturity T (years), 13 log-spaced strikes
# K/F in [0.6, 1.6], additive Gaussian noise on implied vols of EXP7_NOISE_BP bp (1 bp = 1e-4), RNG seed;
# source: paper Sec. 7 (noise level and set-up); seed not specified in the paper.
EXP7_THETA0 = (0.25, 0.6, 0.5, -0.4)
EXP7_T = 1.0
EXP7_N_STRIKES = 13
EXP7_K_RANGE = (0.6, 1.6)
EXP7_NOISE_BP = 3.0
EXP7_SEED = 0
# Loss: L = 1/2 sum_k w_k r_k^2 with residuals r_k in bp and vega weights w_k (sum 1) at the true smile;
# the paper does not specify the loss weighting.
EXP7_WEIGHTS = "vega"
# Common starting point of all optimisers (not specified in the paper) and alternative starts for sensitivity runs.
EXP7_START = (0.2, 0.4, 0.4, -0.2)
EXP7_START_ALTERNATIVES = {"true": (0.25, 0.6, 0.5, -0.4), "plus5pct": (0.2625, 0.63, 0.525, -0.42),
                           "flat": (0.3, 0.5, 0.3, 0.0)}
# Stopping: gradient/natural-gradient descent stop when the relative loss decrease per iteration falls below
# EXP7_FTOL; at most EXP7_MAX_ITER iterations (paper: stopping rule not specified).
EXP7_FTOL = 1e-6
EXP7_FTOL_SENSITIVITY = (1e-6, 1e-8)
EXP7_MAX_ITER = 20000
# Natural-gradient damping lambda = EXP7_DAMPING_REL * largest eigenvalue of the metric at the start (fixed);
# step -(G + lambda I)^{-1} grad (paper: 'fixed damping', value not specified).
EXP7_DAMPING_REL = 1e-5
EXP7_DAMPING_SENSITIVITY = (1e-6, 1e-5, 1e-4)
# Levenberg-Marquardt (scipy MINPACK 'lm') tolerances; iterations are counted as Jacobian evaluations (njev).
EXP7_LM_TOL = 1e-8
# Reparametrisation test: number of random points theta_0 * perturbation (log-normal sd for alpha, nu; additive sd for
# beta, rho), seed; not specified in the paper.
EXP7_INVARIANCE_POINTS = 200
EXP7_INVARIANCE_SD = 0.1
# Admissible |rho| bound for the optimisers.
EXP7_RHO_BOUND = 0.999
# Paper reference numbers (Sec. 7).
PAPER_EXP7 = {"iterations": {"gradient": 833, "natural": 43, "lm": 2},
              "recovery_error": {"gradient": 0.10, "natural": 0.10, "lm": 0.04},
              "natural_cosine": 1.0, "natural_norm_ratio_dev": 5.9e-13,
              "gradient_cosine_mean": 0.9957, "gradient_cosine_min": 0.930,
              "chart_iteration_ratio": {"gradient": 3.1, "natural_lm": 2.95}}

# ---------------------------------------------------------------- exp 8: curvature taxonomy and Heston geodesics
EXP8_NU_FIG = 0.7  # vol-of-vol nu of the K(sigma) curves in Fig. 2(d) (paper Fig. 2(d))
EXP8_P_FIG = (1.0, 2.0, 0.5, 0.0)  # exponents p of the Fig. 2(d) curves (paper Fig. 2(d))
EXP8_SIGMA_RANGE_FIG = (0.05, 1.5)  # sigma range of Fig. 2(d) (not specified in the paper)
EXP8_K_CLIP_FIG = -6.0  # curvature values below this are clipped in Fig. 2(d) (paper Fig. 2(d))
EXP8_XI_FIG3 = 0.3  # Heston vol-of-variance of Fig. 3(a) (paper Fig. 3(a))
EXP8_V_RANGE_FIG3 = (0.005, 0.2)  # variance range of Fig. 3(a) (not specified in the paper)
EXP8_FD_NU = (0.3, 0.7, 1.2)  # nu values of the finite-difference curvature check (not specified in the paper)
EXP8_FD_RHO = (-0.7, 0.0, 0.5)  # correlations of the finite-difference check (not specified in the paper)
EXP8_FD_P = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)  # exponents of the finite-difference check (not specified in the paper)
EXP8_FD_SIGMA = (0.1, 0.3, 0.8, 1.5)  # sigma grid of the finite-difference check (not specified in the paper)
EXP8_FD_REL_STEP = 0.01  # stencil step h = EXP8_FD_REL_STEP * sigma (8th-order central differences; not specified in the paper)
EXP8_HESTON = {"v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.3}  # realistic Heston parameters (paper Sec. 7.2)
EXP8_CIR_QUANTILES = (0.01, 0.99)  # variance range used for the curvature spread (paper Sec. 7.2)
EXP8_HORIZONS_CIR = {"1w": 1.0 / 52.0, "1y": 1.0}  # horizons of the CIR range study (paper Sec. 7.2: weekly, t = 1)
EXP8_RHO_GEODESIC = (-0.5, -0.7, -0.9, -0.95, -0.97, -0.99)  # correlations of the solver comparison ("strong negative", value not specified in the paper)
EXP8_K_GEODESIC = (0.2, 0.4, 0.7, 1.0, 1.5)  # log-moneyness of the deep OTM calls in the solver comparison (not specified in the paper)
EXP8_K_NEAR_ATM = (-0.05, -0.02, 0.02, 0.05)  # near-the-money log-moneyness for the 0.2 % agreement check (not specified in the paper)
EXP8_RHO_NEAR_ATM = -0.7  # correlation of the near-the-money agreement check (not specified in the paper)
EXP8_DISC_STEPS_PAPER = 100  # x-grid intervals of the discretised-length minimiser (not specified in the paper)
EXP8_DISC_STEPS_RUN = 100  # same, run value
EXP8_REFINEMENT_TOLS = ((1e-9, 1e-12), (1e-11, 1e-15), (3e-14, 1e-18))  # (rtol, atol) levels of the refinement-stability check (paper Sec. 7.2)
EXP8_UNIT_SPEED_RHO = -0.7  # correlation of the unit-speed check (not specified in the paper)
EXP8_COS_K = (80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0)  # strikes of the COS validation, F = 100 (not specified in the paper)
EXP8_COS_T = (1.0 / 12.0, 0.25, 1.0)  # maturities of the COS validation in years (not specified in the paper)
EXP8_COS_MIN_PRICE = 1e-3  # COS vs Gil-Pelaez digits are counted on prices above this level (F = 100); the F P1 - K P2 form loses relative accuracy below it (not specified in the paper)
EXP8_MC_PATHS_PAPER = 2_000_000  # Monte Carlo paths of the COS check (not specified in the paper)
EXP8_MC_PATHS_RUN = 200_000  # reduced run value
EXP8_MC_STEPS = 100  # time steps of the Monte Carlo scheme (not specified in the paper)
EXP8_MC_SEED = 8  # Monte Carlo seed (not specified in the paper)
EXP8_F = 100.0  # forward / spot with r = q = 0 (paper Table 6 setting r = q = 0, forward measure; level 100 not specified in the paper)
EXP8_TABLE6_RHO = -0.7  # Heston correlation of Table 6 (not specified in the paper; strong negative correlation assumed)
EXP8_TABLE6_RHO_SENS = (-0.3, -0.5, -0.7, -0.9)  # correlations of the sensitivity run (not specified in the paper)
EXP8_TABLE6_T = {"1w": 1.0 / 52.0, "1m": 1.0 / 12.0, "3m": 0.25}  # Table 6 maturities (paper Table 6)
EXP8_TABLE6_T_SLOPE = (1.0 / 52.0, 1.0 / 26.0, 1.0 / 12.0, 1.0 / 6.0, 0.25)  # maturities of the log-log error-growth fit (paper Table 6 maturities plus intermediate ones; not specified in the paper)
EXP8_TABLE6_SLOPE_K = (97.5, 100.0, 102.5, 105.0)  # strikes of the near-the-money error-growth fit (not specified in the paper)
EXP8_TABLE6_K = (80.0, 85.0, 90.0, 92.5, 95.0, 97.5, 100.0, 102.5, 105.0, 107.5, 110.0, 115.0, 120.0)  # Table 6 strikes (paper Table 6 ranges 90-120; 80/120 are the 20 % OTM points)
EXP8_TABLE6_NEAR = {"1w": (97.5, 120.0), "1m": (95.0, 110.0), "3m": (90.0, 110.0)}  # near-the-money strike ranges (paper Table 6)
EXP8_TABLE6_OTM_LOGMONEYNESS = 0.2  # "20 % OTM" read as |log(K/F)| = 0.2 and K = F (1 -/+ 0.2) (not specified in the paper)
PAPER_EXP8_TABLE6 = {"1w": {"near_max_bp": 4.1, "otm20_bp": -212.0}, "1m": {"near_max_bp": 16.7, "otm20_bp": -186.0},
                     "3m": {"near_max_bp": 46.8, "otm20_bp": -123.0}}  # paper Table 6
PAPER_EXP8_TABLE6_1W_K95_BP = -10.6  # error at K = 95, 1 week (paper Table 6)
PAPER_EXP8_T_EXPONENT = (0.9, 0.95)  # near-the-money error growth exponent in T (paper Sec. 7.3)
PAPER_EXP8_CIR_RANGE = (0.0023, 0.138)  # exact CIR 1-99 % range of v at t = 1 (paper Sec. 7.2)
PAPER_EXP8_K_RANGE = (-19.57, -0.326)  # curvature range over that variance range (paper Sec. 7.2)
PAPER_EXP8_SPREAD_FACTOR = 60.0  # v_hi / v_lo at t = 1 (paper Sec. 7.2)
PAPER_EXP8_WEEKLY_SPREAD = 0.13  # weekly near-the-money curvature spread (paper Sec. 7.2)
PAPER_EXP8_K_V0 = -1.125  # K at v0 = 0.04, xi = 0.3 (paper Fig. 3(a))
PAPER_EXP8_FD_TOL = 2e-8  # finite-difference agreement of eq. (22) (paper Sec. 7.1)
PAPER_EXP8_UNIT_SPEED = 1e-14  # unit-speed conservation of the shooting solver (paper Sec. 7.2)
PAPER_EXP8_REFINEMENT = 1e-9  # refinement stability of the shooting solver (paper Sec. 7.2)
PAPER_EXP8_DISC_ERR = 0.0875  # max error of the discretised-length minimiser, deep OTM, strong negative rho (paper Sec. 7.2)
PAPER_EXP8_DISC_ATM = 0.002  # agreement of the two methods near the money (paper Sec. 7.2)
PAPER_EXP8_P1_REL_ERR = 2e-5  # shooting vs closed-form SABR distance (paper Sec. 7.2)
PAPER_EXP8_COS_DIGITS = 12  # COS vs Gil-Pelaez agreement in significant figures (paper Sec. 7.2)

# ---------------------------------------------------------------- exp 9: SABR asymptotics validation
EXP9_F = 1.0  # forward of the lognormal (beta = 1) test model (not specified in the paper; smiles depend on F/K only)
EXP9_BETA = 1.0  # CEV exponent of all exp 9 checks (paper Sec. 8)
EXP9_ALPHA = 0.3  # alpha of Fig. 4(a,b) (paper Sec. 8)
EXP9_NU = 0.6  # vol-of-vol of Fig. 4(a,b) (paper Sec. 8)
EXP9_RHO = -0.3  # correlation of Fig. 4(a,b) (paper Sec. 8)
EXP9_T_FIG4A = 0.5  # maturity of Fig. 4(a), years (paper Sec. 8)
EXP9_LOGM_RANGE_FIG4A = (-0.6, 0.6)  # log-moneyness log(K/F) range of Fig. 4(a) (paper Sec. 8)
EXP9_N_STRIKES_FIG4A = 25  # strikes of Fig. 4(a) (not specified in the paper)
EXP9_IDENTITY_LOGM_RANGE = (-1.5, 1.5)  # log-moneyness grid of the beta = 1 identity check (not specified in the paper)
EXP9_N_IDENTITY = 61  # strikes of the identity check (not specified in the paper)
EXP9_MATURITIES = (1 / 52, 1 / 12, 1 / 4, 1 / 2, 1.0, 2.0)  # Fig. 4(b): 1w, 1m, 3m, 6m, 1y, 2y in years (paper Sec. 8)
EXP9_LOGM_WINDOW = 0.5  # main Fig. 4(b) strike window |log(K/F)| <= min(EXP9_LOGM_WINDOW, EXP9_STRIKE_CAP_SD alpha sqrt(T)) (not specified in the paper; chosen as the window closest to the quoted errors)
EXP9_STRIKE_CAP_SD = 3.0  # cap of the main Fig. 4(b) window in units of alpha sqrt(T), keeps deep out-of-the-money strikes at short maturities within MC resolution (not specified in the paper)
EXP9_LOGM_WINDOW_SCAN = (0.3, 0.4, 0.5, 0.6)  # fixed log-moneyness half-widths reported as sensitivity (not specified in the paper)
EXP9_STRIKE_SD = 2.0  # alternative Fig. 4(b) window |log(K/F)| <= EXP9_STRIKE_SD * alpha sqrt(T) (not specified in the paper)
EXP9_STRIKE_SD_SCAN = (1.0, 1.5, 2.0, 2.5, 3.0)  # alternative strike half-widths in units of alpha sqrt(T) reported for Fig. 4(b) (not specified in the paper)
EXP9_N_STRIKES_FIG4B = 25  # strikes per maturity and window family on the widest window of the scan (not specified in the paper)
EXP9_N_PATHS_PAPER = 4_000_000  # conditional MC paths, paper-scale run (paper count unstated; gives ~1 bp standard error)
EXP9_N_PATHS_RUN = 400_000  # conditional MC paths, default reduced run
EXP9_N_STEPS_PAPER = 200  # time steps for the integrated variance, paper-scale run (not specified in the paper)
EXP9_N_STEPS_RUN = 100  # time steps, default run
EXP9_N_PATHS_QUICK = 20_000  # conditional MC paths of the quick/smoke run
EXP9_N_STEPS_QUICK = 20  # time steps of the quick/smoke run
EXP9_SEED = 20260109  # seed of the Monte Carlo runs (not specified in the paper)
EXP9_FIG4C_ALPHA = 0.3  # alpha of Fig. 4(c) (paper Sec. 8)
EXP9_FIG4C_NU = 0.8  # vol-of-vol of Fig. 4(c) (paper Sec. 8)
EXP9_FIG4C_RHO = -0.4  # correlation of Fig. 4(c) (paper Sec. 8)
EXP9_FIG4C_LOGM = 0.5  # conditioning terminal log(F_T/F_0) of Fig. 4(c) (paper Sec. 8)
EXP9_FIG4C_MATURITIES = (1.0, 0.25, 1 / 12)  # maturities of the Fig. 4(c) panels, years (paper Sec. 8)
EXP9_FIG4C_N_PATHS_PAPER = 4_000_000  # paths of the conditioned average, paper-scale run (not specified in the paper)
EXP9_FIG4C_N_PATHS_RUN = 400_000  # paths of the conditioned average, default run
EXP9_FIG4C_N_STEPS = 100  # time-grid points of the stored conditional mean path (not specified in the paper)
EXP9_HEAT_TIMES = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.5)  # heat times tau of Fig. 4(d) (paper Sec. 8: [1e-3, 0.5])
EXP9_HEAT_DISTANCES = (0.0, 0.5, 1.0, 2.0, 5.0)  # geodesic distances of Fig. 4(d) (paper Sec. 8)
EXP9_RHO0_CASES = ((1.0, 0.3, 0.3), (1.0, 0.5, 0.4), (0.25, 0.2, 0.3), (0.5, 0.4, 0.25))  # (T, log-move x, sigma_T) of the rho = 0 functional (not specified in the paper)
EXP9_RHO0_N_PATHS_PAPER = 4_000_000  # bridge paths of the rho = 0 functional, paper-scale run (not specified)
EXP9_RHO0_N_PATHS_RUN = 400_000  # bridge paths of the rho = 0 functional, default run
PAPER_EXP9_IDENTITY_BP = 1.2e-11  # max |geometric - Hagan leading| at beta = 1, in bp (paper Sec. 8)
PAPER_EXP9_FIG4A = {0.0: (30.1, 30.3, 30.2), -0.6: (38.6, 39.2, 38.8)}  # log-moneyness -> (geodesic, Hagan, MC) in % at T = 0.5 (paper Sec. 8)
PAPER_EXP9_FIG4A_GAP_BP = (24.0, 34.0)  # geodesic and Hagan distance to MC at T = 0.5, bp (paper Sec. 8)
PAPER_EXP9_FIG4B_GEODESIC_BP = (2.2, 3.4, 6.7, 11.2, 20.0, 33.0)  # mean |IV error| of the geodesic smile by maturity, bp (paper Fig. 4b)
PAPER_EXP9_FIG4B_HAGAN_BP = (2.0, 3.0, 5.2, 9.0, 20.0, 60.0)  # mean |IV error| of full Hagan by maturity, bp (paper Fig. 4b)
PAPER_EXP9_FIG4B_T2_BP = (32.8, 60.8)  # (pure geometry, full Hagan) mean error at T = 2, bp (paper Sec. 8)
PAPER_EXP9_NOISE_FLOOR_BP = (1.9, 2.5)  # Monte Carlo noise floor of Fig. 4(b), bp (paper Sec. 8)
PAPER_EXP9_SLOPE_RANGE = (0.73, 0.88)  # log-log slope of the MC error vs maturity (paper Sec. 8; theory 1)
PAPER_EXP9_FIG4C_RMS = (0.276, 0.074, 0.028)  # RMS of conditional mean path vs geodesic for T = 1, 1/4, 1/12 (paper Fig. 4c)
PAPER_EXP9_FIG4C_PCT = (16.8, 4.5, 1.7)  # the same in percent (paper Sec. 8)
PAPER_EXP9_HEAT_ERR_RANGE = (8e-5, 3.0e-2)  # relative error range of the Varadhan form with the volume factor, d <= 2 (paper Sec. 8)
PAPER_EXP9_NOFACTOR_D2_RANGE = (0.32, 0.36)  # relative error without the volume factor at d = 2, t in [1e-2, 0.5] (paper Sec. 8)

# ---------------------------------------------------------------- exp 10: FX SABR calibration and beta profiling
# Only the data-independent part is run (FX market smiles are not available); source: paper Sec. 10.
# Synthetic 13-strike smile used for beta-profiling shares: the experiment-6 smile (theta_0, T=1, K/F in [0.6, 1.6]).
EXP10_SYNTH_THETA = EXP6_THETA0
EXP10_SYNTH_T = 1.0
EXP10_SYNTH_N_STRIKES = 13
EXP10_SYNTH_K_RANGE = (0.6, 1.6)
# Beta grid of the profile (11 points, 0 to 1); source: paper Sec. 10.
EXP10_BETA_GRID_SIZE = 11
# Tolerances (bp of vol) for the share of grid points within tolerance; source: paper Sec. 10.
EXP10_TOLERANCES_BP = (29.0, 10.0, 5.0, 2.0)
# Round-trip checks: forward, maturity (years), SABR (beta = 1) parameters (alpha, beta, nu, rho) of the synthetic
# FX smile for the five-point construction (not specified in the paper), and the number of random strike<->delta cases.
EXP10_FX_FORWARD = 1.10
EXP10_FX_T = 1.0
EXP10_FX_THETA = (0.09, 1.0, 0.9, -0.25)
EXP10_ROUNDTRIP_CASES = 200
EXP10_SEED = 0
# Paper reference numbers for the synthetic 13-strike smile (share of 11 beta grid points within tolerance).
PAPER_EXP10_SYNTH_SHARES = {29.0: 1.00, 10.0: 0.82, 5.0: 0.45, 2.0: 0.09}
# Market part (paper Sec. 9.1-9.2, Table 7). The OTC bid/ask vol quotes of the paper are replaced by FX-ETF option smiles
# (not in the paper); the per-smile noise proxy `tol_proxy` replaces the bid-ask tolerance.
EXP10_PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCAD", "USDCHF", "AUDUSD"]  # paper Sec. 9.1 (6 pairs)
EXP10_TENORS = ["1M", "3M", "6M", "1Y"]  # paper: 1M/3M/1Y; 6M is loaded too, rows exist only for a few pairs
EXP10_START = "2012-12-20"
EXP10_END = "2026-12-04"
# Subsampling: first available smile of each calendar week (fits, paper: 13,026 smiles) / month (profiles, 3110 smiles) per pair-tenor.
EXP10_FIT_FREQ = "W"
EXP10_PROFILE_FREQ = "M"
EXP10_MEDIAN_TOL_BP = 29.0  # paper Sec. 9.1: median per-smile tolerance; used as sensitivity replacement of tol_proxy
EXP10_NU2T_THRESHOLD = 1.25  # paper Sec. 9.2 / Fig. 5d: nu^2 T above which the beta = 1 fit is flagged
EXP10_NU2T_QUANTILE = 0.99
EXP10_HIST_BINS = 40  # Fig. 5d histogram bins (not specified in the paper)
# Number of smiles of the tiny smoke run (not specified in the paper).
EXP10_QUICK_SMILES = 12
# Paper reference numbers (Sec. 9.1-9.2, Table 7, Fig. 5c-d).
PAPER_EXP10_N_FIT = 13026
PAPER_EXP10_N_PROFILE = 3110
PAPER_EXP10_MEDIAN_RMS_BP = 2.1
PAPER_EXP10_FIT_WITHIN_TOL = 0.999
PAPER_EXP10_MEDIAN_TOL_BP = 29.0
PAPER_EXP10_PROFILE_SHARES = {"bid_ask": 0.999, 10.0: 0.987, 5.0: 0.906, 2.0: 0.441}
PAPER_EXP10_RHO_BETA0_BETA1 = (-0.133, -0.216)
PAPER_EXP10_NU2T_MEDIAN = {"1M": 0.25, "3M": 0.33, "1Y": 0.48}
PAPER_EXP10_NU2T_Q99_RANGE = (0.59, 0.82)
PAPER_EXP10_NU2T_SHARE_ABOVE = 0.0004

# ---------------------------------------------------------------- exp 11: vol-elasticity family fits

# Exponents p of the vol-elasticity family dsigma = nu sigma^p dW (beta = 1); source: paper Sec. 9.3, Table 8.
EXP11_P_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)
# Data: 1M FX-ETF smiles, pairs and window (the OTC dataset of the paper is replaced by ETF-option smiles; not in the paper).
EXP11_PAIRS = ["EURUSD", "USDJPY", "GBPUSD"]
EXP11_TENOR = "1M"
EXP11_START = "2014-06-01"
EXP11_END = "2026-12-01"
# Sampling frequency of the smiles (monthly / weekly): paper Sec. 9.3 uses 515 smiles; reduced run is monthly.
EXP11_FREQ_PAPER = "weekly"
EXP11_FREQ_RUN = "monthly"
# Fit bounds on (sigma0, nu_eff, rho) with nu_eff = nu sigma0^(p-1) (scaling reduction); not specified in the paper.
EXP11_SIGMA0_BOUNDS = (1e-3, 2.0)
EXP11_NU_EFF_BOUNDS = (1e-3, 30.0)
EXP11_RHO_BOUND = 0.999
# Multi-start grid for (nu_eff, rho); sigma0 starts at the ATM vol. Not specified in the paper.
EXP11_START_NU = (0.3, 1.0, 3.0)
EXP11_START_RHO = (-0.4, 0.4)
# Tolerances (bp of vol RMS) of the "all five p within tol of the best" shares; source: paper Sec. 9.3.
EXP11_NEAR_BEST_BP = (1.0, 0.5)
# Closed-form check of the p = 1 solver: (sigma0, nu, rho, strikes k); not specified in the paper.
EXP11_CLOSED_FORM_CASES = ((0.3, 0.7, -0.6), (0.1, 1.2, 0.3), (0.08, 0.5, -0.1))
EXP11_CLOSED_FORM_K = (-0.5, -0.1, -0.02, 0.02, 0.1, 0.5)
# Date window of the tiny smoke run (EURUSD only; not specified in the paper).
EXP11_QUICK_WINDOW = ("2015-04-01", "2015-05-01")
# Paper reference numbers (Sec. 9.3, Table 8, Figure 6c). Keys are p.
PAPER_EXP11_MEDIAN_RMS_BP = {0.0: 1.29, 0.5: 1.40, 1.0: 1.99, 1.5: 2.84, 2.0: 3.71}
PAPER_EXP11_BEST_SHARE = {0.0: 0.563, 0.5: 0.285, 1.0: 0.113, 1.5: 0.031, 2.0: 0.008}
PAPER_EXP11_WILCOXON = {"p0_vs_p1": 1.6e-21, "p1_vs_p2": 9e-84, "p0_vs_p05": 0.41}
PAPER_EXP11_N_SMILES = 515
PAPER_EXP11_PAIRS_P0_BEST = 5  # of 6 pairs (USDJPY prefers p ~ 0.5)
PAPER_EXP11_ALL_WITHIN_TOL = 0.998
PAPER_EXP11_MEDIAN_TOL_BP = 29.0
PAPER_EXP11_NEAR_BEST = {1.0: 0.126, 0.5: 0.037}
PAPER_EXP11_IQR_BP = {0.0: (0.8, 1.3, 1.8), 2.0: (2.4, 3.7, 5.2)}

# ---------------------------------------------------------------- exp 12: Heston vs Bates
# Data: FX smiles reconstructed from FX-ETF options through data.data_loader.load_fx_smiles (cached). The paper's 1025 monthly
# pair-days with 1M/3M/1Y x 5 quotes are not available; three-tenor coverage is thin, so the main set uses the 1M+3M pair-days
# (10 quotes) and the 1M+3M+6M pair-days (15 quotes) are an extra set. Deviation from the paper (Sec. 9.4).
EXP12_PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCAD", "USDCHF", "AUDUSD"]  # loader call (cache key)
EXP12_LOAD_TENORS = ["1M", "3M", "6M", "1Y"]  # loader call (cache key)
EXP12_START = "2012-12-20"  # loader call (cache key)
EXP12_END = "2026-12-04"  # loader call (cache key)
EXP12_TENOR_SETS = (("1M", "3M"), ("1M", "3M", "6M"))  # (main, extra) required tenors per pair-day (paper: 1M, 3M, 1Y)
# Pair-day selection: every pair-day carrying all required tenors (223 for 1M+3M, 46 for 1M+3M+6M; not specified in the paper).
EXP12_MAX_PAIR_DAYS_PAPER = None  # None = all pair-days of the set
EXP12_MAX_PAIR_DAYS_RUN = None  # None = all pair-days of the set (calibration is fast enough to use the full list)
# Model: forward measure with zero domestic and foreign rates, Black on the forward (rates unavailable; not specified in the paper).
EXP12_COS_N = 256  # COS series terms per smile (validated against Gil-Pelaez; not specified in the paper)
EXP12_COS_L = 12.0  # COS truncation width in cumulant standard deviations (Fang-Oosterlee 2008)
EXP12_COS_N_REFERENCE = 2048  # terms of the high-accuracy COS (validation against Gil-Pelaez, re-pricing of the fits)
EXP12_COS_L_REFERENCE = 30.0  # truncation width of the high-accuracy COS (heavy-tailed, Feller-violating fits need > 12)
EXP12_PARAM_LOWER = (1e-4, 0.1, 1e-4, 0.01, -0.99, 0.01, -0.5, 0.01)  # v0, kappa, theta, xi, rho, lam, mu_j, delta_j (not specified in the paper)
EXP12_PARAM_UPPER = (1.0, 12.0, 1.0, 3.0, 0.99, 5.0, 0.5, 0.5)  # upper bounds, same order (not specified in the paper)
EXP12_N_HESTON_STARTS = 3  # best global-grid points refined by least squares (not specified in the paper)
EXP12_BOUND_FRAC = 0.005  # a parameter is "on a bound" within this fraction of its (log-)range (not specified in the paper)
EXP12_PENALTY_VOL = 1.0  # vol assigned to non-finite model prices during the search (not specified in the paper)
# Tolerance: tol_proxy of each smile (noise proxy replacing the bid-ask tolerance) for every quote; sensitivity at 29 bp.
EXP12_TOL_SENSITIVITY_BP = 29.0  # fixed tolerance sensitivity (paper: median bid-ask tolerance 29 bp)
EXP12_TOL_PROFILE_BP = 10.0  # tight tolerance of the kappa profile (paper Sec. 9.4)
# kappa profiling: fix kappa on a log grid, refit the other parameters (paper: 343 pair-days; here a stratified subsample).
EXP12_KAPPA_GRID_N = 12  # grid points on [0.1, 12], log-spaced (paper Sec. 9.4: log grid; size not specified)
EXP12_N_PROFILE_PAPER = 343  # pair-days profiled in the paper
EXP12_N_PROFILE_RUN = 100  # cap of the stratified subsample (systematic sample over pair, year, date order)
# Bates ridge check: fix delta_j on a log grid, refit; near-optimal = RMS within this many bp of the best (not specified).
EXP12_DELTA_GRID = (0.02, 0.035, 0.06, 0.1, 0.17, 0.3, 0.5)  # delta_j grid of the ridge profile (not specified in the paper)
EXP12_N_RIDGE_PAPER = 100  # pair-days of the ridge profile in the --full run
EXP12_N_RIDGE_RUN = 40  # pair-days of the ridge profile in the default run
EXP12_NEAR_OPT_BP = 1.0  # near-optimal window of the ridge check
EXP12_STAT_BAND = (0.01, 0.99)  # stationary CIR variance band for the curvature spread (not specified in the paper)
EXP12_N_WORKERS = 2  # worker processes of the calibration loop
EXP12_QUICK_PAIR_DAYS = 4  # pair-days of the smoke run
EXP12_VALIDATION_CASES = (  # (v0, kappa, theta, xi, rho, lam, mu_j, delta_j, T): COS vs Gil-Pelaez cases
    (0.04, 2.0, 0.04, 0.3, -0.7, 0.0, 0.0, 0.0, 0.25),
    (0.01, 3.0, 0.012, 0.6, -0.4, 0.0, 0.0, 0.0, 1 / 12),
    (0.02, 1.0, 0.03, 0.8, 0.3, 0.0, 0.0, 0.0, 0.5),
    (0.01, 4.0, 0.008, 0.3, -0.3, 0.5, -0.05, 0.1, 0.25),
    (0.02, 1.5, 0.03, 0.5, -0.5, 1.5, 0.0, 0.05, 1 / 12),
)
# Reference values reported in the paper (Sec. 9.4, Table 9); tenors 1M / 3M / 1Y.
PAPER_EXP12_N_PAIR_DAYS = 1025
PAPER_EXP12_HESTON_RMS_BP = {"1M": 11.9, "3M": 11.1, "1Y": 8.5, "pooled": 11.2}
PAPER_EXP12_BATES_RMS_BP = {"1M": 6.1, "3M": 7.7, "1Y": 4.6, "pooled": 6.5}
PAPER_EXP12_HESTON_INSIDE_TOL = 0.53
PAPER_EXP12_BATES_INSIDE_TOL = 0.74
PAPER_EXP12_FELLER_MEDIAN = 0.47
PAPER_EXP12_FELLER_VIOLATING = 1.00
PAPER_EXP12_SOFT_SHARES = {"kappa": 0.82, "xi": 0.11, "theta": 0.05}  # median norm shares of the softest direction
PAPER_EXP12_BATES_ON_BOUND = 0.34
PAPER_EXP12_JUMP_VAR_SHARE = 0.21
PAPER_EXP12_KAPPA_GRID_INSIDE = {"bid_ask": 0.83, "10bp": 0.39}
PAPER_EXP12_N_PROFILE = 343
PAPER_EXP12_SPEARMAN_SPREAD = {"pooled": 0.37, "per_pair_range": (0.28, 0.49)}
PAPER_EXP12_SPEARMAN_K0_ERR_1M = -0.04

# ---------------------------------------------------------------- exp 13: skew maturity structure
# Data: FX-ETF smiles (daily) of six pairs; the OTC dataset with 1025 aligned 1M/3M/1Y pair-days is not available (paper Sec. 9.4).
EXP13_PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCAD", "USDCHF", "AUDUSD"]
EXP13_START = "2012-12-20"
EXP13_END = "2026-12-04"
# Triples of tenors (labels of the loader); main run uses 1M/3M/6M (deviation: the paper uses 1M/3M/1Y), the extra one 1M/3M/1Y.
# Maturities T (years) are taken from the loader column T (constant tenors, year fractions as stored by the loader; the day count is not
# specified in the paper).
EXP13_TENORS = ("1M", "3M", "6M")
EXP13_TENORS_EXTRA = ("1M", "3M", "1Y")
# Bounds (1/year) and number of grid points of the log-grid over the mean-reversion speed lambda in the 1-D profile search
# (log a is profiled out in closed form); not specified in the paper.
EXP13_LAMBDA_BOUNDS = (1e-3, 1e3)
EXP13_LAMBDA_GRID = 61
# Synthetic validation: number of random days, gamma range of the power-law generator, (a, lambda) ranges of the lambda-SABR
# generator (a: skew level at T -> 0; lambda in 1/year), maturities (years), seed; not specified in the paper.
EXP13_SYNTH_DAYS = 200
EXP13_SYNTH_GAMMA = (0.05, 0.6)
EXP13_SYNTH_A = (-0.4, -0.05)
EXP13_SYNTH_LAMBDA = (0.3, 20.0)
EXP13_SYNTH_T = (1.0 / 12.0, 0.25, 0.5)
EXP13_SEED = 0
# Number of aligned days of the tiny smoke run; not specified in the paper.
EXP13_QUICK_DAYS = 6
# Paper reference numbers (Sec. 9.4, Figure 6d).
PAPER_EXP13_N_DAYS = 1025
PAPER_EXP13_N_SAME_SIGN = 950
PAPER_EXP13_MEDIAN_RMS_BP = {"1M": 1.9, "3M": 2.2, "1Y": 2.4}
PAPER_EXP13_POWER_WIN_SHARE = 0.68
PAPER_EXP13_MEDIAN_LOG_RMSE = {"power": 0.031, "lambda_sabr": 0.066}
PAPER_EXP13_WILCOXON_P = 2e-45
PAPER_EXP13_PAIR_WIN_SHARE = {"AUDUSD": 0.76, "USDCHF": 0.75, "EURUSD": 0.68, "GBPUSD": 0.68, "USDCAD": 0.63, "USDJPY": 0.58}
PAPER_EXP13_PAIR_GAMMA = {"AUDUSD": 0.24, "USDCHF": 0.33, "EURUSD": 0.22, "GBPUSD": 0.19, "USDCAD": 0.30, "USDJPY": 0.39}
PAPER_EXP13_GAMMA_POOLED = (0.15, 0.27, 0.39)


# ---------------------------------------------------------------- exp 14: out-of-sample covariance averaging

# Data: dividend-adjusted daily closes of 10 ETFs, log returns (paper Sec. 5, Table 10).
EXP14_TICKERS = ["SPY", "TLT", "IEF", "GLD", "EFA", "EEM", "LQD", "HYG", "VNQ", "DBC"]
EXP14_START = "2007-06-04"  # first date of the paper sample
EXP14_END = "2026-12-04"  # last date of the paper sample
# Robustness universe: 8 funds without HYG and DBC, longer history (paper Sec. 5; ticker set and start from the paper).
EXP14_ROBUST_TICKERS = ["SPY", "TLT", "IEF", "GLD", "EFA", "EEM", "LQD", "VNQ"]
EXP14_ROBUST_START = "2005-01-03"  # not specified in the paper; earliest date with data for all 8 funds
# Configurations (window length w in days, number of windows n, evaluation horizon h in days) - paper Table 10.
EXP14_CONFIGS = [(21, 12, 21), (21, 36, 63), (63, 4, 63), (63, 12, 63), (63, 24, 63)]
# Rebalancing: last trading day of each calendar month (not specified in the paper).
# Sample covariance: ddof=1 per window, per-window demeaning (not specified in the paper).
# Realised risk: root mean square of the daily portfolio returns over the next h days (mean-zero second moment; not specified).
EXP14_BOOTSTRAP_BLOCK = 6  # moving-block bootstrap block length in rebalancing dates (paper Fig. 5a)
EXP14_N_BOOT_PAPER = 4000  # bootstrap resamples (paper Fig. 5a)
EXP14_N_BOOT_RUN = 500  # reduced default run
EXP14_CONTROL_REPS_PAPER = 20  # Gaussian-control replications (number not specified in the paper)
EXP14_CONTROL_REPS_RUN = 3  # reduced default run
EXP14_SEED = 14  # seed of bootstrap and Gaussian control (not specified in the paper)
EXP14_WISHART_CHECK = (20, 10)  # (window degrees of freedom, dimension) of the analytic vs simulated shift b (paper Sec. 5)
EXP14_WISHART_SIMS = 400000  # Monte-Carlo size of the Wishart shift check

# Reference values reported in the paper.
PAPER_EXP14_WISHART_B = {"simulated": -0.3410, "analytic": -0.3411}
# Under-report in % per configuration, columns euclid / bures / logeuclid / karcher / karcher_corrected / ledoit_wolf:
# only the first row (21x12) is quoted in full; the others are given as ranges.
PAPER_EXP14_TABLE10_ROW_21x12 = [-0.6, 32.2, 43.1, 32.1, 11.4, -9.5]
PAPER_EXP14_RANGES = {"logeuclid": (12.8, 43.1), "karcher": (9.9, 32.1), "bures": (6.4, 32.2), "ledoit_wolf": (-14.5, -3.9)}
PAPER_EXP14_LW_EXTRA_VOL_PCT = (0.3, 2.3)  # Ledoit-Wolf realised vol above Euclid
# Fig. 5a Karcher under-report, (lower, point, upper) in %.
PAPER_EXP14_KARCHER_CI = {"21x12": (20, 32, 45), "21x36": (16, 31, 51), "63x24": (0, 17, 38), "63x12": (-2, 10, 27), "63x4": (6, 18, 30)}
# Gaussian control, Karcher under-report in % (configurations 21x12, 21x36, 63x4, 63x12).
PAPER_EXP14_CONTROL_KARCHER = {"21x12": 19.9, "21x36": 19.7, "63x4": 7.0, "63x12": 5.2}
PAPER_EXP14_OBSERVED_MINUS_CONTROL = {"21x12": 12.2, "21x36": 11.3, "63x4": 10.7, "63x12": 4.7}
PAPER_EXP14_CORRECTED_RESIDUAL = {"21x12": 11.4, "21x36": 10.4, "63x4": 12.3, "63x12": 4.8}
PAPER_EXP14_BURES_CONTROL_21 = 26.0  # Bures-Wasserstein under constant covariance, 21-day windows (Karcher: 19.5)
