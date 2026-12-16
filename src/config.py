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

# ---------------------------------------------------------------- exp 9: SABR asymptotics validation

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

# ---------------------------------------------------------------- exp 11: vol-elasticity family fits

# ---------------------------------------------------------------- exp 12: Heston vs Bates

# ---------------------------------------------------------------- exp 13: skew maturity structure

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
