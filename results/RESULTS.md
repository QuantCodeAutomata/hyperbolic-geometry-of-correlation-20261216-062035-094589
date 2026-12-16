# Results: Hyperbolic Geometry of Correlation

Paper: Egor S. Galkin, "Hyperbolic Geometry of Correlation", arXiv:2612.20289v2 [q-fin.ST] (2026), https://arxiv.org/abs/2612.20289.

Every number below is read from the files saved in `results/` by the experiment scripts (`python -m exp.<name>`; see README.md). Verdicts: *reproduced* = within the paper's stated range or within 10% of its value with the same sign and the qualitative result holds; *not reproduced* = opposite sign, difference above 50%, or the qualitative claim fails; otherwise *partially reproduced*. For precision metrics reported near machine epsilon, a residual of the same order of magnitude or smaller counts as reproduced.

Experiments 1-9 and 14 and the method parts of 10-13 use synthetic inputs or ETF prices; the market-smile parts of experiments 10-13 use FX smiles reconstructed from FX-ETF options (see Deviations), on a much smaller sample than the paper's.

## Numerical verification of the SABR hypercycle theorem

Tests that, in the whitened chart (xi, eta) of the SABR metric (curvature -nu^2), a constant-strike line is a hypercycle at constant distance delta = |artanh(rho)|/nu from the reference geodesic, independent of position along the line, and that delta = 0 iff rho = 0. The symbolic part pulls the inverse diffusion matrix back to (xi, eta) and checks the metric (Eq. 5), Christoffel symbols, curvature, geodesics, Lemma 1 and the hypercycle offset. The numerical part evaluates delta along strike lines in double precision with direct subtraction xi - c: unit chart (nu = 1), x_K = 0.5, rho = -0.4, eta = sigma/nu in [0.01, 10] on 400 points, on both a linear and a logarithmic eta grid (the paper does not say which); the Fig. 1 lines (rho = -0.6, -0.2, 0.2, 0.6; x_K = 0.5; eta in [0.01, 5]; 60 points each = 240 points); and an independent check on 12 cases (x_K = ln 1.15 and 0.5, three rho each, grids of 6 and 400 points on eta in [0.05, 7]). A second form of delta, computed from the closed form u = -rho/sqrt(1-rho^2) without subtraction, is also evaluated.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| std of delta along strike line (rho = -0.4, nu = 1), linear eta grid | 2.3e-16 | 1.6e-15 | reproduced — below the paper's value |
| std of delta, logarithmic eta grid | 1.6e-15 | 1.6e-15 | reproduced |
| range of delta, linear eta grid | 4.6e-15 | 9.4e-15 | reproduced — below the paper's value |
| range of delta, logarithmic eta grid | 1.5e-14 | 9.4e-15 | reproduced — same order of magnitude (rounding-level residual) |
| max range of delta over the four Fig. 1 lines (240 points) | 5.1e-15 | 8.1e-15 | reproduced — below the paper's value |
| max abs(delta - abs(artanh rho)) over the 240 Fig. 1 points | 5.0e-15 | 5.8e-15 | reproduced — below the paper's value |
| delta for abs(rho) = 0.2 (Fig. 1) | 0.2027 | 0.20 | reproduced |
| delta for abs(rho) = 0.6 (Fig. 1) | 0.6931 | 0.69 | reproduced |
| max spread of delta, independent check (12 cases), direct subtraction | 1.3e-15 | 3.0e-15 | reproduced — below the paper's value |
| max spread of delta, subtraction-free form | 0 (exact) | 2.2e-16 | reproduced — at or below the paper's value |
| delta at rho = 0; side of the geodesic equals -sign(rho) on all lines | 0; holds on all four lines | 0; holds | reproduced |
| symbolic identities (pull-back metric Eq. 5, Christoffel symbols, Ricci = -nu^2 g, curvature -nu^2, geodesic equations, Lemma 1, hypercycle offset = -rho eta / sqrt(1-rho^2)) | 19 of 19 true | all stated | reproduced |

## Decomposition of Hagan's x-function (Proposition 3) and the prefactor as an exact CEV arc length

Tests that nu times the SABR distance to the strike equals Hagan's x-function |x_H(z)|, that x_H(z) = arcsinh((z - rho)/sqrt(1-rho^2)) + artanh(rho) (Proposition 3), that the CEV arc length in Hagan's prefactor is exactly x_F - x_K (Eq. 15), and sizes the error of Hagan's leading-order formula (Remark 4). Setup: F = 100, alpha = 0.25, beta = 0.6, nu in {0.35, 0.5}, rho in {-0.7, -0.4, 0, 0.4, 0.7}, 46 log-spaced strikes in [60, 150] (460 cases) for the distance check against a numerical minimisation over the terminal volatility; Proposition 3 on an 801 x 39 grid over z in [-8, 8], rho in [-0.95, 0.95]; the arc-length identity for beta in {0, 0.3, 0.6, 0.9}, with a 50-digit reference. The error budget uses beta in {0.3, 0.5, 0.7}, alpha in {0.25, 5}, nu in {0.35, 0.5}, rho = -0.4 and strike ranges [60, 150], [30, 300], [20, 500], comparing the exact geodesic smile with the smile using the truncated prefactor only and with Hagan's leading-order form.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| max abs(nu d - abs(x_H)) over 460 cases | 1.6e-14 | 3e-13 | reproduced — below the paper's value |
| max abs(x_H - decomposition) on the 801 x 39 grid (Prop. 3) | 2.5e-13 | 2.1e-13 | reproduced — same order of magnitude (rounding-level residual) |
| max abs residual of the arc-length identity u_exact = x_F - x_K | 2.1e-14 | 1.1e-15 | partially reproduced — identity holds to rounding level but the residual is 19 times the paper's; it grows with the size of the coordinates (F = 100 here, F not given in the paper); the relative residual 4.9e-13 comes from the direct subtraction, the exact form has relative error 3.6e-14 against 50 digits |
| max abs(x_H(z) - arcsinh z) at rho = 0 | 4.4e-16 | 0 | reproduced — rounding level |
| max cost of truncating the prefactor series, beta >= 0.3 (bp) | 2.0e-5 on [60, 150]; 0.034 on the widest range [20, 500] | about 0.1 | reproduced — below 0.1 bp in every configuration |
| Hagan leading-order vs exact geodesic smile, max discrepancy (bp) | 0.4 to 4.2 on [60, 150]; up to 123.1 on [20, 500] (beta = 0.3, alpha = 5, nu = 0.5) | 118 | partially reproduced — the paper's configuration is not given; its magnitude is attained only for the widest strike range |
| share of the discrepancy due to the z-substitution (bp at the worst strike) | 123.1 of 123.1 (100%) | 86 of 118 (73%) | partially reproduced — z-substitution dominates as claimed, but alone it accounts for the whole discrepancy; truncating u inside z costs at most 0.02 bp |

## Gauge group of SABR parameters (Proposition 5, Table 2)

Tests that the map (x_F, x_K, alpha) -> (A x_F + C, A x_K + C, A alpha) acts as a PSL(2, R) isometry of the whitened chart, so every distance d(K) is invariant, while the Black-Scholes smile is invariant only on the observable subgroups (Table 2). Setup: F = 100, alpha = 0.25, nu = 0.35, rho = -0.4, beta = 0.6, A = 1.7, C = 0.35, 46 log-spaced strikes in [60, 150]; the beta = 1 rows use nu = 0.35, rho = -0.4. The converse minimises the sup-norm distance residual between rho = -0.4 and rho = 0.1 over (log A, C) with 12 random Nelder-Mead restarts (all 12 reach the same minimum). Smile discrepancies are in implied-volatility basis points.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| F' = F(A x_F + C) | 389.2259 | 389.226 | reproduced |
| alpha' = A alpha | 0.425 | 0.425 | reproduced |
| max abs(d - d') over 46 strikes, general gauge | 2.1e-14 | 8.9e-15 | reproduced — same order of magnitude (rounding-level residual) |
| Table 2, general gauge (A = 1.7, C = 0.35, beta = 0.6): max smile discrepancy (bp) | 13.67 | 13.7 | reproduced |
| Table 2, translation only (A = 1, C = 0.7, beta = 0.6) (bp) | 44.93 | 44.9 | reproduced |
| Table 2, translation only, beta = 1 (bp) | 3.1e-10 | 1.1e-10 | reproduced — both zero to floating-point precision |
| Table 2, general gauge, beta = 1 (A = 1.7, C = 0.7) (bp) | 2075.5 | 2075.5 | reproduced |
| Table 2, dilation only (A = 2.2, C = 0, beta = 0.6) (bp) | 5.0e-11 | 5.8e-12 | reproduced — both zero to floating-point precision (ratio 8.6, same order) |
| control check, general gauge: direct bp minus bp from the log(F/K) mismatch (bp) | 9.3e-11 | 3.9e-12 | partially reproduced — agreement is at rounding level but 24 times the paper's |
| control check, maximum over the five Table 2 rows (bp) | 1.5e-9 | 3.9e-12 | partially reproduced — dominated by the 2075 bp row, rounding error scales with the discrepancy |
| beta = 1 translation: max abs(F'/F - e^C); max abs(log(F'/K') - log(F/K)) | 8.9e-16; 7.1e-16 | 0 (exact) | reproduced — rounding level |
| beta = 0.6 dilation A = 2.2: relative error of F'/F and K'/K vs A^(1/(1-beta)); max abs change of log(F/K) | 2.2e-16, 6.7e-16; 1.1e-15 | 0 (exact) | reproduced — rounding level |
| converse: best sup-norm residual between rho = -0.4 and rho = 0.1 over all gauge elements (no gauge: 1.354) | 0.926 | 1.14 | partially reproduced — same conclusion (no gauge element matches a different rho; minimum at log A = -0.078, C = 0.950), value 19% lower |
| actual gauge element (same rho), full action on state and strikes: max abs(d - d') | 2.1e-14 | 5e-15 | reproduced — same order of magnitude (rounding-level residual) |
| symbolic checks (PSL(2,R) action, Moebius form of the gauge, z invariance) | 6 of 6 true | all stated | reproduced |

## SPD(2) shape space, rho = tanh(distance) and geodesic averaging for risk estimation (Table 3)

Tests the pull-back of the affine-invariant metric on 2 x 2 covariance matrices to (scale, xi, eta) (Eq. 18), the distance decomposition (Eq. 19), the identity rho = tanh(distance to the axis {rho = 0}), and the Table 3 claim that geodesic (Karcher and log-Euclidean) averages of window covariances understate the risk of the minimum-variance portfolio, while the Euclidean mean does not. Setup: 3000 random SPD(2) pairs (log-uniform eigenvalues in [0.1, 10], Haar-random rotations); rays of fixed rho in {0.2, 0.5, 0.9} with k = sigma1/sigma2 over a factor 20 (41 points). Table 3: calm (equicorrelation 0.2) and crisis (0.8) regimes for 2 and 5 assets, 20 overlapping windows of 63 days shifted by 21 days over a 462-day regime sequence (crisis from day 13 for 219 days), calm volatility 13.5%, crisis/calm volatility ratio 2.64, a volatility dispersion across assets of -0.117; window covariances are the regime mixtures, the minimum-variance portfolio is built from the averaged covariance, "reported" risk is its risk under the average, "realised" risk its risk under the true mixture covariance of the sequence, and the error is realised/reported - 1. The regime parameters are not given in the paper (see Deviations).

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| max abs error of the distance decomposition (3000 pairs) | 1.9e-13 | 2.40e-13 | reproduced — below the paper's value |
| max relative error of the distance decomposition | 3.5e-14 | 2.91e-14 | reproduced — same order of magnitude (rounding-level residual) |
| rho = 0.9 ray: mean distance to the axis; tanh of it | 1.472219; 0.900000 | 1.472219; 0.900000 | reproduced |
| std of the ray distance as k varies by a factor 20 (rho = 0.9) | 2.2e-16 | 2.65e-16 | reproduced — below the paper's value |
| metric of Eq. 18 obtained by symbolic pull-back | matches | stated | reproduced |
| determinant swelling, 2 assets (Euclidean mean det / geometric mean of dets) | 1.715 | 1.696 | reproduced |
| determinant swelling, 5 assets | 2.239 | 2.467 | reproduced — 9.2% below, within 10% |
| Euclidean mean, 2 assets: reported / realised risk (%) | 26.96 / 26.55 | 27.14 / 26.80 | reproduced |
| Euclidean mean, 5 assets: reported / realised risk (%) | 22.40 / 22.06 | 21.67 / 21.71 | reproduced |
| Karcher mean, 2 assets: reported risk (%) | 20.95 | 21.43 | reproduced |
| Karcher mean, 5 assets: reported risk (%) | 16.35 | 16.29 | reproduced |
| risk error, Euclidean, 2 assets (%) | -1.5 | -1.3 | partially reproduced — same sign, 0.2 points apart |
| risk error, log-Euclidean, 2 assets (%) | 26.8 | 25.9 | reproduced |
| risk error, Karcher, 2 assets (%) | 26.8 | 25.7 | reproduced |
| risk error, Euclidean, 5 assets (%) | -1.5 | 0.1 | not reproduced — opposite sign by the numerical rule; both are within 1.5 points of zero and the qualitative claim (Euclidean mean unbiased, geodesic means under-report) holds |
| risk error, log-Euclidean, 5 assets (%) | 36.3 | 37.3 | reproduced |
| risk error, Karcher, 5 assets (%) | 36.1 | 36.0 | reproduced |

## Geodesic vs linear interpolation of stress scenarios (Table 4, Figure 2)

Tests that along the calm-to-crisis path (equicorrelation 0.2 -> 0.8) the straight-line interpolation of covariance matrices distorts determinant, minimum volatility and VaR99 relative to the geodesic, and that the geodesic is collinear (a hyperbolic line in the shape space), has constant speed and keeps log-determinant affine in t. Setup: t grid with step 0.025, 2 and 5 assets, crisis/calm volatility ratio 2.25, calm volatility 15%, volatility dispersion 0.2 (asset i scaled by linspace(0.8, 1.2, 5)[i]); VaR99 = 2.326 times the minimum portfolio volatility, unit notional. Distortion is the percentage difference of the linear-path quantity over the geodesic one; "max" is the maximum over t. Collinearity and constant-speed checks use 20 random SPD pairs (log-uniform eigenvalues in [0.1, 10]). Regime volatilities are not given in the paper; the ratio and dispersion were chosen to match Table 4 (see Deviations).

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| Table 4: determinant distortion, 2 assets: max % (at t) | 63.8 (0.350) | 66.9 (0.350) | reproduced — 4.7% below, same location |
| Table 4: determinant distortion, 5 assets | 107.4 (0.325) | 108.0 (0.325) | reproduced |
| Table 4: minimum-volatility distortion, 2 assets | 27.2 (0.350) | 27.2 (0.325) | reproduced — peak is flat, one grid step apart |
| Table 4: VaR99 distortion, 5 assets | 36.6 (0.275) | 36.1 (0.275) | reproduced |
| Fig. 2(b) determinant, 5 assets at t = 0, 0.25, 0.5, 0.75, 1 (%) | 0, 104, 92, 46, 0 | 0, 106, 91, 42, 0 | reproduced — largest deviation 9% at t = 0.75 |
| Fig. 2(b) determinant, 2 assets | 0, 60, 57, 31, 0 | 0, 64, 58, 32, 0 | reproduced — largest deviation 6% |
| Fig. 2(b) VaR99, 5 assets | 0, 36, 30, 15, 0 | 0, 36, 29, 16, 0 | reproduced — largest deviation 8% |
| Fig. 2(b) VaR99, 2 assets | 0, 26, 24, 14, 0 | 0, 27, 24, 15, 0 | reproduced — largest deviation 9% |
| Fig. 2(a): fraction of the affine-invariant distance covered by the linear path at t = 0.25, 0.5, 0.75 (5 assets) | 0.52, 0.75, 0.89 | 0.52, 0.75, 0.90 | reproduced (2 assets: 0.48, 0.72, 0.88) |
| collinearity residual of the geodesic and linear paths on the hyperbolic line (random 2 x 2 pairs) | 1.0e-15 | 1.4e-14 | reproduced — below the paper's value |
| affine residual of geodesic arc length vs t (fractional, 5 x 5 random pairs) | 5.7e-15 | 4.6e-15 | reproduced — same order of magnitude (rounding-level residual) |
| affine residual of the linear-path arc length vs t, 5 assets (2 assets) | 0.25 (0.21) | 0.22 | partially reproduced — 15% above for 5 assets, 6% below for 2 assets; which case the paper reports is not stated |
| linear path stays positive definite; smallest eigenvalue along it, 5 x 5 | positive; 0.0122 (annualised covariance; 4.8e-5 daily) | positive; 0.003 | not reproduced — positive definiteness holds, but the value is 4 times the paper's; units not stated in the paper |

## Information geometry of SABR calibration (Table 5)

Tests that the Fisher-Rao metric of the density implied by a SABR smile and the smile-space (vega-weighted least-squares) metric share the same soft direction, that this direction lies almost entirely in the (beta, rho) plane, how the conditioning depends on maturity and on the strike set, how far beta can be moved at fixed smile deviation (Table 5), and the negativity of the Hagan density (Remark 7). Setup: theta_0 = (alpha, beta, nu, rho) = (0.25, 0.6, 0.5, -0.4), F = 1, T = 1, 13 log-spaced strikes with K/F in [0.6, 1.6], Hagan's formula including the O(T) correction, vega weights summing to one, Jacobians by complex step (checked against Richardson extrapolation). Cosines and shares are scanned over T in {0.1, 0.25, 0.5, 1, 1.5, 2} and condition numbers over T in {0.1, 0.25, 0.5, 1, 2, 3, 5}; the strike-set family for the condition scan has 5 to 13 strikes and K/F ranges from [0.9, 1.1] to [0.5, 2.0]; the Fisher metric uses a Breeden-Litzenberger density on 8000 points of K/F in [0.05, 8]. Table 5 walks along the soft direction ("soft") and profiles beta on a 0.005 grid up to 0.99 refitting the other parameters ("profile"), at smile deviations of 5, 10, 25 bp (RMS). Remark 7 uses T = 5 (nu^2 T = 1.25) with 4000 uniform strike points.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| Richardson vs complex-step Jacobian, max relative disagreement | 2.5e-11 | 2.2e-11 | reproduced — same order of magnitude |
| cosine between smile-space and Fisher soft directions over T | 0.9951 to 0.99999 | 0.9944 to 0.9998 | reproduced |
| condition number over the strike-set family, lower end | 3.0e4 (all sets); 5.9e4 (K/F lower end 0.55 to 0.7) | 5.3e4 | partially reproduced — the subset value is 11% above |
| condition number over the strike-set family, upper end | 1.7e11 (all sets); 1.8e10 (K/F lower end 0.55 to 0.7) | 1.5e8 | not reproduced — the largest values come from 5-strike sets at T = 0.1; the paper's family of sets is not given |
| condition number, 13-strike set K/F in [0.6, 1.6], T from 0.1 to 5 | 2.2e5 to 3.6e7 | 2.2e5 to 3.6e7 | reproduced |
| condition number at T = 0.1 (13 strikes) | 3.6e7 | 4e7 | reproduced — paper value given to one digit |
| condition number at T = 2 (13 strikes) | 2.7e5 | 3e5 | reproduced — paper value given to one digit (10% below) |
| (beta, rho) share of the soft direction, vega weights, T in [0.1, 2] | 0.969 to 0.975 | 0.963 to 0.975 | reproduced |
| (beta, rho) share, equal weights | 0.974 to 0.981 | 0.982 to 0.989 | reproduced — within 1% of the paper's range |
| soft eigenvector at T = 1 (alpha, beta, nu, rho) | (-0.006, -0.906, -0.158, 0.392) | (-0.006, -0.906, -0.158, 0.392) | reproduced |
| three-tenor joint metric: condition number (single tenor T = 1: 3.65e5), tenors 1, 2, 3 | 4.2e4 (other tenor sets: 6.6e4 to 2.0e5) | 3.6e4 | partially reproduced — 18% above for the best-matching tenor set |
| three-tenor joint metric: (beta, rho) share of the soft direction | 0.951 to 0.958 over four tenor sets | 0.966 to 0.973 | reproduced — about 1.2% below the paper's range |
| Table 5, soft walk, 5 bp: beta range | 0.416 to 0.773 | 0.416 to 0.773 | reproduced |
| Table 5, soft walk, 10 bp | 0.317 to 0.858 | 0.317 to 0.858 | reproduced |
| Table 5, soft walk, 25 bp (paper search limit beta = 0.883, deviation there 11.9 bp) | lower end 0.119; deviation at beta = 0.883: 11.88 bp; beta = 1 not reached within 25 bp (23.4 bp) | 0.119 to 0.883; 11.9 bp | reproduced |
| Table 5, profiling, 5 bp | 0.316 to 0.871 | 0.316 to 0.871 | reproduced |
| Table 5, profiling, 10 bp | 0.015 to 0.99 | 0.015 to 0.99 | reproduced |
| Table 5, profiling, 25 bp | 0 to 0.99 (grid limit 0.99) | 0 to 1 | reproduced |
| Remark 7: minimum of the density at nu^2 T = 1.25 | -1.141 | -1.14 | reproduced |
| Remark 7: negative points among 4000 | 761 on K/F in [0.02, 0.5695]; 106 on [0.02, 4] | 761 | partially reproduced — the count matches only because the upper end of the grid (not given in the paper) was set to reproduce it |

## Natural gradient vs Euclidean gradient vs Levenberg-Marquardt

Compares three optimisers on a noisy SABR smile, in two parametrisations (the native chart (alpha, beta, nu, rho) and a chart with log alpha, log nu, artanh rho), and tests reparametrisation invariance. Setup: true parameters (0.25, 0.6, 0.5, -0.4), F = 1, T = 1, 13 log-spaced strikes with K/F in [0.6, 1.6], Gaussian noise of 3 bp on the implied volatilities (seed 0), vega-weighted least squares with residuals in bp. All optimisers start from (0.2, 0.4, 0.4, -0.2). Gradient and natural-gradient descent stop when the relative loss decrease per iteration falls below 1e-6 (at most 20000 iterations); the natural-gradient step is -(G + lambda I)^-1 grad with fixed lambda = 1e-5 times the largest metric eigenvalue at the start (999 in loss units); Levenberg-Marquardt is the MINPACK implementation with tolerance 1e-8, iterations counted as Jacobian evaluations. The invariance test uses 200 random parameter points (log-normal sd 0.1 for alpha, nu, additive sd 0.1 for beta, rho) and compares the optimiser step directions in the two charts. The start point, stopping rule, damping, loss weighting and recovery-error metric are not specified in the paper. Three variants were tried to move the iteration counts towards the paper's (a tighter Levenberg-Marquardt tolerance, an equal-weights loss, a gradient-norm stopping rule); none did.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| iterations, Euclidean gradient (native chart / log chart) | 660 / 810 | 833 | partially reproduced — native chart 21% below, log chart 3% below |
| iterations, natural gradient (native / log chart) | 33 / 37 | 43 | partially reproduced — 23% and 14% below |
| iterations, Levenberg-Marquardt (native / log chart) | 5 / 6 | 2 | not reproduced — 2.5 to 3 times the paper's count |
| ordering of iteration counts (gradient >> natural gradient > LM) | holds | holds | reproduced |
| chart sensitivity of the iteration count, gradient (log chart / native chart) | 1.23 | 3.1 | not reproduced — gradient descent is nearly as slow in both charts |
| chart sensitivity, natural gradient and LM (log chart / native chart) | 1.12 and 1.2 | 2.95 | not reproduced — all optimisers are nearly insensitive to the chart |
| natural-gradient direction cosine between charts (200 points), deviation from 1 | 3e-16 | 1 (exact) | reproduced |
| natural-gradient step norm ratio deviation between charts | 4.4e-13 | 5.9e-13 | reproduced — at or below the paper's value |
| Euclidean gradient direction cosine between charts, mean | 0.9979 | 0.9957 | reproduced |
| Euclidean gradient direction cosine between charts, minimum | 0.958 | 0.930 | reproduced — 3% above the paper's minimum (a milder worst case) |
| recovery error, Euclidean gradient (L2 distance to true parameters) | 0.28 | 0.10 | not reproduced — 2.8 times the paper's value; the paper's error metric is not defined |
| recovery error, natural gradient | 0.016 | 0.10 | not reproduced — 6 times smaller; natural gradient and LM reach the same fit (0.0166 for LM) |
| recovery error, Levenberg-Marquardt | 0.017 | 0.04 | not reproduced — 2.4 times smaller than the paper's value |

## Curvature taxonomy of stochastic-volatility models (Table 6)

The symbolic curvature of the p-family (eq. 22) and of Heston was derived with sympy and checked against eighth-order finite differences on a 216-point grid; Heston curvature, CIR variance ranges (v0 = 0.04, kappa = 2, theta = 0.04, xi = 0.3), the shooting geodesic solver (unit speed, refinement stability, closed form at p = 1, comparison with the discretised-length minimiser) and a COS Heston pricer (checked against Gil-Pelaez and 200,000 Monte Carlo paths) were run at the settings of `src/config.py`. Table 6 compares the leading-order geometric Heston smile with the exact Heston smile at F = S0 = 100, r = 0, rho = -0.7 (the paper states neither rho nor S0 or r) for 1w, 1m and 3m; "20% OTM" is read as K = F(1 -/+ 0.2) (put/call). The paper's near-the-money strike ranges are 97.5-120 (1w), 95-110 (1m), 90-110 (3m). Errors are geometric minus exact implied vol in bp.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| Curvature K at v0 = 0.04, xi = 0.3 | -1.125 (symbolic -xi^2/(2v), rho-free, equal to the p = 0 family) | -1.125 | reproduced |
| Finite-difference check of eq. (22), max scaled error | 1.0e-10 | 2e-8 | reproduced |
| CIR 1-99% range of v at t = 1 | 0.00234 - 0.1384 | 0.0023 - 0.138 | reproduced |
| Curvature range over that variance range | -19.22 ... -0.325 | -19.57 ... -0.326 | reproduced |
| Curvature spread factor at t = 1 | 59.1 | 60 | reproduced |
| Weekly spread (IQR half-range of v / v0) | 0.137 (curvature analogue 0.142) | ~0.13 | reproduced |
| Shooting vs closed-form SABR distance at p = 1, max rel. error | 5.6e-15 | 2e-5 | reproduced |
| Unit-speed conservation of the shooting solver | 1.4e-13 | 1e-14 | not reproduced |
| Refinement stability of the solver | 1.2e-10 | 1e-9 | reproduced |
| Discretised vs shooting distance, near the money | 1.4e-7 | 0.2% | reproduced |
| Discretised vs shooting distance, deep OTM, max over rho in {-0.5,...,-0.99} | 26.4% (by rho: 0.4% at -0.9, 4.5% at -0.95, 9.7% at -0.97, 26.4% at -0.99) | 8.75% (rho not stated) | partially reproduced |
| COS vs Gil-Pelaez agreement | 11.3 significant digits (min over maturities) | 12 | reproduced |
| 1w near-the-money max abs error (K in 97.5-120) | 4.70 bp (at K = 97.5) | 4.1 | partially reproduced |
| 1w error at K = 100 | 4.10 bp | 4.1 | reproduced |
| 1w error at K = 95 | +5.29 bp | -10.6 | not reproduced |
| 1w 20% OTM, put / call | +8.3 / +2.5 bp | -212 | not reproduced |
| 1m near-the-money max abs error (K in 95-110) | 21.95 bp (at K = 95) | 16.7 | partially reproduced |
| 1m error at K = 100 | 16.68 bp | 16.7 | reproduced |
| 1m 20% OTM, put / call | +35.0 / +8.9 bp | -186 | not reproduced |
| 3m near-the-money max abs error (K in 90-110) | 73.28 bp (at K = 90) | 46.8 | not reproduced |
| 3m error at K = 100 | 42.71 bp | 46.8 | reproduced |
| 3m 20% OTM, put / call | +97.8 / +13.0 bp | -123 | not reproduced |
| Error growth exponent in T, ATM | 0.917 | 0.9-0.95 | reproduced |
| Error growth exponent in T, max over the near-the-money band | 0.931 | 0.9-0.95 | reproduced |

The near-the-money maxima over the stated strike ranges are 15%, 31% and 57% above the paper's numbers, while the errors at K = 100 equal them to within 9% for all three maturities. The 20% OTM cells have the opposite sign to the paper in every variant tried (see Deviations).

## Validation of the leading-order SABR asymptotics against Monte Carlo, conditional paths and the McKean heat kernel (Figure 4)

All checks use beta = 1 and run at the paper-scale path counts of `src/config.py` (4,000,000 paths; 200 time steps for the smile comparison, 100 for the conditioned paths). Fig. 4a/4b: alpha = 0.3, nu = 0.6, rho = -0.3; 4a at T = 0.5 on 25 strikes with |log(K/F)| <= 0.6; 4b for T = 1w, 1m, 3m, 6m, 1y, 2y, mean absolute implied-vol error against Monte Carlo on a strike window |log(K/F)| <= min(0.5, 3 alpha sqrt(T)) (window not specified in the paper; 21-25 strikes). Fig. 4c: alpha = 0.3, nu = 0.8, rho = -0.4, conditioning on terminal log-move 0.5; RMS deviation of the conditional mean path from the geodesic. Fig. 4d: Varadhan heat-kernel form with and without the volume factor sqrt(d/sinh d) against the exact McKean kernel on H^2, tau in [1e-3, 0.5], d in {0, 0.5, 1, 2, 5}. The rho = 0 path functional is tested on four (T, move, sigma_T) cases.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| beta = 1 identity (geometric vs leading-order Hagan), max difference | 6.7e-12 bp | 1.2e-11 bp | reproduced |
| Fig. 4a smile at log-moneyness 0: geodesic / Hagan / Monte Carlo | 30.00% / 30.19% / 30.16% | 30.1 / 30.3 / 30.2% | reproduced |
| Fig. 4a smile at log-moneyness -0.6: geodesic / Hagan / Monte Carlo | 38.93% / 39.17% / 38.84% | 38.6 / 39.2 / 38.8% | reproduced |
| Fig. 4a mean |geodesic - MC| | 12.2 bp | 24 | partially reproduced |
| Fig. 4a mean |Hagan - MC| | 9.8 bp | 34 | not reproduced |
| Fig. 4a max |geodesic - MC| | 19.5 bp | 24 | partially reproduced |
| Fig. 4a max |Hagan - MC| | 32.6 bp | 34 | reproduced |
| Fig. 4b geodesic error, 1w | 0.68 bp | 2.2 | not reproduced |
| Fig. 4b geodesic error, 1m | 2.62 bp | 3.4 | partially reproduced |
| Fig. 4b geodesic error, 3m | 6.70 bp | 6.7 | reproduced |
| Fig. 4b geodesic error, 6m | 12.5 bp | 11.2 | partially reproduced |
| Fig. 4b geodesic error, 1y | 20.1 bp | 20 | reproduced |
| Fig. 4b geodesic error, 2y | 26.5 bp | 32.8 | partially reproduced |
| Fig. 4b full-Hagan error, 1w | 0.10 bp | 2.0 | not reproduced |
| Fig. 4b full-Hagan error, 1m | 0.96 bp | 3.0 | not reproduced |
| Fig. 4b full-Hagan error, 3m | 4.10 bp | 5.2 | partially reproduced |
| Fig. 4b full-Hagan error, 6m | 8.13 bp | 9.0 | reproduced |
| Fig. 4b full-Hagan error, 1y | 22.8 bp | 20 | partially reproduced |
| Fig. 4b full-Hagan error, 2y | 76.3 bp | 60.8 | partially reproduced |
| Fig. 4b Monte Carlo standard error (mean over strikes, by maturity) | 0.15 - 0.51 bp | noise floor 1.9 - 2.5 bp | not reproduced |
| Fig. 4b log-log slope of geodesic error vs maturity | 0.79 - 0.82 (capped windows), 0.77-0.94 over all window choices | 0.73 - 0.88 | reproduced |
| Fig. 4c RMS to geodesic, T = 1 | 0.279 (16.9% of geodesic length) | 0.276 (16.8%) | reproduced |
| Fig. 4c RMS to geodesic, T = 1/4 | 0.0730 (4.4%) | 0.074 (4.5%) | reproduced |
| Fig. 4c RMS to geodesic, T = 1/12 | 0.0228 (1.4%) | 0.028 (1.7%) | partially reproduced |
| Fig. 4d relative error with volume factor, d <= 2: minimum | 1.6e-4 | 8e-5 | not reproduced |
| Fig. 4d relative error with volume factor, d <= 2: maximum | 8.6e-2 | 3e-2 | not reproduced |
| Fig. 4d error without volume factor at d = 2, tau in [1e-2, 0.5] | 0.349 - 0.457 | 0.32 - 0.36 | partially reproduced |
| Fig. 4d estimator / exact kernel at d = 5 without the factor (1 + relative error) | 3.85 - 4.14 | about 4 ("fourfold") | reproduced |
| rho = 0 functional E[exp(-V_T/8) given endpoints] vs Jensen-gap (cumulant) estimate, relative difference | 1.4e-11 - 6.1e-8 (4 cases) | agreement to three significant figures | reproduced |

Fig. 4c at T = 1/12 is noisy: the effective sample size of the conditioned average is about 84,000 of 4,000,000 paths (1.27 million at T = 1/4, 3.13 million at T = 1). For Fig. 4d the small-tau coefficient of the with-factor error, error/tau at d = 0, is 0.1667, which equals the analytic -R/6 for H^2 (R = -2); the larger values compared with the paper's range at d <= 2 are unresolved (cause not identified). The d = 0 with-factor error grows linearly in tau (log-log slope 1.005), the McKean kernel integrates to 1 to 2e-16 and satisfies the heat equation to 3e-7.

## SABR calibration to market FX smiles and beta identifiability profiling (Table 7)

Two parts. (i) Method checks on synthetic inputs: strike-delta round trips, five-point smile construction and beta = 1 recovery, and the beta profile (11 beta values, 13-strike synthetic smile) with tolerances 29, 10, 5 and 2 bp. (ii) Market part: the paper's OTC FX quotes (6 pairs, 1M/3M/1Y, bid and ask, 2012-2026) are not available to this replication, and neither the data loader nor its vendor (Massive) provides OTC FX vol quotes. Smiles (ATM, 25- and 10-delta risk reversal and butterfly) were therefore reconstructed from option bars of the FX ETFs FXE, FXY, FXB, FXA, FXF, FXC (EURUSD, USDJPY, GBPUSD, AUDUSD, USDCHF, USDCAD). The bid-ask tolerance is replaced by a per-smile noise proxy `tol_proxy` = max(RMS of the smile-fit residuals, vol equivalent of half a 0.05 price tick at the money). Coverage is sparse: EURUSD dominates (1M: 821 daily smiles), USDJPY has 124 at 1M, GBPUSD 73, USDCAD and USDCHF 2 each at 1M, AUDUSD none; tenors are 1M/3M/6M/1Y (1Y very sparse: 18 EURUSD smiles; 6M is an addition). The beta = 1 fit uses one smile per week (742 smiles instead of 13,026) and the profile one per month (354 smiles instead of 3,110).

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| Synthetic profile, share of beta grid within 29 / 10 / 5 / 2 bp | 1.00 / 0.82 / 0.45 / 0.09 | 1.00 / 0.82 / 0.45 / 0.09 | reproduced |
| beta = 1 fit, median RMS (ETF sample) | 3.88 bp | 2.1 | not reproduced |
| beta = 1 fit, share of smiles inside tolerance | 0.988 (tol_proxy) | 0.999 | reproduced |
| Median per-smile tolerance | 37.3 bp (tol_proxy) | 29 | partially reproduced |
| Profile: share of smiles with all betas inside bid-ask-type tolerance | 0.977 (tol_proxy) | 0.999 | reproduced |
| Profile: share inside 10 bp | 0.732 | 0.987 | partially reproduced |
| Profile: share inside 5 bp | 0.506 | 0.906 | partially reproduced |
| Profile: share inside 2 bp | 0.223 | 0.441 | partially reproduced |
| Median rho at beta = 0 | -0.136 | -0.133 | reproduced |
| Median rho at beta = 1 | -0.214 | -0.216 | reproduced |
| Median nu^2 T, 1M | 0.319 | 0.25 | partially reproduced |
| Median nu^2 T, 3M | 0.338 | 0.33 | reproduced |
| Median nu^2 T, 1Y (18 smiles) | 0.420 | 0.48 | partially reproduced |
| 99th percentile of nu^2 T by tenor (1M / 3M / 1Y) | 0.826 / 0.780 / 0.672 | 0.59 - 0.82 | reproduced |
| Share of fits with nu^2 T > 1.25 | 0 of 742 | 0.0004 (about 5 of 13,026) | reproduced |

The strike-delta round trip (200 random cases) closes to 8.9e-16 in delta and the five-point construction recovers the SABR parameters to 1.1e-14; the paper gives no numbers for these identities. The 0.0004 share corresponds to under one expected smile at this sample size, so the comparison cannot discriminate. The tolerance rows depend on `tol_proxy`, which measures noise of the reconstructed smiles, not an OTC bid-ask spread; with the 29 bp fixed tolerance the profile share is 0.879 (all betas) and the fit share 0.919.

## Which curvature does the market choose? (Table 8)

Smiles of the vol-elasticity family d sigma = nu sigma^p dW (beta = 1) were fitted for p in {0, 0.5, 1, 1.5, 2} (parameters sigma0, nu_eff = nu sigma0^(p-1), rho; multistart least squares; closed form at p = 1 verified to 5e-15) to the five quotes of reconstructed FX-ETF smiles (not the OTC quotes): 1M tenor, EURUSD (188 smiles), USDJPY (30), GBPUSD (19), one smile per week, June 2014 - December 2026, 237 smiles in total instead of 515 and 3 pairs instead of 6. Tolerance is `tol_proxy`.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| Median RMS, p = 0 | 5.91 bp | 1.29 | not reproduced |
| Median RMS, p = 0.5 | 5.21 bp | 1.40 | not reproduced |
| Median RMS, p = 1 | 4.13 bp | 1.99 | not reproduced |
| Median RMS, p = 1.5 | 4.13 bp | 2.84 | partially reproduced |
| Median RMS, p = 2 | 4.76 bp | 3.71 | partially reproduced |
| Ordering of median RMS (p = 0 best, monotone increasing in p) | best p = 1.5 (4.13), then p = 1 (4.13), p = 2, 0.5, 0 | p = 0 best, monotone | not reproduced |
| Share of smiles where p is best, p = 0 | 0.316 | 0.563 | partially reproduced |
| Share best, p = 0.5 | 0.076 | 0.285 | not reproduced |
| Share best, p = 1 | 0.122 | 0.113 | reproduced |
| Share best, p = 1.5 | 0.165 | 0.031 | not reproduced |
| Share best, p = 2 | 0.321 | 0.008 | not reproduced |
| RMS quartiles, p = 0 (Q1 / median / Q3) | 3.04 / 5.91 / 9.01 bp | 0.8 / 1.3 / 1.8 | not reproduced |
| RMS quartiles, p = 2 | 2.14 / 4.76 / 9.36 bp | 2.4 / 3.7 / 5.2 | partially reproduced |
| Wilcoxon p0 vs p1 (p-value; direction) | 4.8e-9; p = 1 has the lower RMS | 1.6e-21; p = 0 has the lower RMS | not reproduced |
| Wilcoxon p1 vs p2 | 0.011; p = 1 lower | 9e-84; p = 1 lower | partially reproduced |
| Wilcoxon p0 vs p0.5 | 3.2e-12 (p = 0.5 lower) | 0.41 (indistinguishable) | not reproduced |
| Pairs whose best p is 0 | 0 of 3 (EURUSD p = 1, GBPUSD 1.5, USDJPY 1.5) | 5 of 6 | not reproduced |
| Smiles with all five p inside tolerance | 0.996 (tol_proxy) | 0.998 | reproduced |
| Median tolerance | 37.3 bp (tol_proxy) | 29 | partially reproduced |
| All five p within 1 bp of the best | 0.169 | 0.126 | partially reproduced |
| All five p within 0.5 bp of the best | 0.080 | 0.037 | not reproduced |

On the lower-noise half of the sample (119 smiles, median tolerance 26.5 bp) p = 1 is best and p = 0 worst: median RMS 4.04 (p = 0), 3.19, 3.08 (p = 1), 3.23, 3.61 bp.

## Heston vs Bates joint calibration to multi-tenor FX smiles (Table 9)

Heston (v0, kappa, theta, xi, rho) and Bates (adding lambda, mu_J, delta_J, calibrated from the Heston solution) were fitted jointly across tenors with a COS pricer (256 terms, validated against Gil-Pelaez; forward measure, zero rates) to reconstructed FX-ETF smiles. Instead of 1025 monthly pair-days with 1M/3M/1Y quotes, the main set has 223 pair-days with 1M+3M quotes (92% EURUSD: 205 EURUSD, 10 USDJPY, 8 GBPUSD; 10 quotes each) and an extra set has 46 pair-days with 1M+3M+6M quotes (15 quotes); no 1Y results are available. Tolerance is the per-smile `tol_proxy` for every quote (median 29.7 bp in the main set). Tenor-level RMS is the RMS over the five quotes of one tenor (median over pair-days, pooled tenors: median over all pair-day and tenor values); the profile in kappa uses a 12-point log grid on [0.1, 12] over all 223 pair-days; paper profiled 343.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| Heston median RMS, 1M (main set) | 15.5 bp | 11.9 | partially reproduced |
| Heston median RMS, 3M | 12.0 bp | 11.1 | reproduced |
| Heston median RMS, pooled tenors | 13.6 bp | 11.2 | partially reproduced |
| Bates median RMS, 1M | 5.46 bp | 6.1 | partially reproduced |
| Bates median RMS, 3M | 4.70 bp | 7.7 | partially reproduced |
| Bates median RMS, pooled tenors | 5.22 bp | 6.5 | partially reproduced |
| Bates / Heston pooled RMS ratio (Bates improves on Heston) | 0.38 | 0.58 | partially reproduced |
| Heston, share of pair-days with all quotes inside tolerance | 0.547 | 0.53 | reproduced |
| Bates, share inside tolerance | 0.906 | 0.74 | partially reproduced |
| Heston median Feller ratio | 0.507 | 0.47 | reproduced |
| Heston share violating Feller | 0.897 | 1.00 | partially reproduced |
| Softest direction, kappa share (median) | 0.772 | 0.82 | reproduced |
| Softest direction, xi share | 0.079 | 0.11 | partially reproduced |
| Softest direction, theta share | 0.055 | 0.05 | reproduced |
| Bates, share with lambda or delta_J on a bound | 0.596 | 0.34 | not reproduced |
| Bates median jump-variance share | 0.256 | 0.21 | partially reproduced |
| kappa profile: share of grid points with all quotes inside tolerance (mean over pair-days) | 0.362 (tol_proxy) | 0.83 | not reproduced |
| kappa profile, same, inside 10 bp | 0.022 | 0.39 | not reproduced |
| Spearman of curvature spread with RMS, pooled | 0.233 | 0.37 | partially reproduced |
| Spearman of K(v0) with 1M RMS | +0.238 | -0.04 | not reproduced |
| Extra set (1M+3M+6M, 46 pair-days): Heston pooled median RMS | 22.4 bp | 11.2 | not reproduced |
| Extra set: Bates pooled median RMS | 16.8 bp | 6.5 | not reproduced |
| Extra set: Heston share inside tolerance | 0.217 | 0.53 | not reproduced |
| Extra set: Bates share inside tolerance | 0.522 | 0.74 | partially reproduced |

The kappa-profile share counted instead on the RMS over quotes (not on every quote) is 0.82 (tol_proxy) and 0.12 (10 bp); which definition the paper's 0.83/0.39 uses is not stated. Pair-day-level median RMS is 14.1 (Heston) and 5.6 bp (Bates). In the 1M+3M set, 37% of Heston fits have kappa on a bound and 61% of Bates fits have a jump parameter on a bound. The Bates ridge check (delta_J fixed on a grid) has 45 pair-days with at least three near-optimal grid points (window 1 bp); no paper figure is encoded for it. Pricer validation against Gil-Pelaez: relative price error up to 3.4e-5 (production COS) and 2.9e-11 (reference COS) on five test cases.

## Maturity structure of the skew: power law vs lambda-SABR

On each day and tenor a beta = 1 SABR is fitted to the five quotes; the skew is S_T = rho_T nu_T / 2. On days on which the skews at the three maturities have the same sign, S(T) = c T^(-gamma) and S(T) = a h(lambda T) (lambda-SABR; lambda in [1e-3, 1e3] per year, 61-point log grid, log a profiled out; lambda sits at a bound of this range on 23% of days) are each fitted in log|S| (one free parameter beyond the scale), and compared by the RMS of the log|S| residuals. The data are the reconstructed FX-ETF smiles (1,527 loaded); the main run uses days with aligned 1M/3M/6M quotes (46 days, of which 43 have same-sign skews and 38 of these are EURUSD; the paper uses 1M/3M/1Y on 1,025 days); a 1M/3M/1Y run exists on only 4 days. Synthetic days generated from each family recover their own parameters (gamma to 1e-15, lambda to 1.5e-8) and are assigned to the correct family in 100% of cases.

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| Aligned days with same-sign skews | 43 of 46 (93.5%) | 950 of 1025 (92.7%) | reproduced |
| Median RMS of the beta = 1 fit, 1M | 4.07 bp | 1.9 | not reproduced |
| Median RMS, 3M | 4.52 bp | 2.2 | not reproduced |
| Median RMS, 6M (paper: 1Y) | 5.01 bp | 2.4 (1Y) | not reproduced |
| Share of days on which the power law fits better | 0.581 | 0.68 | partially reproduced |
| Median log RMSE, power law | 0.083 | 0.031 | not reproduced |
| Median log RMSE, lambda-SABR | 0.094 | 0.066 | partially reproduced |
| Wilcoxon test power vs lambda-SABR | p = 0.13 (n = 43) | p = 2e-45 | not reproduced |
| Pooled median gamma | 0.197 (quartiles 0.022 / 0.197 / 0.393) | 0.27 (0.15 / 0.27 / 0.39) | partially reproduced |
| EURUSD power-law win share | 0.553 (38 days) | 0.68 | partially reproduced |
| EURUSD median gamma | 0.167 | 0.22 | partially reproduced |

USDJPY (3 days), GBPUSD (2 days) and the other three pairs (no aligned days) are too few for a per-pair comparison. The power law has the lower median RMSE, as in the paper, but the difference is not significant on 43 days. The 1M/3M/1Y run on 4 days gives a win share of 0.5 and median gamma 0.34.

## Covariance averaging out of sample (Table 10)

Ten ETFs (SPY, TLT, IEF, GLD, EFA, EEM, LQD, HYG, VNQ, DBC), dividend-adjusted daily closes from 2007-06-04 to 2026-12-04 (4,909 closes per fund through the data loader), log returns. At each month-end the past n*w returns form n non-overlapping windows of w days (sample covariance with ddof = 1, windows demeaned); the n covariances are averaged by six schemes (Euclid, Bures-Wasserstein, log-Euclid, Karcher, Karcher with the Wishart log-shift correction exp(-b), Ledoit-Wolf constant-correlation shrinkage of the pooled sample); the minimum-variance portfolio of each average has reported risk sqrt(w'S w) and realised risk equal to the root mean square of its daily returns over the next h days. Under-report is exp(mean log(realised/reported)) - 1 in %, positive when reported risk is below realised. Configurations w x n (h): 21x12 (21), 21x36 (63), 63x4 (63), 63x12 (63), 63x24 (63). Bootstrap: 4,000 moving-block resamples (block of 6 rebalancing dates); the Gaussian control uses 20 replications with the full-sample covariance held constant; an 8-fund robustness set (without HYG and DBC, from 2005-01-03) is also run. Sources: all series come from Massive except GLD and DBC, which the loader took from Yahoo Finance because it had more bars than Massive (GLD: Yahoo 4,909 bars vs Massive 4,664 for the 10-fund request; DBC: Yahoo 4,909 vs Massive 2,140, start moved to 2018-06-01 on Massive); for the 8-fund request GLD is from Yahoo (5,516 vs 4,664 bars).

| Metric | Measured | Paper | Verdict |
|---|---|---|---|
| 21x12 Euclid under-report | -0.16% (bootstrap interval -9.0 ... 8.1) | -0.6 | reproduced |
| 21x12 Bures-Wasserstein | 32.7% | 32.2 | reproduced |
| 21x12 log-Euclid | 44.7% | 43.1 | reproduced |
| 21x12 Karcher | 33.8% | 32.1 | reproduced |
| 21x12 Karcher, corrected | 12.8% | 11.4 | partially reproduced |
| 21x12 Ledoit-Wolf | -10.6% | -9.5 | partially reproduced |
| Range over configurations, log-Euclid | 13.6 - 44.8% | 12.8 - 43.1 | reproduced |
| Range, Karcher | 10.4 - 33.8% | 9.9 - 32.1 | reproduced |
| Range, Bures-Wasserstein | 6.6 - 32.7% | 6.4 - 32.2 | reproduced |
| Range, Ledoit-Wolf | -15.2 ... -4.3% | -14.5 ... -3.9 | reproduced |
| Ledoit-Wolf realised vol above Euclid | -0.15 ... +2.10% (negative for 21x36 and 63x12) | 0.3 - 2.3% | partially reproduced |
| Karcher under-report with interval, 21x12 | 33.8 (20.3 ... 48.0) | 32 (20 ... 45) | reproduced |
| Karcher, 21x36 | 32.6 (16.5 ... 54.5) | 31 (16 ... 51) | reproduced |
| Karcher, 63x4 | 19.2 (5.4 ... 32.1) | 18 (6 ... 30) | reproduced |
| Karcher, 63x12 | 10.4 (-2.5 ... 27.1) | 10 (-2 ... 27) | reproduced |
| Karcher, 63x24 | 16.3 (-1.2 ... 41.3) | 17 (0 ... 38) | reproduced |
| Gaussian control, Karcher, 21x12 | 19.8% | 19.9 | reproduced |
| Control, 21x36 | 18.9% | 19.7 | reproduced |
| Control, 63x4 | 7.1% | 7.0 | reproduced |
| Control, 63x12 | 5.0% | 5.2 | reproduced |
| Control, Bures-Wasserstein, 21-day windows (21x12 / 21x36) | 26.7 / 26.0% | 26.0 | reproduced |
| Observed minus control (Karcher), 21x12 | 14.0 | 12.2 | partially reproduced |
| Observed minus control, 21x36 | 13.7 | 11.3 | partially reproduced |
| Observed minus control, 63x4 | 12.1 | 10.7 | partially reproduced |
| Observed minus control, 63x12 | 5.4 | 4.7 | partially reproduced |
| Karcher corrected residual, 21x12 / 21x36 / 63x4 / 63x12 | 12.8 / 11.8 / 13.7 / 5.3 | 11.4 / 10.4 / 12.3 / 4.8 | partially reproduced |
| Wishart log-shift b, simulated / analytic (dof 20, p = 10) | -0.3412 / -0.3410 | -0.3410 / -0.3411 | reproduced |

The bootstrap interval of the Euclid under-report contains zero in every configuration (it ranges from -9.0% to +6.4%); the Ledoit-Wolf realised-vol excess is positive in three of five configurations. The 8-fund robustness set gives Karcher 13.6-32.3%, Bures-Wasserstein 7.8-29.2%, log-Euclid 16.7-41.9%, Euclid -9.7 ... +6.5%, Ledoit-Wolf -13.8 ... -4.9%; Karcher bootstrap intervals exclude zero in four of five configurations on this set (all but 63x24); on the 10-fund set they exclude zero at 21x12, 21x36 and 63x4. No paper numbers are encoded for the 8-fund set. The sample has 4,908 daily returns against 4,907 in the paper.

## Deviations from the paper

### Experiments 1-7

- Exp 1: the paper does not say whether the eta grid of the precision table is linear or logarithmic, nor the number of points; both were run (400 points, eta in [0.01, 10], x_K = 0.5, rho = -0.4, nu = 1). A second vol-of-vol, nu = 0.35, was also run (std 6.8e-16 linear, 4.6e-15 logarithmic; range 1.3e-14 and 4.4e-14) and has no paper reference. The random points of the Lemma 1 check use a seed of our choice (max error 2.0e-14).
- Exp 2: forward F = 100, alpha = 0.25, beta = 0.6, nu in {0.35, 0.5}, rho grid {-0.7, ..., 0.7}, 46 log-spaced strikes in [60, 150] and the 801 x 39 grid sizes are assumptions. The Remark 4 error budget is a sensitivity table over beta, alpha (0.25 and 5, the latter giving about 20% at-the-money volatility at beta = 0.3), nu, and three strike ranges; the paper's configuration for 118 bp / 86 bp is unknown, so the closest entry is the widest range.
- Exp 3: log-spaced strikes (46 in [60, 150]); nu = 0.35 and rho = -0.4 for the beta = 1 rows; the converse minimisation is a sup-norm over strikes in the nu-scaled distance with 12 random Nelder-Mead restarts (starting log A in [-1, 1], C in [-3, 3]), which may differ from the paper's residual definition (0.926 vs 1.14). Discrepancies in bp are computed from the log(F/K) mismatch and cross-checked directly.
- Exp 4: random SPD(2) matrices have log-uniform eigenvalues in [0.1, 10] and Haar-random rotations (wider range [0.01, 100]: max abs error 1.1e-10, relative 1.1e-11). The regime volatilities, regime sequence and window stride of Table 3 are not given; they were fitted to Table 3 and the determinant swelling (calm volatility 13.5%, crisis/calm ratio 2.64, dispersion -0.117 with the first asset most volatile, windows of 63 days at stride 21, 20 windows, crisis from day 13 for 219 days). With other plausible choices the geodesic-mean error changes between 6% and 30% (2 assets) and 8% to 39% (5 assets), and the swelling between 1.2 and 1.7 (2 assets), so Table 3 and the swelling are matched by construction, not independently confirmed. "Realised" risk uses the population mixture covariance of the whole sequence, with no sampling noise; the Euclidean-mean error is therefore a small deterministic bias (about -1.5%) instead of a sampled value near zero.
- Exp 5: crisis/calm volatility ratio 2.25, dispersion 0.2 (volatility of asset i scaled by linspace(0.8, 1.2, 5)[i], equal in both regimes) and calm volatility 15% were chosen to match Table 4 and Fig. 2(b), which are therefore matched by construction. Sensitivity: determinant distortion ranges from 47% to 135% (2 assets) and 79% to 280% (5 assets) for ratios 2 to 3. VaR99 uses the Gaussian quantile 2.326 with unit notional (the convention is not stated). Random SPD pairs for the collinearity and constant-speed checks have log-uniform eigenvalues in [0.1, 10].
- Exp 6: Hagan's formula with the O(T) correction; vega weights at the smile of the evaluation point; the strike-set family for the condition scan (5, 7, 9, 11, 13 strikes; K/F ranges [0.9, 1.1], [0.8, 1.25], [0.7, 1.4], [0.6, 1.6], [0.55, 1.8], [0.5, 2.0]) is our own enumeration, as are the tenor sets of the three-tenor metric ((0.25, 1, 2), (1/12, 0.25, 1), (0.5, 1, 2), (1, 2, 3) years), the Fisher grid (8000 points on [0.05, 8]), the beta profiling step 0.005 and the grid of T. For Remark 7 the grid is [0.02, K_hi] with 4000 uniform points and K_hi = 0.5695, found by matching 761 negative points; on K/F in [0.02, 4] 106 points are negative. The minimum density -1.141 does not depend on the grid.
- Exp 7: start point (0.2, 0.4, 0.4, -0.2), relative-loss-decrease tolerance 1e-6, damping 1e-5 times the largest metric eigenvalue, vega-weighted loss, noise seed 0, L2 recovery error and iteration counting for Levenberg-Marquardt (Jacobian evaluations) are all interpretations. The counts are sensitive to them: with tolerance 1e-8 gradient descent needs 9613 (native) and 12288 (log chart) iterations; natural gradient needs 10, 43 or 335 (native) for damping 1e-6, 1e-5, 1e-4 at tolerance 1e-8, and 8, 33 or 247 at tolerance 1e-6; starting at the true parameters gradient descent needs 759 iterations, natural gradient 20 (damping 1e-5), LM 3. Three hypotheses (Levenberg-Marquardt tolerance, equal-weights loss, gradient-norm stopping) did not move the counts towards the paper's.

### Experiments 8-14

- Exp 8 (Table 6): the paper states neither the Heston correlation nor S0 and r; the run uses F = S0 = 100, r = 0, rho = -0.7. "20% OTM" is read as K = F(1 -/+ 0.2); the log-moneyness reading (|log(K/F)| = 0.2) differs by 0.3-4.2 bp for puts and by 1.6-4.8 bp for calls at rho = -0.7 and is saved in `results/exp8_table6_sensitivity.csv`. The strike grid has 13 strikes from 80 to 120 plus the two log-moneyness points; the maturities used for the exponent fit (1w, 2w, 1m, 2m, 3m, K = 97.5-105) are not specified in the paper. The discretised-length comparison uses 100 x-grid intervals and the strong-negative correlation range rho = -0.5 ... -0.99 (value unspecified).
- Exp 8 (Table 6) debugging: no defect was found in the exact (COS) price, the geometric smile or the solver (checks above). The hypotheses tested were a scan of rho from -0.99 to +0.6, the sign/strike convention and a nonzero rate; none reproduces the negative 20% OTM cells. At rho = -0.9 the 1w call 20% OTM cell is -190 bp (paper -212) but then the 1w near-the-money maximum is 190 bp rather than 4.1; at rho <= -0.99 the reduced solver returns NaN for K = 120.
- Exp 9: the path count, number of steps, strike windows and the seed are not given in the paper; 4,000,000 paths are used. The Fig. 4b strike window (|log(K/F)| <= min(0.5, 3 alpha sqrt(T))) is a choice made to approximate the quoted errors; alternatives (fixed windows 0.3-0.6, windows of 1-3 standard deviations) are saved in `results/exp9_fig4b.csv`; over them the geodesic error spans 0.68-0.69 bp (1w), 2.6-3.0 (1m), 6.7-8.4 (3m), 12.0-14.9 (6m), 20.0-21.8 (1y) and 20.7-67.7 (2y), so the 2y comparison depends strongly on the window. In Fig. 4c the conditional mean path is compared with the geodesic ending at the conditioning volatility sigma_star; the variant ending at the conditional-mean volatility gives 0.066 / 0.018 / 0.0053 and is saved in `results/exp9_fig4c.csv`.
- Exp 10-13 (data): the paper's OTC FX vendor quotes are replaced by smiles reconstructed from FX-ETF options (Massive daily option bars; FXE, FXY, FXB, FXA, FXF, FXC), because the data loader and Massive provide no OTC FX vol quotes. Fit residuals differ from the paper's in both directions (beta = 1 fit median RMS 3.9 bp vs 2.1 bp; Bates 1M+3M pooled RMS 5.2 vs 6.5 bp). Quotes are in 5-point form with forward from the ETF forward ratio and FX spot; rates are taken as zero in exp 12.
- Exp 10-13 (tolerance): bid-ask tolerances are unavailable; the noise proxy tol_proxy (median 37 bp in exp 10 and 11, 29.7 bp in exp 12 main set) replaces them. Shares "inside tolerance" are therefore not comparable to the paper's and a fixed 29 bp sensitivity is reported where available.
- Exp 10-13 (sample): coverage is dominated by EURUSD; AUDUSD has no smile, USDCAD and USDCHF a handful. Sample sizes: exp 10 fit 742 (paper 13,026) and profile 354 (3,110); exp 11 237 smiles of 3 pairs (515, 6 pairs); exp 12 223 pair-days with 1M+3M (92% EURUSD; paper 1,025 with 1M/3M/1Y) and 46 with 1M+3M+6M; exp 13 46 aligned 1M/3M/6M days (paper 1,025 with 1M/3M/1Y; the 1M/3M/1Y alignment gives 4 days). 6M tenors are an addition to the paper's 1M/3M/1Y; 1Y is sparse and no 1Y Table 9 numbers exist.
- Exp 11: smiles use one per week at 1M for EURUSD, USDJPY, GBPUSD from 2014-06; fit bounds, starts and the multistart grid for (nu_eff, rho) are not specified in the paper.
- Exp 12: COS truncation, parameter bounds, number of Heston starts, bound tolerance (0.5% of the range) and the kappa and ridge grids are not specified in the paper; kappa profile over all 223 pair-days (paper 343), ridge profile on 100 pair-days (45 with at least three near-optimal points).
- Exp 13: day count follows the loader's constant tenor year fractions; metric is the RMS of log|S| over the three maturities; lambda bounds and grid not specified in the paper.
- Exp 14: data come through the data loader (dividend-adjusted closes). Sources that differ from the rest (Massive): GLD and DBC were taken from Yahoo Finance in the 10-fund set (DBC history on Massive starts in 2018), and GLD in the 8-fund set. Rebalancing on the last trading day of each month, ddof = 1, per-window demeaning, realised risk as root mean square of the daily portfolio returns and the number of Gaussian-control replications (20) are not specified in the paper. The sample has 4,908 returns vs 4,907 in the paper.

## Not reproduced

### Experiments 1-7

- Exp 7, chart sensitivity of iteration counts: the paper reports that Euclidean gradient needs 3.1 times more iterations in one chart than in the other, and natural gradient and Levenberg-Marquardt 2.95 times; here the ratios are 1.23 (gradient), 1.12 (natural gradient) and 1.2 (Levenberg-Marquardt). The invariance of natural gradient is reproduced exactly (cosine 1 to 3e-16, step-norm ratio deviation 4.4e-13) and the plain gradient is only mildly chart-dependent (mean cosine 0.998, minimum 0.958), so with the chart pair used here the iteration counts do not diverge. The paper does not say which second chart it used.
- Exp 7, Levenberg-Marquardt iteration count (5 or 6 against 2): the count follows the stopping rule and the start point, neither specified in the paper; a tighter tolerance, equal weights and a gradient-norm stopping rule did not give 2.
- Exp 7, recovery errors: the paper reports 0.10 (gradient), 0.10 (natural gradient) and 0.04 (LM); here gradient descent gives 0.28 (stopped on the relative-loss tolerance, loss 13.0 against 2.09 at the optimum), natural gradient 0.016 and LM 0.017, i.e. natural gradient matches LM rather than the gradient. The paper does not define the error metric, so L2 distance to the true parameters was used.
- Exp 5, smallest eigenvalue along the linear path (0.003 in the paper): 0.0122 here (annualised covariances; 4.8e-5 daily). Positive definiteness of the linear path holds. The paper's units and normalisation are not stated.
- Exp 4, 5-asset Euclidean-mean risk error: -1.5% here against +0.1% in the paper (opposite sign, both within 1.5 points of zero); the claim that the Euclidean mean is nearly unbiased while the Karcher mean under-reports by about 36% holds.
- Exp 6, upper end of the condition-number range over strike sets: up to 1.7e11 here (1.8e10 on the sets with K/F lower end 0.55 to 0.7) against 1.5e8; the largest values are narrow 5-strike sets at T = 0.1. The paper does not enumerate its strike sets; the 13-strike set range (2.2e5 to 3.6e7) is reproduced.
- Exp 2, Remark 4 split of the 118 bp discrepancy (86 bp from truncated u in z) is only partly reproduced: the Hagan-versus-geodesic discrepancy reaches 123 bp only for the widest strike range, and all of it comes from the z-substitution, while truncating u inside z contributes at most 0.02 bp. The paper's configuration is not given.

### Experiments 8-14

- Exp 8, Table 6 20% OTM cells and the 1w K = 95 cell: measured errors are positive (puts +8.3/+35.0/+97.8 bp, calls +2.5/+8.9/+13.0 bp at 1w/1m/3m) where the paper gives large negative values (-212/-186/-123 bp; -10.6 at K = 95, 1w). The scan over rho, sign and strike convention and a nonzero rate did not reproduce them; cause not identified. Near-the-money maxima over the paper's ranges are 4.7/22.0/73.3 bp vs 4.1/16.7/46.8 (the 3m maximum is 57% too high); the errors at K = 100 (4.10/16.68/42.71) match the paper's numbers. The exponent of error growth in T (0.917-0.931 vs 0.9-0.95) is reproduced.
- Exp 8, unit-speed conservation of the shooting solver is 1.4e-13 vs the paper's 1e-14 (both at machine-precision scale; cause not identified); the deep OTM error of the discretised minimiser depends strongly on rho (0.4% at -0.9 to 26.4% at -0.99) and brackets the paper's 8.75%, whose rho is not stated.
- Exp 9, Fig. 4a/4b small-maturity errors: the geodesic and Hagan errors at 1w (0.68 and 0.10 bp) and the Hagan error at 1m (0.96 bp) are well below the paper's 2.2/2.0/3.0 bp, whose Monte Carlo noise floor of 1.9-2.5 bp is higher than the 0.15-0.51 bp standard error here (4,000,000 paths; the paper's count is not stated); the mean |Hagan - MC| at T = 0.5 (9.8 bp) is far below the paper's 34 bp, while the maximum (32.6 bp) matches. Cause not identified.
- Exp 9, Fig. 4d: the relative error with the volume factor for d <= 2 is 1.6e-4 to 8.6e-2 vs 8e-5 to 3e-2 in the paper (the small-tau coefficient 1/6 equals the analytic -R/6 for H^2); unresolved, cause not identified. The remaining Fig. 4 results (identity, Fig. 4a at the quoted points, 4c at T = 1 and 1/4, slope, fourfold d = 5 factor) are reproduced.
- Exp 10: the median RMS of the beta = 1 fit is 3.88 bp vs 2.1 bp; the shares of profiles inside 10/5/2 bp are 0.73/0.51/0.22 vs 0.99/0.91/0.44. The smiles are a different data source (ETF-option reconstruction) and no run isolated the cause, so these gaps are on a different sample. Median rho at beta = 0 and 1 (-0.136/-0.214) matches the paper (-0.133/-0.216).
- Exp 11: the paper's ordering (p = 0 best, error rising monotonically in p) is not reproduced; p = 1 and 1.5 have the lowest median RMS (4.13 bp), no pair prefers p = 0 (paper: five of six), and p = 0 and p = 0.5 are significantly different (Wilcoxon 3e-12 vs 0.41 in the paper). Median RMS at p = 0 is 5.9 bp vs 1.3 bp. The result is identical on the lower-noise half of the sample; the cause is not identified (sample: 237 ETF smiles, 3 pairs, dominated by EURUSD).
- Exp 12: the share of Bates fits with lambda or delta_J on a bound (0.60 vs 0.34), the kappa-profile shares inside tolerance (0.36 and 0.02 vs 0.83 and 0.39) and the sign of the Spearman correlation between K(v0) and the 1M RMS (+0.24 vs -0.04) differ from the paper; on the 46-day 1M+3M+6M set the RMS levels are about twice the paper's. Different data and tenors (ETF smiles, 1M+3M instead of 1M/3M/1Y, 223 instead of 1,025 pair-days); cause not identified. The qualitative result that Bates fits better than Heston holds (0.38 pooled RMS ratio).
- Exp 13: the paper's RMS levels (1.9-2.4 bp), median log RMSE for the power law (0.031 vs 0.083 here) and the significance of the power-law advantage (p = 2e-45 vs p = 0.13 on 43 days) are not reproduced; the power law is ahead in direction (win share 0.58, lower median log RMSE) but only 46 aligned days exist (43 with same-sign skews, 38 of them EURUSD) and they use 6M instead of 1Y, so the comparison is on a different and far smaller sample.
