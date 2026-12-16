# Hyperbolic Geometry of Correlation

Replication of Egor S. Galkin, "Hyperbolic Geometry of Correlation", arXiv:2612.20289v2 [q-fin.ST], https://arxiv.org/abs/2612.20289.

The paper shows that the SABR state space carries a scaled Poincaré metric (curvature -nu^2), that strike lines are hypercycles at constant distance |artanh(rho)|/nu, derives Hagan's x-function and prefactor from the geometry, studies the gauge group and the information geometry of SABR calibration, extends the curvature analysis to Heston, validates the leading-order smile against Monte Carlo, fits FX smiles, and studies covariance averaging on the SPD manifold (with a Gaussian control and a Wishart correction).

Findings, deviations and items not reproduced are in `results/RESULTS.md`.

## Experiments

| Script | Content (paper section) |
|---|---|
| `exp.exp1_hypercycle` | Hypercycle theorem, Lemma 1, Figure 1 (Sec. 2-3.1) |
| `exp.exp2_hagan_xfunction` | Hagan's x-function, CEV arc length, Remark 4 (Sec. 3.3-3.4) |
| `exp.exp3_gauge_group` | Gauge group, Proposition 5, Table 2 (Sec. 4) |
| `exp.exp4_spd2_shape` | SPD(2) shape space, rho = tanh(d), Table 3 (Sec. 5.1-5.3) |
| `exp.exp5_stress_interpolation` | Geodesic vs linear stress paths, Table 4, Figure 2 (Sec. 5.4) |
| `exp.exp6_info_geometry` | Vega-weighted and Fisher metrics, Table 5, Remark 7 (Sec. 6.1-6.2) |
| `exp.exp7_natural_gradient` | Natural gradient vs gradient vs Levenberg-Marquardt (Sec. 6.3) |
| `exp.exp8_curvature_taxonomy` | p-family and Heston curvature, geodesic solver, Table 6 (Sec. 7) |
| `exp.exp9_sabr_asymptotics` | Monte Carlo, conditional paths, McKean kernel, Figure 4 (Sec. 8) |
| `exp.exp10_fx_sabr_profiling` | beta profiling on FX smiles, Table 7 (Sec. 9.1-9.2); `--market` adds the market part |
| `exp.exp11_curvature_market` | vol-elasticity family on 1M FX smiles, Table 8 (Sec. 9.3) |
| `exp.exp12_heston_bates` | Heston vs Bates joint calibration, Table 9 (Sec. 9.3) |
| `exp.exp13_skew_term_structure` | Power law vs lambda-SABR skew term structure (Sec. 9.4) |
| `exp.exp14_oos_covariance_averaging` | Out-of-sample covariance averaging on ten ETFs, Table 10 (Sec. 9.5) |

All parameters are module-level variables in `src/config.py`; `--full` selects the paper values and `--quick` runs a tiny slice.

## Setup and usage

```
pip install -r requirements.txt
cp .env.example .env      # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
python -m pytest -m "not market_data"     # unit and smoke tests
python -m pytest                          # adds the market-data tests (needs the keys)
python -m exp.exp1_hypercycle --full      # one experiment; outputs go to results/
./reproduce.sh                            # tests and all experiments
```

Experiments 1-9 use synthetic inputs only. Experiment 14 loads ETF prices through the QuantX Dataloader (`data/data_loader.py`). Experiments 10-13 use FX smiles reconstructed from the daily option bars of FX ETFs (FXE, FXY, FXB, FXA, FXF, FXC; Massive REST), because OTC FX volatility quotes are not available from the data providers. The raw bars are cached under `/tmp` and downloaded on the first run (the download is resumable and is by far the longest step; the contract list covers about 126,000 option series). `exp.exp9_sabr_asymptotics --full` takes about 9 minutes and needs under 0.5 GiB.
