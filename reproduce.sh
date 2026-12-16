#!/usr/bin/env bash
# Runs the tests and every experiment; results are written to results/.
# Experiments 10-14 and the market-data tests need DATALOADER_API_KEY and MASSIVE_API_KEY (see .env.example).
set -u
cd "$(dirname "$0")"
python -m pytest -m "not market_data" -q
for n in exp1_hypercycle exp2_hagan_xfunction exp3_gauge_group exp4_spd2_shape exp5_stress_interpolation \
         exp6_info_geometry exp7_natural_gradient exp8_curvature_taxonomy exp9_sabr_asymptotics; do
  python -m "exp.${n}" --full
done
python -m exp.exp10_fx_sabr_profiling --full --market
for n in exp11_curvature_market exp12_heston_bates exp13_skew_term_structure exp14_oos_covariance_averaging; do
  python -m "exp.${n}" --full
done
