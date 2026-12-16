# Guide for contributors and coding agents

Implements the experiments of Egor S. Galkin, "Hyperbolic Geometry of Correlation" (arXiv:2612.20289v2): SABR hypercycle geometry, Hagan's x-function, gauge group, SPD(2) shape space, information geometry of calibration, Heston curvature and geodesic solver, Monte Carlo validation, FX-smile fits, and out-of-sample covariance averaging.

## Layout
- `src/`: flat library modules; `src/config.py` holds every experiment parameter as a module-level UPPER_CASE variable (comment: meaning, unit, source).
- `exp/`: one script per experiment, run from the repository root as `python -m exp.<name>` (`--full` selects paper settings, `--quick` a tiny slice). Scripts write aggregate tables and static `.png` figures to `results/`.
- `tests/`: pytest files for `src/` and `exp/`; tests marked `market_data` load a reduced slice through `data/data_loader.py` and are skipped without API keys.
- `data/data_loader.py`: the only market-data code (QuantX Dataloader for OHLCV; Massive REST for FX-ETF option bars). Caches live under `/tmp`. Synthetic inputs are generated inside the experiments' `src/` modules from seeded generators.
- `results/RESULTS.md`: measured vs paper numbers with verdicts, deviations, and what was not reproduced.

## Commands
- Setup: `pip install -r requirements.txt`; put `DATALOADER_API_KEY` and `MASSIVE_API_KEY` in an uncommitted `.env` (template: `.env.example`).
- Tests: `python -m pytest -m "not market_data"` (full suite: `python -m pytest`).
- Experiments: `python -m exp.exp1_hypercycle --full` ... `python -m exp.exp14_oos_covariance_averaging --full`; all of them: `./reproduce.sh`. Experiment 10 needs `--market` for its market part.

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; no `sys.path` edits.
- Never commit downloaded data, caches or date-indexed series; `results/` holds only aggregate tables and `.png`/`.pdf` figures.
- API keys only in the environment or an uncommitted `.env`.
- After a rerun the experiment commands overwrite the files in `results/`; the numbers and verdicts in `results/RESULTS.md` must be checked against the new files and updated by hand.
