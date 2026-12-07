# AI-Driven Prediction of GNSS Satellite Clock and Ephemeris Errors

Predicts broadcast-vs-modelled clock and ephemeris errors (radial, along-track,
cross-track, clock) up to 24 h ahead at 15-min steps, compares five model families
(LSTM, GRU, Transformer, Gaussian Process, GAN) against baselines, checks residual
normality, and translates the result into autonomous-vehicle positioning accuracy.

## Quick start (Windows / macOS / Linux)

1. Put `GNSS_Dataset_Cleaned.csv` (the original dataset) in this folder.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Run everything:
   ```
   python run_all.py
   ```
   Takes about 30-40 minutes on a laptop. If a stage fails, fix it and resume
   from that stage, e.g. `python run_all.py --from 6`.

All paths are relative, so always run from inside this folder.
If you have two Pythons installed (e.g. Python310 and miniconda), use the same one
for `pip install` and for running.

## What each script does

| Stage | Script(s) | Output |
|---|---|---|
| 1 | `step1_clean.py` | `gnss_clean_15min.csv` — uniform 15-min grid, outages masked |
| 2 | `step2_features.py` | `gnss_features.csv` — upload age, orbit phase, rhythms, lags |
| 3 | `step3_baselines.py` | `baseline_results_raw.csv` — persistence, smoothed, habit-curve |
| 4 | `train_pair.py` | `LSTM_*.pt`, `GRU_*.pt`, `scaler_*.json` (all 4 targets) |
| 5 | `eval_all.py` | `neural_results_raw.csv`, `scoreboard_step5.csv` |
| 6 | `train_transformer.py`, `eval_transformer.py` | `Transformer_*.pt`, `scoreboard_step6.csv` |
| 7 | `train_gp.py`, `eval_gp.py` | `gp_knobs.json`, `gp_results_raw.csv` |
| 8 | `train_gan.py`, `eval_gan.py` | `GAN_*.pt`, `gan_results_raw.csv` |
| 9 | `step9_ensemble.py`, `step9_calibrate.py` | `ensemble_residuals.npz`, `normality_table.csv`, `gp_calibration_report.csv` |
| 10 | `step10_av.py` | `av_payoff_table.csv`, `av_curves.npz` |
| 11 | `make_figures.py` | `scoreboard_final.csv`, `improvement_over_baseline.csv`, `figures/*.png` |

Any single script can also be run on its own, e.g. `python train_pair.py Clock_error_ns`
trains just one target (no argument = all four).

## Experimental setup

- Train: before 2020-11-12 · Validation (early stopping, calibration): 2020-11-12 to 2020-11-26
- Test (frozen exam): after 2020-11-26 — 1,078 launch points, identical for every model
- Horizons scored: 15 min, 30 min, 1 h, 2 h, 6 h, 12 h, 24 h
- Fixed random seeds: reruns reproduce the same numbers

## Sanity checkpoints

- Stage 1: about 92% valid rows; outages R09 (~30 days), R11 (~16 days), fleet-wide Nov 24-25
- Stage 3: persistence clock RMSE ≈ 0.508 ns at 15 min, ≈ 3.351 ns at 24 h
- Stage 9: Shapiro W ≈ 0.99 at 24 h (radial, cross-track, clock); GP coverage 93-96% after calibration
- Stage 10: ~75% satellite-side range-error reduction at 15 min; sub-1 m held for ~3 h

## Faster or better results

Remove `torch.set_num_threads(1)` in the training scripts and raise hidden size or
epochs on a stronger machine or Colab. The exam and evaluation stay identical,
so scores remain comparable.
