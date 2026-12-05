# Evaluating Deep Time-Series Models for GPU Power and Liquid-Cooling Temperature Forecasting in Data Centers

Reproducibility repository for the experiments of the master's thesis and the IEEE DG 2027 paper
*"Evaluating Deep Time-Series Models for GPU Power and Liquid-Cooling Temperature Forecasting in Data Centers"*.

The repository contains the final (FULL) Google Colab notebooks, their configurations, the result tables that
the paper reports, and the scripts needed to verify them. It does **not** contain any raw or processed data from
the source datasets (see [Data access](#data-access)).

## 1. Research objective

The study evaluates whether deep time-series models (LSTM, GRU, TCN) improve short-term forecasts over simple
baselines (Persistence, ridge regression) for two quantities relevant to predictive liquid cooling of computing
equipment:

| Module | Task | Dataset | Target | Horizons |
|---|---|---|---|---|
| **M1 — Workload Forecasting** | GPU node power | MIT SuperCloud (TX-Gaia, NVIDIA V100), 2021 | total GPU power of a node, W | 1, 5, 10 min |
| **M2 — Thermal Prediction** | coolant return temperature | Frontier HPC & Facility Data, 2023 | flow-weighted return temperature of three cooling sub-loops, °C | 10, 30, 60 min |

**M1 and M2 are two independent experimental modules**, trained and evaluated on different public datasets from
different systems and periods. The proposed integration, in which the M1 power forecast would become an input of
M2, **has not been evaluated experimentally**. Pump control, water-saving effects, the anomaly-detection module
(M3), the safe adaptive-control module (M4) and a physical IoT testbed are future work and are not implemented in
this repository.

![Proposed method](figures/fig_proposed_method.png)

*Fig. 1. Proposed method. M1 and M2 (solid frame) were trained and evaluated in this work; the integrated
framework, M3, M4 and the IoT testbed (dashed frames) are proposed and were not evaluated.*

## 2. Forecasting protocol

Both modules use the same protocol:

* **Target:** the change of the target over the horizon, y(t+h) − y(t); every forecast is added back to the last
  observation, so Persistence (ŷ(t+h) = y(t)) is the special case of a zero change.
* **Inputs:** a causal history window — M1: 20 samples at 30 s (t − 9.5 min … t); M2: 12 samples at 10 min
  (t − 110 min … t).
* **Models:** Persistence; ridge regression on lagged inputs (M1 lags 0, 0.5, 1, 2, 3, 5, 7 min; M2 lags 0, 10, 20,
  30, 60, 90 min; α ∈ {10⁻³, …, 10³} selected by validation MAE); LSTM and GRU (`torch.nn.LSTM` / `torch.nn.GRU`,
  1–2 layers); a temporal convolutional network (causal dilated `torch.nn.Conv1d` residual blocks, implemented in
  the notebooks).
* **Ablation in M2:** variant A — no IT power; B — 2-h history of the compute power of Frontier (main,
  deployable); C — B plus the actual future power at t+h and its mean over (t, t+h] (oracle, not deployable).
* **Chronological split:** M1 — job level, by job start time (train jobs end before 2021-08-05, validation
  2021-08-05 … 2021-09-19, test from 2021-09-20; jobs crossing a boundary are removed — none in FULL);
  M2 — calendar split of 2023 (Jan–Aug / Sep–Oct / Nov–Dec).
* **Leakage control:** inputs filled forward by at most 2 steps, the target never filled; windows never cross a
  gap, a job or a split boundary; scalers fitted on training data only; one common set of forecast origins for
  all models and horizons. All checks are executed automatically by the notebooks.
* **Hyperparameters:** Optuna (TPE, seed 42; MedianPruner), 12 trials per model and horizon, validation RMSE
  only (M2: tuned on variant B and reused for A and C).
* **Training:** AdamW, Huber loss (δ = 1 on the standardized change), gradient clipping 1.0, ReduceLROnPlateau
  (factor 0.5, patience 3), up to 50 epochs, early stopping on validation (patience 8), best checkpoint restored;
  five seeds (0–4) per configuration.
* **Statistics against Persistence:** M2 — Diebold–Mariano with Newey–West variance and circular block bootstrap
  (54 Holm-corrected tests); M1 — job-clustered bootstrap and sign-flip test with the test job as the unit
  (n = 37; 24 Holm-corrected tests).

## 3. Main results (FULL, test set)

Mean ± standard deviation over five seeds for the networks; Persistence and Ridge are deterministic. ΔMAE and
ΔRMSE are relative to Persistence within the same module. Absolute errors of M1 (W) and M2 (°C) must not be
compared with each other.

**M1 — GPU power** ([`results/M1/final_model_comparison.csv`](results/M1/final_model_comparison.csv))

| Horizon | Model | MAE, W | RMSE, W | R² of the change | ΔMAE | ΔRMSE |
|---|---|---|---|---|---|---|
| 1 min | Persistence | **2.066** | 8.406 | 0.000 | — | — |
| | Ridge | 2.997 | **8.091** | 0.073 | +45.1 % | −3.7 % |
| | LSTM | 2.342 ± 0.260 | 8.668 ± 0.659 | −0.068 | +13.4 % | +3.1 % |
| | GRU | 2.674 ± 0.161 | 9.128 ± 0.517 | −0.182 | +29.4 % | +8.6 % |
| | TCN | 2.743 ± 0.267 | 8.925 ± 0.383 | −0.129 | +32.8 % | +6.2 % |
| 5 min | Persistence | 3.234 | 12.843 | 0.000 | — | — |
| | Ridge | 3.576 | **10.872** | 0.283 | +10.6 % | −15.3 % |
| | LSTM | 4.162 ± 1.456 | 13.656 ± 3.639 | −0.195 | +28.7 % | +6.3 % |
| | GRU | **3.212 ± 0.177** | 11.506 ± 0.218 | 0.197 | −0.7 % | −10.4 % |
| | TCN | 3.486 ± 0.390 | 12.221 ± 0.872 | 0.091 | +7.8 % | −4.8 % |
| 10 min | Persistence | **2.803** | 11.339 | 0.000 | — | — |
| | Ridge | 3.614 | 9.576 | 0.287 | +28.9 % | −15.5 % |
| | LSTM | 3.958 ± 0.622 | 10.695 ± 0.892 | 0.105 | +41.2 % | −5.7 % |
| | GRU | 3.296 ± 0.506 | **9.143 ± 0.040** | 0.350 | +17.6 % | −19.4 % |
| | TCN | 3.641 ± 0.602 | 10.100 ± 1.019 | 0.200 | +29.9 % | −10.9 % |

**M2 — coolant return temperature, variant B** ([`results/M2/model_comparison.csv`](results/M2/model_comparison.csv))

| Horizon | Model | MAE, °C | RMSE, °C | R² |
|---|---|---|---|---|
| 10 min | Persistence | **0.833** | 1.473 | 0.749 |
| | Ridge | 1.213 | 1.719 | 0.658 |
| | LSTM | 0.873 ± 0.018 | **1.403 ± 0.011** | 0.772 |
| | GRU | 0.985 ± 0.101 | 1.498 ± 0.065 | 0.740 |
| | TCN | 0.962 ± 0.127 | 1.486 ± 0.093 | 0.744 |
| 30 min | Persistence | **1.197** | 1.979 | 0.546 |
| | Ridge | 1.446 | 2.009 | 0.533 |
| | LSTM | 1.355 ± 0.107 | 1.930 ± 0.125 | 0.567 |
| | GRU | 1.334 ± 0.040 | **1.874 ± 0.037** | 0.593 |
| | TCN | 1.427 ± 0.086 | 1.978 ± 0.080 | 0.546 |
| 60 min | Persistence | **1.457** | 2.324 | 0.374 |
| | Ridge | 1.591 | 2.199 | 0.440 |
| | LSTM | 1.513 ± 0.035 | 2.148 ± 0.033 | 0.465 |
| | GRU | 1.469 ± 0.022 | **2.107 ± 0.020** | 0.486 |
| | TCN | 1.511 ± 0.052 | 2.135 ± 0.044 | 0.472 |

Key observations (details in the paper):

* Persistence has the lowest or near-lowest MAE at every horizon in both modules; the networks reduce RMSE at the
  longer horizons. Both metrics are reported because they reward different behaviour on stable and transient
  periods.
* In M1, the RMSE reduction of GRU at 10 min (−19.4 %) is consistent across all five seeds but is **not
  statistically confirmed** after the Holm correction (job-clustered bootstrap); the only significant M1
  differences are that Persistence has a lower absolute error than Ridge at 1 and 10 min.
* In M2, adding the IT-power history (B) does not consistently improve on A (B has a lower MAE in 15 of 45 seed
  pairs), and the oracle C is worse than A in all 45 pairs on the test period.
* The correlation between 30-min changes of IT power and return temperature is 0.546 (train), 0.113 (validation)
  and −0.023 (test), recomputed independently from the official raw file (`notebooks/M2_Posthoc_Validation.ipynb`, output in `results/M2/posthoc_independent/`).

## 4. Repository structure

```text
data-center-predictive-cooling-ml/
├── README.md
├── notebooks/
│   ├── M1_MIT_SuperCloud_LSTM_GRU_TCN.ipynb    # M1, FULL run (cfg_hash 5cf3b6826b)
│   ├── M2_Frontier_Research_FromScratch.ipynb  # M2, FULL run (cfg_hash e00a4ce782, data hash 9a58a97512)
│   └── M2_Posthoc_Validation.ipynb             # independent recomputation from the raw file, no training
├── configs/
│   ├── M1/  config_FULL.json, best_hyperparameters.json, run_snapshots/ (configs saved during the FULL run)
│   └── M2/  config_FULL.json, best_hyperparameters.json, run_snapshots/
├── results/
│   ├── M1/  metrics.csv (per run and seed), final_model_comparison.csv, error_by_regime.csv,
│   │        statistical_tests_job_clustered.csv, split_representativeness.csv, analysis_acf/, logs/ (protocol checks)
│   └── M2/  metrics.csv, model_comparison.csv, analysis/ (A/B/C ablation, regimes, Diebold–Mariano and robust tests),
│            posthoc_independent/ (output of M2_Posthoc_Validation.ipynb), logs/ (data quality, leakage checks)
├── figures/  fig_proposed_method (Fig. 1), M1/ and M2/ figures written by the FULL runs (PNG and PDF)
├── scripts/  verify_config_hash.py, make_architecture_figure.py
├── requirements.txt
├── .gitignore
└── CITATION.cff
```

Notebook outputs were cleared before publication; all reported numbers are in `results/`.

## 5. Data access

The source data are **not** redistributed here. Obtain them from the official providers:

* **MIT SuperCloud Datacenter Challenge** — AWS Open Data Registry, <https://registry.opendata.aws/dcc/>
  (bucket `s3://mit-supercloud-dataset`, release `datacenter-challenge/202201/`), licence
  [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Documentation:
  <https://github.com/MIT-AI-Accelerator/datacenter-challenge>. Cite: S. Samsi et al., "The MIT Supercloud
  Dataset," *IEEE HPEC 2021*, doi:[10.1109/HPEC49654.2021.9622850](https://doi.org/10.1109/HPEC49654.2021.9622850).
  The M1 notebook reads only the Slurm log and the selected per-job GPU files directly from the public bucket;
  under the NoDerivatives term, neither raw nor processed series are published here.
* **Frontier HPC & Facility Data** — figshare, version 4,
  doi:[10.6084/m9.figshare.24391240.v4](https://doi.org/10.6084/m9.figshare.24391240.v4), licence
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (D. Grant et al., 2024). File
  `Frontier HPC & Facility Data.xlsx`, MD5 `f1832f7215e529f12f38d4087620d6e2`; the M2 notebook checks this MD5.

## 6. Running the notebooks in Google Colab

1. Open a notebook from `notebooks/` in Google Colab and select a GPU runtime (the FULL runs used an NVIDIA T4).
2. Run the first cell. Outputs are written to Google Drive under the default base directories
   `/content/drive/MyDrive/IEEE_DG2027/M1_MIT_SuperCloud` and `/content/drive/MyDrive/IEEE_DG2027/M2_Frontier`.
   To use another location, set the environment variables `M1_BASE_DIR` / `M2_BASE_DIR` before running.
3. M2 expects the Frontier file at `<M2_BASE_DIR>/data/raw/Frontier HPC & Facility Data.xlsx` (download it from
   figshare). M1 downloads the selected MIT SuperCloud files itself (about 8 GB at most in FULL).
4. Select the mode in the first code cell: `RUN_MODE = "SMOKE"` (seconds, pipeline check), `"PILOT"` (one seed, no
   tuning) or `"FULL"` (the configuration of the paper). Only FULL results are used in the paper; each mode and
   configuration writes to its own folders, so results are never mixed.
5. **Run all.** The M1 FULL run (tuning and five seeds) took about 1.5 h of computation on a T4.
   Runs are resumable: after a disconnection, run all again
   and finished Optuna trials and training runs are skipped.

## 7. Reproducing the paper's numbers

* **Configuration check, without data or training:**

  ```bash
  python scripts/verify_config_hash.py notebooks/M1_MIT_SuperCloud_LSTM_GRU_TCN.ipynb   # cfg_hash=5cf3b6826b
  python scripts/verify_config_hash.py notebooks/M2_Frontier_Research_FromScratch.ipynb  # cfg_hash=e00a4ce782
  ```

  A matching hash means that the notebook configuration is identical to the one that produced `results/`.
* **Full reproduction:** run the two notebooks in FULL mode (Section 6). The notebooks write the tables in
  `results/` and the figures in `figures/`, including the regime analysis and the statistical tests.
* **Post-hoc validation:** `notebooks/M2_Posthoc_Validation.ipynb` recomputes the load–temperature correlations
  from the raw file and the A/B and A/C seed comparisons from `metrics.csv`, without training.
* **Fig. 1:** `python scripts/make_architecture_figure.py` (requires `rsvg-convert` for the PDF/PNG export).

## 8. Software environment

Recorded by the FULL runs (`results/M1/environment.json`, `results/M2/experiment_metadata.json`): Python 3.13.16,
PyTorch 2.14.1 + CUDA 13.0, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1 (both modules); Optuna 5.1.0 and
matplotlib 3.10.0 (recorded by M1); NVIDIA Tesla T4. See `requirements.txt`.

## 9. Limitations

* Each module was evaluated on one system and one test period: 37 test jobs (12 days) for M1 and two months
  (November–December 2023) for M2. Transfer to other systems has not been tested.
* The test periods differ from the training periods (M1: more idle and high-load windows; M2: the load–temperature
  coupling weakens from train to test), which favours Persistence.
* M1 statistics treat test jobs as independent; M2 p-values rest on one two-month test period and are
  preliminary.
* The integration M1 → M2, pump control, water-consumption effects, M3, M4 and the IoT testbed were not evaluated.

## 10. Authors

* **M. G. Zhartybayeva**, Ph.D., Associate Professor — L. N. Gumilyov Eurasian National University, Astana,
  Kazakhstan. ORCID: *to be added*.
* **A. K. Arap**, Master's student — L. N. Gumilyov Eurasian National University, Astana, Kazakhstan.
  ORCID: *to be added*.

## Licence

No licence has been assigned to the code in this repository yet. Until a licence is added, all rights are
reserved by the authors. The source datasets remain under their own licences (Section 5).

## Citation

See [`CITATION.cff`](CITATION.cff).
