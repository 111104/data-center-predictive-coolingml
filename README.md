# Forecasting GPU Power and Coolant Temperature in High-Performance Computing Systems: Deep Time-Series Models versus Simple Baselines

**A.K. Arap** ([ORCID 0009-0001-4239-8876](https://orcid.org/0009-0001-4239-8876)) · **M.G. Zhartybayeva** ([ORCID 0000-0002-3987-9353](https://orcid.org/0000-0002-3987-9353))<br>
L.N. Gumilyov Eurasian National University, Astana, Kazakhstan · IEEE DG 2027 manuscript

## Research Overview

How accurately can recent telemetry predict GPU power and coolant return temperature? We compare three neural networks (LSTM, GRU and TCN) with persistence and ridge regression. At the longest forecast horizons, GRU achieved lower root mean squared error (RMSE) than persistence, while persistence achieved lower mean absolute error (MAE).

## Modular Forecasting Architecture

![Independent GPU power and coolant temperature forecasts with proposed monitoring and control modules](figures/fig_proposed_method.png)

*Figure 1. M1 (GPU Power Forecasting) and M2 (Coolant Temperature Forecasting) were evaluated independently on different datasets. M3 (Anomaly Detection), M4 (Adaptive Control), the M1 → M2 connection and the IoT testbed are proposed and remain experimentally untested.*

## Datasets

| Module | Source | Sample | Interval | Forecast horizons |
|---|---|---|---|---|
| M1 | [MIT SuperCloud](https://registry.opendata.aws/dcc/) | 240 GPU jobs | 30 s | 1, 5, 10 min |
| M2 | [Frontier HPC & Facility Data v4](https://doi.org/10.6084/m9.figshare.24391240.v4) | 49,869 observations | 10 min | 10, 30, 60 min |

The notebooks retrieve MIT SuperCloud telemetry from AWS and the Frontier workbook from figshare. M2 verifies the workbook’s MD5 checksum. The repository excludes source data. The original licenses apply to [MIT SuperCloud (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/) and [Frontier (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Experimental Methodology

The models predict the change from the last observed value. Persistence assumes zero change. M1 uses 20 samples of history and M2 uses 12. Both experiments use chronological splits and fit normalization parameters on training data only.

- **M1** assigns entire jobs to training, validation and testing (167, 36 and 37 jobs, respectively).
- **M2** uses January–August 2023 for training, September–October for validation and November–December for testing. Variant A excludes IT power. B includes historical IT power. C adds actual future IT power as an oracle input unavailable at forecast time.

Optuna ran 12 trials per neural model and horizon using validation RMSE. M2 reused the hyperparameters selected on B for A and C. Final neural models were trained with five seeds (0–4).

## Results

Test errors at the longest horizon for each task. GRU values are means ± sample standard deviations across five seeds. Persistence is deterministic.

| Task | Persistence MAE | GRU MAE | Persistence RMSE | GRU RMSE |
|---|---:|---:|---:|---:|
| [M1 · 10 min (W)](results/M1/final_model_comparison.csv) | 2.803 | 3.296 ± 0.506 | 11.339 | 9.143 ± 0.040 |
| [M2 · B · 60 min (°C)](results/M2/model_comparison.csv) | 1.457 | 1.469 ± 0.022 | 2.324 | 2.107 ± 0.020 |

**M1.** GRU reduced RMSE by 19.4% relative to persistence. The improvement did not meet the [joint significance criterion after Holm correction](results/M1/statistical_tests_job_clustered.csv).

**M2.** At 60 min in variant B, all three neural networks reduced squared loss relative to persistence ([Holm-adjusted p = 0.027 each](results/M2/analysis/statistical_tests_robust.csv)). These tests use predictions averaged across seeds. The evidence is preliminary because the test period covers only November–December 2023. Historical IT power did not consistently improve accuracy, and oracle inputs did not guarantee better forecasts.

The experiments did not measure water or energy savings.

## Reproducibility

1. Open the [M1 training notebook](notebooks/M1_MIT_SuperCloud_LSTM_GRU_TCN.ipynb) or [M2 training notebook](notebooks/M2_Frontier_Research_FromScratch.ipynb) in Google Colab. Select a GPU runtime for full training.
2. Check the runtime against [requirements.txt](requirements.txt). Both notebooks use PyTorch, NumPy, pandas, SciPy, scikit-learn, Optuna and Matplotlib. Data access also requires Requests and openpyxl. Match the PyTorch build to the runtime’s CUDA version.
3. To override the default Google Drive folders, set the environment variable `M1_BASE_DIR` or `M2_BASE_DIR` to a writable module directory before running the first code cell. Use separate directories for the two modules.
4. Set `RUN_MODE` in the first code cell, run all cells in order and authorize the Google Drive mount when prompted.

| Mode | Purpose | Maximum training epochs | Neural seeds | Optuna trials per model and horizon |
|---|---|---:|---:|---:|
| `SMOKE` | Check the pipeline on a limited set of windows | 2 | 1 | 0 |
| `PILOT` | Run a short experiment without tuning | 15 | 1 | 0 |
| `FULL` | Run the reported experimental protocol | 50 | 5 | 12 |

Under the module directory, the notebooks write summaries to `metrics/<RUN_MODE>/`, plots to `figures/<RUN_MODE>/` and predictions to `predictions/<RUN_MODE>/`. Preserve the corresponding logs, checkpoints and Optuna database when resuming a run.

Compare new runs with the archived [configurations](configs/) and [results](results/). The [M2 post hoc notebook](notebooks/M2_Posthoc_Validation.ipynb) checks correlations and paired seed comparisons without retraining. Exact agreement across runtime and hardware versions has not been established.

## Citation

Use [CITATION.cff](CITATION.cff) to cite the research software. Cite the original datasets separately when reusing their data.
