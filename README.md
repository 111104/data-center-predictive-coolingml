# Forecasting GPU Power and Coolant Temperature in High-Performance Computing Systems: Deep Time-Series Models versus Simple Baselines

**A.K. Arap** ([ORCID 0009-0001-4239-8876](https://orcid.org/0009-0001-4239-8876)) · **M.G. Zhartybayeva** ([ORCID 0000-0002-3987-9353](https://orcid.org/0000-0002-3987-9353))<br>
L.N. Gumilyov Eurasian National University, Astana, Kazakhstan · IEEE DG 2027 manuscript

The study compares LSTM, GRU and TCN with persistence and ridge regression for two short-term forecasting tasks in high-performance computing.

## Modular forecasting architecture

![Independent GPU power and coolant temperature forecasts with proposed monitoring and control modules](https://github.com/user-attachments/assets/12bb9bfb-487d-470b-b72b-123ad1a7c230)

*Figure 1. M1 and M2 were evaluated independently on separate systems. The dashed connections, including M1 → M2, anomaly detection (M3), adaptive control (M4) and the IoT testbed, remain untested.*

| Module | Dataset | Sampling interval | Forecast horizons |
|---|---|---|---|
| M1 · GPU node power | [MIT SuperCloud](https://registry.opendata.aws/dcc/), 240 GPU jobs | 30 s | 1, 5, 10 min |
| M2 · Coolant return temperature | [Frontier HPC & Facility Data v4](https://doi.org/10.6084/m9.figshare.24391240.v4), 49,869 observations | 10 min | 10, 30, 60 min |

## Methods and results

Models predict the change from the last observation. Both experiments use chronological training, validation and test splits with scaling fitted on training data only. Each neural architecture and horizon received 12 Optuna trials and five final training seeds. M2 used hyperparameters selected on variant B for all three variants.

| Longest horizon | Persistence RMSE | GRU RMSE, mean ± SD |
|---|---:|---:|
| [M1 · 10 min](results/M1/final_model_comparison.csv) | 11.339 W | 9.143 ± 0.040 W |
| [M2 · 60 min, variant B](results/M2/model_comparison.csv) | 2.324 °C | 2.107 ± 0.020 °C |

Persistence had lower MAE than GRU in both comparisons. In M1, the 19.4% RMSE reduction did not meet the [Holm-adjusted significance criterion](results/M1/statistical_tests_job_clustered.csv). In M2 variant B, all three neural ensembles reduced squared loss at 60 min ([adjusted p = 0.027 each](results/M2/analysis/statistical_tests_robust.csv)). This finding is preliminary because testing covered only November and December 2023.

Historical IT power (B) showed no consistent benefit over omitting power (A). Actual future power (C) was an oracle input and did not guarantee better forecasts. Water and energy savings were not measured.

## Reproduction

Open the [M1](notebooks/M1_MIT_SuperCloud_LSTM_GRU_TCN.ipynb) or [M2](notebooks/M2_Frontier_Research_FromScratch.ipynb) notebook in Google Colab with a GPU. Set `RUN_MODE` to `FULL` for the reported protocol or use `SMOKE` or `PILOT` for shorter checks. Optionally set `M1_BASE_DIR` or `M2_BASE_DIR` before initialization. Mount Google Drive and run the cells in order.

M1 retrieves telemetry from AWS. M2 downloads the Frontier workbook from figshare if needed and verifies its MD5 checksum. Source data are excluded and retain their respective licenses ([MIT SuperCloud, CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) and [Frontier, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

[Environment](requirements.txt) · [Configurations](configs/) · [Results](results/) · [Citation](CITATION.cff)
