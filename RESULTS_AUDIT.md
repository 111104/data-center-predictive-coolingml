# Evidence for Tables III–IV and Figure 2

Reference: IEEE DG 2027 Russian revision v2 (1)(1), archived repository snapshot e74eadb.
No raw observations, new training or changes to the archived metrics were used.

## Provenance

Paths below are relative to results/. Each network has seeds 0–4 for each horizon and variant. Ridge and Persistence each have one deterministic run. M1 covers 1/5/10 min and M2 covers 10/30/60 min.

| File or family | Experiment and granularity | Manuscript check | Figure 2 use |
|---|---|---|---|
| M1/metrics.csv, model_comparison.csv | 51 run records and 15 original summaries | Training exports, small numerical differences from recomputed metrics | None |
| M1/metrics_per_seed.csv → final_model_comparison.csv | 51 final seed records → 15 means and sample SDs | III, MAE and RMSE | Overall only |
| M1/per_job_errors_by_seed.csv, per_job_errors.csv, per_job_wins_vs_persistence.csv | 1,887 job/run records, job summaries and wins | Weighted MAE and root of weighted squared RMSE recover all 51 final runs within 1e-5 relative tolerance | No window labels |
| M1/error_by_regime.csv | 135 rows, five-seed means and SDs for networks, counts by group | Regime discussion, 10 min | (a), 30 rows including references |
| M1/statistical_tests_job_clustered.csv | 24 absolute/squared loss tests over 37 jobs | Holm conclusions | No uncertainty bars from tests |
| M1/analysis_acf/, split_representativeness.csv, rmse_by_util_h5.csv | Job diagnostics, split comparisons and 5 min bins | Context only | Different groupings |
| M2/metrics.csv → model_comparison.csv | 153 runs → 45 summaries for A/B/C | III (B), IV (all) | Overall only |
| M2/analysis/errors_by_regime_variantB.csv | 45 rows, mean per-seed RMSE and MAE, SD of MAE only | 60 min regime text | (b), 15 rows including references |
| M2/analysis/errors_by_regime_variant[A,C].csv, errors_by_month_*, errors_by_realized_* | Alternative variants or groupings | Sensitivity only | Excluded |
| M2/analysis/abc_dl_models.csv, abc_paired_by_seed.csv, posthoc_independent/ | Ablation summaries, paired comparisons and correlations | IV cross-checks | No regime RMSE |
| M2/analysis/statistical_tests_robust.csv, diebold_mariano_vs_persistence.csv | Corrected tests and earlier DM results | Use robust family of 54 tests | No bars |
| M2/analysis/model_selected_on_validation.csv, audit_discontinuity_definitions.csv, target_jump_classification.csv | Model selection, gaps and jumps | Diagnostics | No paired forecast errors |
| M2/optimizer_comparison.csv, mae_by_it_load_h30.csv | Optimizer and load diagnostics | Separate comparisons | Excluded |
| Both modules’ training_history.csv, logs/, experiment_metadata.json, best_hyperparameters.json | Epoch histories, protocol, environment and tuning | Nine searches per module with 12 trials each. FULL hashes 5cf3b6826b and e00a4ce782 | No window errors |

Recomputed means and sample SDs from the run records match their final summaries. All 96 printed MAE/RMSE means and SDs in III and 45 RMSE entries in IV match the DOCX at its precision. M1 uses two decimals in III, M2 uses three. Do not round via the README. Both FULL hashes were reproduced. Leakage logs and code support chronological separation and training-only fitting. This review did not rerun preprocessing or training.

## Interpretation and limits

* M1 GRU at 10 min gives −19.4% overall. Corrected bootstrap p = 0.3332 and sign-flip p = 0.0048 for squared loss fail the joint criterion. In transitional histories GRU gives −30.0%, moderate load −29.6%, stable history −0.4%, idle +12.3%, and realized large changes −23.9%.
* M2 B at 60 min gives 2.690–2.726 °C versus 3.112 °C for transitional windows. For all three networks the overall squared-loss tests on seed-averaged predictions give Holm p = 0.027. This is preliminary evidence for one two-month period. The plot uses mean seed RMSE, a different estimand. Historical IT power shows no consistent advantage and future oracle power does not guarantee improvement.
* **Boundary discrepancy.** The M2 notebook uses pandas.cut with right-closed bins, effectively ≤1, (1,3], >3 °C despite labels and manuscript implying <1 and ≥3 at the extremes. It rolls over 12 differences, which can span 13 observations. Saved groups are preserved. Exact boundary counts require the processed grid and forecast origins.
* M1 uses the training 90th percentile (14.653 W in the protocol, rounded to 14.65 W in the paper). The realized subset overlaps both causal partitions. It cannot serve as a routing signal at forecast time.
* To independently rebuild groups and window-level tests, retrieve predictions/FULL/predictions_all_seeds.csv.gz under each module root, M1 job/origin regime labels or processed job histories, and M2 data/processed/frontier_grid_9a58a97512.csv.gz. Per-run prediction exports with keys, targets and predictions can substitute. Keep restricted data outside Git. Full Optuna databases and checkpoints are needed to inspect trial histories and resume training, not to draw the figure.

## Reproduce Figure 2

From the repository root run `python -m pip install matplotlib==3.10.8` in a fresh virtual environment, then `python scripts/plot_fig2.py`. This rendering environment is separate from the recorded training environment. The script reads the two regime CSVs above. It writes figures/fig2_regimes.png (300 dpi) and figures/fig2_regimes.svg without network access, GPU or training.

For each model and regime, average per-seed RMSE after taking the square root within each seed. Compute 100 × (mean RMSE / same-regime Persistence RMSE − 1). Negative values favor the model. M1 network bars show ±1 sample SD scaled by 100 / Persistence RMSE. Ridge is deterministic. M2 omits error bars because MAE dispersion cannot recover RMSE dispersion. Percentages use 24,648 and 8,767 test windows. Statistical tests concern the overall horizon, not individual bars.
