# Figures

All publication-ready PDF figures in this directory are generated from `results/` by the plotting pipeline:

- `methodology_flow.pdf` — End-to-end methodology overview.
- `correlation_heatmap.pdf` — Pairwise Pearson correlation matrix across 20 predictors.
- `target_histogram.pdf` — Distribution of `FloodProbability` with 80th-percentile cutoff.
- `shap_top10_comparison.pdf` — Top-10 interventional TreeSHAP features (RF vs. XGB).
- `shap_beeswarm_rf.pdf` / `shap_beeswarm_xgb.pdf` — Interventional TreeSHAP beeswarm plots.
- `rank_trajectories.pdf` / `stability_heatmap.pdf` — 10-resample rank stability diagnostics.
- `pr_curves.pdf` — Precision-Recall curves on 80th-percentile high-risk target.
- `cost_curve.pdf` / `cost_cal_overlay.pdf` — Normalized expected cost vs. threshold.
- `threshold_vs_k.pdf` — Optimal threshold sensitivity to cost ratio $k$.
- `reliability.pdf` — Reliability diagrams before and after isotonic recalibration.
- `nonlinear_crossover.pdf` — Controlled nonlinear simulation crossover.
