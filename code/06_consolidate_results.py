import json
import os
import pandas as pd


def main():
    with open("outputs/preflight_summary.json") as f:
        pre = json.load(f)
    with open("outputs/shap_config.json") as f:
        shap_cfg = json.load(f)
    with open("outputs/stability_summary.json") as f:
        stab = json.load(f)

    m_df = pd.read_csv("outputs/model_metrics.csv").set_index("model")
    ag_df = pd.read_csv("outputs/shap_agreement.csv").set_index("pair")
    th_df = pd.read_csv("outputs/threshold_results.csv")
    th_p80 = th_df[(th_df["label"] == "p80") & (th_df["variant"] == "uncalibrated")].set_index("model")
    th_med = th_df[(th_df["label"] == "median") & (th_df["variant"] == "uncalibrated")].set_index("model")

    results = {
        "data": {
            "raw_rows": pre["raw_shape"][0],
            "subsampled_rows": pre["final_shape"][0],
            "train_rows": pre["train_rows"],
            "test_rows": pre["test_rows"],
            "n_predictors": pre["n_predictors"],
            "ols_cv_r2_mean": pre["linearity_ols_cv_r2_mean"],
            "ols_cv_r2_std": pre["linearity_ols_cv_r2_std"],
            "inter_cv_r2_mean": pre["linearity_inter_cv_r2_mean"],
            "delta_r2": pre["linearity_delta_r2"],
            "p80_cutoff": pre["target_p80_train"],
            "median_cutoff": pre["target_median_train"],
        },
        "regression": m_df.to_dict(orient="index"),
        "shap_agreement": ag_df.to_dict(orient="index"),
        "shap_config": shap_cfg,
        "stability": stab,
        "threshold_p80": th_p80.to_dict(orient="index"),
        "threshold_median": th_med.to_dict(orient="index"),
    }

    with open("outputs/results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Generate outputs/macros.tex (letters-only command names, \providecommand)
    macros = []
    def add_m(name, val):
        macros.append(f"\\providecommand{{\\{name}}}{{{val}}}")

    # Data macros
    add_m("RawRows", f"{pre['raw_shape'][0]:,}")
    add_m("SubRows", f"{pre['final_shape'][0]:,}")
    add_m("TrainRows", f"{pre['train_rows']:,}")
    add_m("TestRows", f"{pre['test_rows']:,}")
    add_m("NumPredictors", f"{pre['n_predictors']}")
    add_m("OlsCvRsq", f"{pre['linearity_ols_cv_r2_mean']:.3f}")
    add_m("InterCvRsq", f"{pre['linearity_inter_cv_r2_mean']:.3f}")
    add_m("DeltaCvRsq", f"{pre['linearity_delta_r2']:.4f}")
    add_m("PHeightyCutoff", f"{pre['target_p80_train']:.3f}")

    # Regression macros
    for m_key, m_prefix in [
        ("MeanBaseline", "Base"),
        ("Ridge", "Ridge"),
        ("RandomForest", "RF"),
        ("XGBoost", "XGB"),
        ("LightGBM", "LGBM"),
    ]:
        r = m_df.loc[m_key]
        add_m(f"{m_prefix}Rsq", f"{r['test_r2']:.3f}")
        add_m(f"{m_prefix}RMSE", f"{r['test_rmse']:.4f}")
        add_m(f"{m_prefix}MAE", f"{r['test_mae']:.4f}")
        add_m(f"{m_prefix}CvRsq", f"{r['cv_r2_mean']:.3f}")
        add_m(f"{m_prefix}CvRsqStd", f"{r['cv_r2_std']:.3f}")
        add_m(f"{m_prefix}Time", f"{r['train_time_sec']:.1f}")

    # SHAP agreement macros
    for p_key, p_prefix in [
        ("RF_vs_XGB", "ShapRfXgb"),
        ("RF_vs_Ridge", "ShapRfRidge"),
        ("XGB_vs_Ridge", "ShapXgbRidge"),
    ]:
        r = ag_df.loc[p_key]
        add_m(f"{p_prefix}Spearman", f"{r['spearman']:.3f}")
        add_m(f"{p_prefix}CiLo", f"{r['spearman_ci_lo']:.3f}")
        add_m(f"{p_prefix}CiHi", f"{r['spearman_ci_hi']:.3f}")
        add_m(f"{p_prefix}Kendall", f"{r['kendall_tau']:.3f}")
        add_m(f"{p_prefix}TopFive", f"{r['top5_jaccard']:.3f}")
        add_m(f"{p_prefix}TopTen", f"{r['top10_jaccard']:.3f}")

    add_m("ShapEvalN", f"{shap_cfg['eval_n']:,}")
    add_m("StabEvalN", f"{shap_cfg['stability_eval_n']:,}")

    # Stability macros
    for s_key, s_prefix in [("RF", "StabRf"), ("XGB", "StabXgb")]:
        r = stab[s_key]
        add_m(f"{s_prefix}Spearman", f"{r['spearman_mean']:.3f}")
        add_m(f"{s_prefix}SpearmanStd", f"{r['spearman_std']:.3f}")
        add_m(f"{s_prefix}Kendall", f"{r['kendall_mean']:.3f}")
        add_m(f"{s_prefix}KendallStd", f"{r['kendall_std']:.3f}")
        add_m(f"{s_prefix}TopFive", f"{r['top5_jaccard_mean']:.3f}")
        add_m(f"{s_prefix}OverlapPct", f"{100.0 * r['near_tie_ci_overlap_frac']:.1f}\\%")

    # Threshold macros (p80)
    for t_key, t_prefix in [
        ("RandomForest", "ThRf"),
        ("XGBoost", "ThXgb"),
        ("LogisticRegression", "ThLr"),
    ]:
        r = th_p80.loc[t_key]
        add_m(f"{t_prefix}AucPr", f"{r['auc_pr']:.3f}")
        add_m(f"{t_prefix}AucRoc", f"{r['auc_roc']:.3f}")
        add_m(f"{t_prefix}Brier", f"{r['brier']:.4f}")
        add_m(f"{t_prefix}OptThresh", f"{r['opt_threshold_k5']:.2f}")
        add_m(f"{t_prefix}CostOpt", f"{r['cost_opt_k5']:.4f}")
        add_m(f"{t_prefix}CostZeroFive", f"{r['cost_at_05']:.4f}")
        add_m(f"{t_prefix}CostRedPct", f"{r['pct_cost_reduction_vs_05']:.1f}\\%")
        add_m(f"{t_prefix}PrecOpt", f"{r['precision_opt']:.3f}")
        add_m(f"{t_prefix}RecOpt", f"{r['recall_opt']:.3f}")
        add_m(f"{t_prefix}FoneOpt", f"{r['f1_opt']:.3f}")
        add_m(f"{t_prefix}Ece", f"{r['ece']:.3f}")
        add_m(f"{t_prefix}CostCiLo", f"{r['cost_opt_ci_lo']:.4f}")
        add_m(f"{t_prefix}CostCiHi", f"{r['cost_opt_ci_hi']:.4f}")

    if os.path.exists("outputs/shap_sanity.json"):
        with open("outputs/shap_sanity.json") as f:
            san = json.load(f)
        add_m("RidgeMaxMinRatio", f"{san['ridge_abs_coef_max_min_ratio']:.3f}")
    if os.path.exists("outputs/feature_correlations.json"):
        with open("outputs/feature_correlations.json") as f:
            fc = json.load(f)
        add_m("MaxAbsCorr", f"{fc['max_abs_pearson_r']:.3f}")
    with open("outputs/best_params.json") as f:
        bp = json.load(f)
    add_m("RidgeAlpha", f"{bp['Ridge']['model__alpha']:.1f}")

    # Nested CV + Calibrated + P90 macros
    if os.path.exists("outputs/nested_threshold_results.csv"):
        nu_df = pd.read_csv("outputs/nested_threshold_results.csv").set_index("model")
        for t_key, t_prefix in [("RandomForest", "NstRf"), ("XGBoost", "NstXgb"), ("LogisticRegression", "NstLr")]:
            r = nu_df.loc[t_key]
            add_m(f"{t_prefix}Ap", f"{r['ap']:.3f}")
            add_m(f"{t_prefix}AucRoc", f"{r['auc_roc']:.3f}")
            add_m(f"{t_prefix}Ece", f"{r['ece']:.3f}")
            add_m(f"{t_prefix}Brier", f"{r['brier']:.4f}")
            add_m(f"{t_prefix}OptT", f"{r['opt_t']:.2f}")
            add_m(f"{t_prefix}RecOpt", f"{r['recall_opt']:.3f}")
            add_m(f"{t_prefix}FoneOpt", f"{r['f1_opt']:.3f}")
            add_m(f"{t_prefix}CostZeroFive", f"{r['cost_05']:.4f}")
            add_m(f"{t_prefix}CostOpt", f"{r['cost_opt']:.4f}")
            add_m(f"{t_prefix}CiLo", f"{r['ci_lo']:.4f}")
            add_m(f"{t_prefix}CiHi", f"{r['ci_hi']:.4f}")
            add_m(f"{t_prefix}RedPct", f"{r['pct_red']:.1f}\\%")

    if os.path.exists("outputs/calibrated_threshold_results.csv"):
        cal_df = pd.read_csv("outputs/calibrated_threshold_results.csv").set_index("model")
        for t_key, t_prefix in [("RandomForest", "CalRf"), ("XGBoost", "CalXgb"), ("LogisticRegression", "CalLr")]:
            r = cal_df.loc[t_key]
            add_m(f"{t_prefix}Ece", f"{r['ece_cal']:.3f}")
            add_m(f"{t_prefix}Brier", f"{r['brier_cal']:.4f}")
            add_m(f"{t_prefix}OptT", f"{r['opt_t_cal']:.2f}")
            add_m(f"{t_prefix}CostOpt", f"{r['cost_opt_cal']:.4f}")
            add_m(f"{t_prefix}RedPct", f"{r['pct_red_cal']:.1f}\\%")

    if os.path.exists("outputs/p90_threshold_results.csv"):
        p90_df = pd.read_csv("outputs/p90_threshold_results.csv").set_index("model")
        for t_key, t_prefix in [("RandomForest", "PninetyRf"), ("XGBoost", "PninetyXgb"), ("LogisticRegression", "PninetyLr")]:
            r = p90_df.loc[t_key]
            add_m(f"{t_prefix}OptT", f"{r['opt_t']:.2f}")
            add_m(f"{t_prefix}CostOpt", f"{r['cost_opt']:.4f}")
            add_m(f"{t_prefix}RedPct", f"{r['pct_red']:.1f}\\%")

    if os.path.exists("outputs/nonlinear_sim_results.csv"):
        nl_df = pd.read_csv("outputs/nonlinear_sim_results.csv").set_index("model")
        for m_key, m_prefix in [("MeanBaseline", "NlBase"), ("Ridge", "NlRidge"), ("RandomForest", "NlRf"), ("XGBoost", "NlXgb"), ("LightGBM", "NlLgb")]:
            r = nl_df.loc[m_key]
            add_m(f"{m_prefix}Rsq", f"{r['test_r2']:.3f}")
            add_m(f"{m_prefix}RMSE", f"{r['test_rmse']:.3f}")

    if os.path.exists("outputs/subsample_200k_results.csv"):
        s2_df = pd.read_csv("outputs/subsample_200k_results.csv").set_index("model")
        for m_key, m_prefix in [("Ridge", "TwoRidge"), ("RandomForest", "TwoRf"), ("XGBoost", "TwoXgb"), ("LightGBM", "TwoLgb")]:
            add_m(f"{m_prefix}Rsq", f"{s2_df.loc[m_key, 'test_r2_200k']:.3f}")

    if os.path.exists("outputs/perm_and_xgb_check.json"):
        with open("outputs/perm_and_xgb_check.json") as f:
            px = json.load(f)
        add_m("FullVsCappedXgbSpearman", f"{px['full_vs_capped_xgb_spearman']:.3f}")
        add_m("PermRfRho", f"{px['perm_vs_shap_rf_spearman']:.3f}")
        add_m("PermXgbRho", f"{px['perm_vs_shap_xgb_spearman']:.3f}")
        add_m("PermRfXgbRho", f"{px['perm_rf_vs_xgb_spearman']:.3f}")

    if os.path.exists("outputs/r2_bootstrap_ci.json"):
        with open("outputs/r2_bootstrap_ci.json") as f:
            rc = json.load(f)
        add_m("RidgeXgbCiLo", f"{rc['ridge_minus_xgb_ci'][0]:.4f}")
        add_m("RidgeXgbCiHi", f"{rc['ridge_minus_xgb_ci'][1]:.4f}")
        add_m("XgbLgbCiLo", f"{rc['xgb_minus_lgbm_ci'][0]:.4f}")
        add_m("XgbLgbCiHi", f"{rc['xgb_minus_lgbm_ci'][1]:.4f}")

    with open("outputs/macros.tex", "w") as f:
        f.write("\n".join(macros) + "\n")

    print("Saved outputs/results.json and outputs/macros.tex.")


if __name__ == "__main__":
    main()
