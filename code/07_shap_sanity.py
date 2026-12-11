import json
import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

TARGET = "FloodProbability"


def main():
    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]

    rank_df = pd.read_csv("outputs/shap_rankings.csv")
    stab_df = pd.read_csv("outputs/stability_table.csv")

    # 1. Check feature-name / column-order consistency
    assert set(rank_df["feature"]) == set(features), "Feature set mismatch in shap_rankings.csv"
    assert set(stab_df["feature"]) == set(features), "Feature set mismatch in stability_table.csv"

    # 2. LinearExplainer on Ridge vs |coef_|
    ridge_pipe = joblib.load("outputs/models/Ridge.joblib")
    scaler = ridge_pipe.named_steps["scaler"]
    ridge_model = ridge_pipe.named_steps["model"]

    X_train_scaled = scaler.transform(train_df[features].values)
    X_test_scaled = scaler.transform(test_df[features].values)
    bg_scaled = X_train_scaled[:100]
    eval_scaled = X_test_scaled[:200]

    lin_exp = shap.LinearExplainer(ridge_model, bg_scaled)
    sv_lin = lin_exp.shap_values(eval_scaled)
    mean_abs_lin = np.mean(np.abs(sv_lin), axis=0)
    abs_coef = np.abs(ridge_model.coef_)

    rho_lin, _ = spearmanr(mean_abs_lin, abs_coef)
    print(f"LinearExplainer vs |coef_| Spearman rho = {rho_lin:.4f}")

    # 3. Correlate Fig 1 XGB mean|SHAP| ranking with Fig 2 mean rank across resamples
    merged = rank_df.merge(stab_df, on="feature")
    # Note: xgb_mean_abs_shap is descending (higher = more important = lower rank),
    # while xgb_rank_mean is ascending (1 = most important). So correlate xgb_rank with xgb_rank_mean.
    rho_fig1_fig2, _ = spearmanr(merged["xgb_rank"], merged["xgb_rank_mean"])
    rho_rf_fig1_fig2, _ = spearmanr(merged["rf_rank"], merged["rf_rank_mean"])
    print(f"Fig 1 vs Fig 2 rank Spearman rho: XGB={rho_fig1_fig2:.4f}, RF={rho_rf_fig1_fig2:.4f}")

    # 4. Spread of standardized Ridge coefficients
    c_min = float(abs_coef.min())
    c_max = float(abs_coef.max())
    c_std = float(abs_coef.std())
    c_ratio = float(c_max / max(c_min, 1e-12))
    print(f"Ridge |coef_| spread: min={c_min:.6f}, max={c_max:.6f}, std={c_std:.6f}, max/min={c_ratio:.4f}")

    out = {
        "linear_explainer_vs_coef_spearman": float(rho_lin),
        "fig1_vs_fig2_xgb_spearman": float(rho_fig1_fig2),
        "fig1_vs_fig2_rf_spearman": float(rho_rf_fig1_fig2),
        "ridge_abs_coef_min": c_min,
        "ridge_abs_coef_max": c_max,
        "ridge_abs_coef_std": c_std,
        "ridge_abs_coef_max_min_ratio": c_ratio,
    }
    with open("outputs/shap_sanity.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
