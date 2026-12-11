import json
import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

SEED = 42
TARGET = "FloodProbability"


def main():
    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]
    X_train, y_train = train_df[features].values, train_df[TARGET].values
    X_test, y_test = test_df[features].values, test_df[TARGET].values

    eval_idx = np.load("outputs/shap_eval_idx.npy")
    bg_idx = np.load("outputs/shap_bg_idx.npy")
    X_eval = X_test[eval_idx]
    X_bg = X_train[bg_idx]

    # 1. Capped vs Tuned XGBoost SHAP agreement (P0-3 Option B)
    xgb_tuned = joblib.load("outputs/models/XGBoost.joblib")
    exp_xgb_tuned = shap.TreeExplainer(xgb_tuned, data=X_bg, feature_perturbation="interventional")
    sv_xgb_tuned = exp_xgb_tuned.shap_values(X_eval, check_additivity=False)
    mean_abs_xgb_tuned = np.mean(np.abs(sv_xgb_tuned), axis=0)

    rank_df = pd.read_csv("outputs/shap_rankings.csv").set_index("feature").loc[features]
    rho_full_cap, _ = spearmanr(mean_abs_xgb_tuned, rank_df["xgb_mean_abs_shap"].values)
    print(f"Capped vs Tuned XGBoost SHAP Spearman rho = {rho_full_cap:.4f}")

    # 2. Permutation importance for RF and XGBoost (P2-6)
    rf_tuned = joblib.load("outputs/models/RandomForest.joblib")
    perm_rf = permutation_importance(rf_tuned, X_eval, y_test[eval_idx], n_repeats=5, random_state=SEED, n_jobs=-1)
    perm_xgb = permutation_importance(xgb_tuned, X_eval, y_test[eval_idx], n_repeats=5, random_state=SEED, n_jobs=-1)

    rho_perm_rf, _ = spearmanr(perm_rf.importances_mean, rank_df["rf_mean_abs_shap"].values)
    rho_perm_xgb, _ = spearmanr(perm_xgb.importances_mean, rank_df["xgb_mean_abs_shap"].values)
    rho_perm_rf_xgb, _ = spearmanr(perm_rf.importances_mean, perm_xgb.importances_mean)
    print(f"Permutation vs SHAP: RF={rho_perm_rf:.4f}, XGB={rho_perm_xgb:.4f}; Perm RF vs XGB={rho_perm_rf_xgb:.4f}")

    perm_df = pd.DataFrame({
        "feature": features,
        "rf_perm_mean": perm_rf.importances_mean,
        "rf_perm_std": perm_rf.importances_std,
        "xgb_perm_mean": perm_xgb.importances_mean,
        "xgb_perm_std": perm_xgb.importances_std,
    }).sort_values("xgb_perm_mean", ascending=False)
    perm_df.to_csv("outputs/perm_importance.csv", index=False)

    out = {
        "full_vs_capped_xgb_spearman": float(rho_full_cap),
        "perm_vs_shap_rf_spearman": float(rho_perm_rf),
        "perm_vs_shap_xgb_spearman": float(rho_perm_xgb),
        "perm_rf_vs_xgb_spearman": float(rho_perm_rf_xgb),
    }
    with open("outputs/perm_and_xgb_check.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
