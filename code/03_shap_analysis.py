import json
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from scipy.stats import spearmanr, kendalltau
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

SEED = 42
TARGET = "FloodProbability"


def get_capped_model(name, best_params, X_train, y_train):
    if name == "RandomForest":
        p = best_params.get("RandomForest", {})
        within_cap = (
            p.get("n_estimators", 999) <= 100
            and (p.get("max_depth") is not None and p.get("max_depth") <= 15)
            and p.get("min_samples_leaf", 0) >= 5
        )
        if within_cap and os.path.exists("outputs/models/RandomForest.joblib"):
            return joblib.load("outputs/models/RandomForest.joblib"), False
        m = RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_leaf=5,
            random_state=SEED, n_jobs=-1
        )
        m.fit(X_train, y_train)
        return m, True
    elif name == "XGBoost":
        p = best_params.get("XGBoost", {})
        within_cap = (
            p.get("n_estimators", 999) <= 300
            and p.get("max_depth", 99) <= 6
        )
        if within_cap and os.path.exists("outputs/models/XGBoost.joblib"):
            return joblib.load("outputs/models/XGBoost.joblib"), False
        m = xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0
        )
        m.fit(X_train, y_train)
        return m, True
    raise ValueError(name)


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def main():
    t0 = time.time()
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]

    X_train, y_train = train_df[features].values, train_df[TARGET].values
    X_test = test_df[features].values

    with open("outputs/best_params.json", "r") as f:
        best_params = json.load(f)

    # Fixed 2000-row evaluation sample from TEST
    rng = np.random.default_rng(SEED)
    eval_idx = rng.choice(len(X_test), size=min(2000, len(X_test)), replace=False)
    X_eval = X_test[eval_idx]
    np.save("outputs/shap_eval_idx.npy", eval_idx)

    # Fixed 100-row background sample from TRAIN
    bg_idx = rng.choice(len(X_train), size=100, replace=False)
    X_bg = X_train[bg_idx]
    np.save("outputs/shap_bg_idx.npy", bg_idx)

    # Load or refit capped models
    rf_model, rf_refit = get_capped_model("RandomForest", best_params, X_train, y_train)
    xgb_model, xgb_refit = get_capped_model("XGBoost", best_params, X_train, y_train)
    print(f"Capped refit: RF={rf_refit}, XGB={xgb_refit}")

    # Time 50 rows first to check 45-min budget for 21 runs (1 + 10*2)
    t_s = time.time()
    exp_rf_test = shap.TreeExplainer(rf_model, data=X_bg, feature_perturbation="interventional")
    _ = exp_rf_test.shap_values(X_eval[:50], check_additivity=False)
    rf_50_time = time.time() - t_s

    t_s = time.time()
    exp_xgb_test = shap.TreeExplainer(xgb_model, data=X_bg, feature_perturbation="interventional")
    _ = exp_xgb_test.shap_values(X_eval[:50], check_additivity=False)
    xgb_50_time = time.time() - t_s

    est_total_min = ((rf_50_time + xgb_50_time) * (2000 / 50) * 11) / 60.0
    print(f"50-row timing: RF={rf_50_time:.2f}s, XGB={xgb_50_time:.2f}s -> est 21-run total={est_total_min:.1f} min")

    shap_config = {"eval_n": len(X_eval), "bg_n": 100, "stability_eval_n": len(X_eval), "stability_perturbation": "interventional"}
    if est_total_min > 45.0:
        shap_config["stability_eval_n"] = 500
        with open("logs/cuts.txt", "a") as f:
            f.write(f"SHAP cut 1: stability_eval_n 2000 -> 500 (est_total_min={est_total_min:.1f})\n")
        est_total_min2 = ((rf_50_time + xgb_50_time) * ((2000 / 50) + 10 * (500 / 50))) / 60.0
        if est_total_min2 > 45.0:
            shap_config["bg_n"] = 50
            X_bg = X_bg[:50]
            with open("logs/cuts.txt", "a") as f:
                f.write(f"SHAP cut 2: bg_n 100 -> 50 (est_total_min2={est_total_min2:.1f})\n")
            shap_config["stability_perturbation"] = "tree_path_dependent"
            with open("logs/cuts.txt", "a") as f:
                f.write("SHAP cut 3: stability uses tree_path_dependent\n")

    with open("outputs/shap_config.json", "w") as f:
        json.dump(shap_config, f, indent=2)

    # Compute SHAP values on X_eval
    exp_rf = shap.TreeExplainer(rf_model, data=X_bg, feature_perturbation="interventional")
    sv_rf = exp_rf.shap_values(X_eval, check_additivity=False)
    rf_add_err = float(np.max(np.abs(sv_rf.sum(axis=1) + exp_rf.expected_value - rf_model.predict(X_eval))))
    assert rf_add_err < 1e-3, f"RF additivity error {rf_add_err} >= 1e-3"

    exp_xgb = shap.TreeExplainer(xgb_model, data=X_bg, feature_perturbation="interventional")
    sv_xgb = exp_xgb.shap_values(X_eval, check_additivity=False)
    xgb_add_err = float(np.max(np.abs(sv_xgb.sum(axis=1) + exp_xgb.expected_value - xgb_model.predict(X_eval))))
    assert xgb_add_err < 1e-3, f"XGB additivity error {xgb_add_err} >= 1e-3"
    print(f"Additivity verified (<1e-3): RF={rf_add_err:.2e}, XGB={xgb_add_err:.2e}")

    np.save("outputs/sv_rf.npy", sv_rf)
    np.save("outputs/sv_xgb.npy", sv_xgb)

    # Ridge reference: abs standardized coefficients
    ridge_pipe = joblib.load("outputs/models/Ridge.joblib")
    ridge_abs_coef = np.abs(ridge_pipe.named_steps["model"].coef_)

    mean_abs_rf = np.mean(np.abs(sv_rf), axis=0)
    mean_abs_xgb = np.mean(np.abs(sv_xgb), axis=0)

    rank_df = pd.DataFrame({
        "feature": features,
        "rf_mean_abs_shap": mean_abs_rf,
        "xgb_mean_abs_shap": mean_abs_xgb,
        "ridge_abs_coef": ridge_abs_coef,
    })
    rank_df["rf_rank"] = rank_df["rf_mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    rank_df["xgb_rank"] = rank_df["xgb_mean_abs_shap"].rank(ascending=False, method="min").astype(int)
    rank_df["ridge_rank"] = rank_df["ridge_abs_coef"].rank(ascending=False, method="min").astype(int)

    # Flag near-ties (< 5% diff between adjacent ranks)
    for col, flag_col in [("rf_mean_abs_shap", "rf_near_tie_next"), ("xgb_mean_abs_shap", "xgb_near_tie_next")]:
        s = rank_df.sort_values(col, ascending=False).reset_index()
        flags = {}
        for i in range(len(s) - 1):
            v1, v2 = s.loc[i, col], s.loc[i + 1, col]
            flags[s.loc[i, "feature"]] = bool((v1 - v2) / max(v1, 1e-12) < 0.05)
        flags[s.loc[len(s) - 1, "feature"]] = False
        rank_df[flag_col] = rank_df["feature"].map(flags)

    rank_df = rank_df.sort_values("rf_rank")
    rank_df.to_csv("outputs/shap_rankings.csv", index=False)

    # Agreement with bootstrap 95% CI (1000 resamples of evaluation rows)
    n_boot = 1000
    pairs = [
        ("RF", "XGB", mean_abs_rf, mean_abs_xgb, np.abs(sv_rf), np.abs(sv_xgb)),
        ("RF", "Ridge", mean_abs_rf, ridge_abs_coef, np.abs(sv_rf), None),
        ("XGB", "Ridge", mean_abs_xgb, ridge_abs_coef, np.abs(sv_xgb), None),
    ]
    agree_rows = []
    for m1, m2, v1, v2, abs1, abs2 in pairs:
        rho, _ = spearmanr(v1, v2)
        tau, _ = kendalltau(v1, v2)
        top5_1 = rank_df.sort_values(m1.lower() + ("_mean_abs_shap" if m1 != "Ridge" else "_abs_coef"), ascending=False)["feature"].head(5)
        top5_2 = rank_df.sort_values(m2.lower() + ("_mean_abs_shap" if m2 != "Ridge" else "_abs_coef"), ascending=False)["feature"].head(5)
        top10_1 = rank_df.sort_values(m1.lower() + ("_mean_abs_shap" if m1 != "Ridge" else "_abs_coef"), ascending=False)["feature"].head(10)
        top10_2 = rank_df.sort_values(m2.lower() + ("_mean_abs_shap" if m2 != "Ridge" else "_abs_coef"), ascending=False)["feature"].head(10)

        boot_rhos = []
        n_rows = len(X_eval)
        for _ in range(n_boot):
            idx = rng.integers(0, n_rows, size=n_rows)
            b1 = abs1[idx].mean(axis=0)
            b2 = abs2[idx].mean(axis=0) if abs2 is not None else v2
            r_b, _ = spearmanr(b1, b2)
            boot_rhos.append(r_b)
        ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])
        agree_rows.append({
            "pair": f"{m1}_vs_{m2}",
            "spearman": float(rho),
            "spearman_ci_lo": float(ci_lo),
            "spearman_ci_hi": float(ci_hi),
            "kendall_tau": float(tau),
            "top5_jaccard": float(jaccard(top5_1, top5_2)),
            "top10_jaccard": float(jaccard(top10_1, top10_2)),
        })
    agree_df = pd.DataFrame(agree_rows)
    agree_df.to_csv("outputs/shap_agreement.csv", index=False)
    print(agree_df.to_string(index=False))

    # Figures
    palette = sns.color_palette("colorblind")
    plt.rcParams.update({"font.size": 9})

    # Fig 1: Side-by-side top-10 (RF vs XGB)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    rf_top10 = rank_df.sort_values("rf_mean_abs_shap", ascending=False).head(10).iloc[::-1]
    xgb_top10 = rank_df.sort_values("xgb_mean_abs_shap", ascending=False).head(10).iloc[::-1]

    axes[0].barh(rf_top10["feature"], rf_top10["rf_mean_abs_shap"], color=palette[0])
    axes[0].set_title("Random Forest: Top-10 Mean |SHAP|")
    axes[0].set_xlabel("Mean |SHAP value|")

    axes[1].barh(xgb_top10["feature"], xgb_top10["xgb_mean_abs_shap"], color=palette[1])
    axes[1].set_title("XGBoost: Top-10 Mean |SHAP|")
    axes[1].set_xlabel("Mean |SHAP value|")

    fig.tight_layout()
    fig.savefig("outputs/figures/shap_top10_comparison.png", dpi=300)
    fig.savefig("outputs/figures/shap_top10_comparison.pdf")
    plt.close(fig)

    # Beeswarms (supplementary)
    for m_name, sv in [("rf", sv_rf), ("xgb", sv_xgb)]:
        plt.figure(figsize=(8, 6))
        shap.summary_plot(sv, X_eval, feature_names=features, show=False, max_display=10)
        plt.tight_layout()
        plt.savefig(f"outputs/figures/shap_beeswarm_{m_name}.png", dpi=300)
        plt.savefig(f"outputs/figures/shap_beeswarm_{m_name}.pdf")
        plt.close()

    print(f"Phase 2 complete in {round(time.time() - t0, 2)}s.")


if __name__ == "__main__":
    main()
