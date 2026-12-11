import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    f1_score, precision_score, recall_score
)
import xgboost as xgb

SEED = 42
TARGET = "FloodProbability"
PRIMARY_K = 5
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def compute_ece(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece), prob_true, prob_pred


def normalized_cost(y_true, y_prob, thresh, k=PRIMARY_K):
    y_pred = (y_prob >= thresh).astype(int)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    pos = np.sum(y_true == 1)
    return float((k * fn + fp) / max(k * pos, 1))


def bootstrap_cost_ci(y_true, y_prob, thresh, k=PRIMARY_K, n_boot=1000):
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    costs = [normalized_cost(y_true[rng.integers(0, n, size=n)], y_prob[rng.integers(0, n, size=n)], thresh, k) for _ in range(n_boot)]
    return float(np.percentile(costs, 2.5)), float(np.percentile(costs, 97.5))


def get_grid_specs():
    return {
        "RandomForest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [100], "max_depth": [15], "min_samples_leaf": [5]}
        ),
        "XGBoost": (
            xgb.XGBClassifier(subsample=0.8, random_state=SEED, n_jobs=-1, eval_metric="logloss", verbosity=0),
            {"n_estimators": [200, 500], "max_depth": [4, 6], "learning_rate": [0.1]}
        ),
        "LogisticRegression": (
            Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=SEED))]),
            {"model__C": [0.1, 1.0, 10.0]}
        ),
    }


def run_nested_regime(label_name, percentile, X_train, y_train_cont, X_test, y_test_cont, do_cal=True):
    cutoff = float(np.percentile(y_train_cont, percentile))
    y_train = (y_train_cont >= cutoff).astype(int)
    y_test = (y_test_cont >= cutoff).astype(int)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    specs = get_grid_specs()
    uncal_rows, cal_rows = [], []
    rel_pre, rel_post = {}, {}
    cost_pre, cost_post = {}, {}

    for name, (est, grid) in specs.items():
        oof_uncal = np.zeros(len(y_train))
        oof_cal = np.zeros(len(y_train))

        for tr_idx, va_idx in outer_cv.split(X_train, y_train):
            gs = GridSearchCV(est, grid, cv=3, scoring="average_precision", n_jobs=-1, refit=True)
            gs.fit(X_train[tr_idx], y_train[tr_idx])
            best_m = gs.best_estimator_
            oof_uncal[va_idx] = best_m.predict_proba(X_train[va_idx])[:, 1]
            if do_cal:
                cal_m = CalibratedClassifierCV(best_m, method="isotonic", cv=5)
                cal_m.fit(X_train[tr_idx], y_train[tr_idx])
                oof_cal[va_idx] = cal_m.predict_proba(X_train[va_idx])[:, 1]

        # Fit final model on full TRAIN
        gs_full = GridSearchCV(est, grid, cv=3, scoring="average_precision", n_jobs=-1, refit=True)
        gs_full.fit(X_train, y_train)
        final_m = gs_full.best_estimator_
        test_uncal = final_m.predict_proba(X_test)[:, 1]

        ece_u, pt_u, pp_u = compute_ece(y_test, test_uncal)
        opt_t_u = float(THRESHOLDS[int(np.argmin([normalized_cost(y_train, oof_uncal, t) for t in THRESHOLDS]))])
        c05_u = normalized_cost(y_test, test_uncal, 0.5)
        copt_u = normalized_cost(y_test, test_uncal, opt_t_u)
        ci_lo_u, ci_hi_u = bootstrap_cost_ci(y_test, test_uncal, opt_t_u)
        y_pred_u = (test_uncal >= opt_t_u).astype(int)

        uncal_rows.append({
            "label": label_name, "model": name,
            "ap": float(average_precision_score(y_test, test_uncal)),
            "auc_roc": float(roc_auc_score(y_test, test_uncal)),
            "ece": ece_u, "brier": float(brier_score_loss(y_test, test_uncal)),
            "opt_t": opt_t_u,
            "recall_opt": float(recall_score(y_test, y_pred_u, zero_division=0)),
            "f1_opt": float(f1_score(y_test, y_pred_u, zero_division=0)),
            "cost_05": c05_u, "cost_opt": copt_u,
            "ci_lo": ci_lo_u, "ci_hi": ci_hi_u,
            "pct_red": float(100.0 * (c05_u - copt_u) / max(c05_u, 1e-12)),
        })
        rel_pre[name] = (pp_u, pt_u, ece_u)
        cost_pre[name] = [normalized_cost(y_test, test_uncal, t) for t in THRESHOLDS]

        if do_cal:
            cal_full = CalibratedClassifierCV(final_m, method="isotonic", cv=5)
            cal_full.fit(X_train, y_train)
            test_cal = cal_full.predict_proba(X_test)[:, 1]
            ece_c, pt_c, pp_c = compute_ece(y_test, test_cal)
            opt_t_c = float(THRESHOLDS[int(np.argmin([normalized_cost(y_train, oof_cal, t) for t in THRESHOLDS]))])
            c05_c = normalized_cost(y_test, test_cal, 0.5)
            copt_c = normalized_cost(y_test, test_cal, opt_t_c)
            cal_rows.append({
                "label": label_name, "model": name,
                "ece_cal": ece_c, "brier_cal": float(brier_score_loss(y_test, test_cal)),
                "opt_t_cal": opt_t_c, "cost_opt_cal": copt_c,
                "pct_red_cal": float(100.0 * (c05_c - copt_c) / max(c05_c, 1e-12)),
            })
            rel_post[name] = (pp_c, pt_c, ece_c)
            cost_post[name] = [normalized_cost(y_test, test_cal, t) for t in THRESHOLDS]

        print(f"[DONE] {label_name} | {name}: uncal opt_t={opt_t_u:.2f}, cost={copt_u:.4f}")

    return uncal_rows, cal_rows, rel_pre, rel_post, cost_pre, cost_post


def main():
    t0 = time.time()
    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]
    X_train, y_train_cont = train_df[features].values, train_df[TARGET].values
    X_test, y_test_cont = test_df[features].values, test_df[TARGET].values

    u80, c80, r_pre, r_post, cost_pre, cost_post = run_nested_regime("p80", 80, X_train, y_train_cont, X_test, y_test_cont, do_cal=True)
    pd.DataFrame(u80).to_csv("outputs/nested_threshold_results.csv", index=False)
    pd.DataFrame(c80).to_csv("outputs/calibrated_threshold_results.csv", index=False)

    u90, _, _, _, _, _ = run_nested_regime("p90", 90, X_train, y_train_cont, X_test, y_test_cont, do_cal=False)
    pd.DataFrame(u90).to_csv("outputs/p90_threshold_results.csv", index=False)

    # Fig 7: 2-panel Reliability Diagram (pre and post calibration, >= 8pt legend)
    palette = sns.color_palette("colorblind")
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, title, r_dict in [(axes[0], "Pre-Calibration", r_pre), (axes[1], "Post-Isotonic Calibration", r_post)]:
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        for idx, (m_name, (pp, pt, ece_v)) in enumerate(r_dict.items()):
            ax.plot(pp, pt, marker="s", label=f"{m_name} (ECE={ece_v:.3f})", color=palette[idx], lw=1.8)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_title(title)
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Fraction of Positives")
    fig.tight_layout()
    fig.savefig("outputs/figures/reliability.png", dpi=300)
    fig.savefig("outputs/figures/reliability.pdf")
    plt.close(fig)

    # Fig 8: Cost vs Threshold, pre- and post-calibration (2-panel)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, title, c_dict in [(axes[0], "Pre-Calibration Cost (k=5)", cost_pre), (axes[1], "Post-Calibration Cost (k=5)", cost_post)]:
        for idx, (m_name, c_vals) in enumerate(c_dict.items()):
            ax.plot(THRESHOLDS, c_vals, label=m_name, color=palette[idx], lw=2)
        ax.axvline(0.167, color="black", linestyle="--", lw=1.2, label=r"$t^* = 0.167$")
        ax.set_xlabel("Decision Threshold")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Normalized Expected Cost (k = 5)")
    fig.tight_layout()
    fig.savefig("outputs/figures/cost_cal_overlay.png", dpi=300)
    fig.savefig("outputs/figures/cost_cal_overlay.pdf")
    plt.close(fig)

    print(f"Nested CV + Calibration + P90 complete in {round(time.time() - t0, 2)}s.")


if __name__ == "__main__":
    main()
