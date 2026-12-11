import argparse
import json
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score, roc_auc_score, brier_score_loss,
    f1_score, precision_score, recall_score, precision_recall_curve
)
import xgboost as xgb

SEED = 42
TARGET = "FloodProbability"
K_VALUES = [1, 2, 5, 10, 20]
PRIMARY_K = 5
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def compute_ece_and_slope(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    slope = float(np.polyfit(prob_pred, prob_true, 1)[0]) if len(prob_pred) >= 2 else 1.0
    return float(ece), slope, prob_true, prob_pred


def normalized_cost(y_true, y_prob, thresh, k):
    y_pred = (y_prob >= thresh).astype(int)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    pos = np.sum(y_true == 1)
    return float((k * fn + fp) / max(k * pos, 1))


def bootstrap_cost_ci(y_true, y_prob, thresh, k, n_boot=1000):
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    costs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        costs.append(normalized_cost(y_true[idx], y_prob[idx], thresh, k))
    return float(np.percentile(costs, 2.5)), float(np.percentile(costs, 97.5))


def build_classifiers(best_params, X_train, y_train_bin, refit_only=False):
    rf_p = best_params.get("RandomForest", {})
    rf = RandomForestClassifier(
        n_estimators=rf_p.get("n_estimators", 100),
        max_depth=rf_p.get("max_depth", 15),
        min_samples_leaf=rf_p.get("min_samples_leaf", 5),
        random_state=SEED, n_jobs=-1
    )

    xgb_p = best_params.get("XGBoost", {})
    xg = xgb.XGBClassifier(
        n_estimators=xgb_p.get("n_estimators", 200),
        max_depth=xgb_p.get("max_depth", 4),
        learning_rate=xgb_p.get("learning_rate", 0.1),
        subsample=0.8, random_state=SEED, n_jobs=-1, eval_metric="logloss", verbosity=0
    )

    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED))
    ])
    if refit_only and "LogisticRegression" in best_params:
        lr_pipe.set_params(**best_params["LogisticRegression"])
    else:
        gs = GridSearchCV(
            lr_pipe, {"model__C": [0.1, 1.0, 10.0]},
            cv=3, scoring="average_precision", n_jobs=-1, refit=True
        )
        gs.fit(X_train, y_train_bin)
        lr_pipe = gs.best_estimator_
        best_params["LogisticRegression"] = gs.best_params_
        with open("outputs/best_params.json", "w") as f:
            json.dump(best_params, f, indent=2)

    return {"RandomForest": rf, "XGBoost": xg, "LogisticRegression": lr_pipe}


def run_label_regime(label_name, cutoff, X_train, y_train_cont, X_test, y_test_cont, best_params, refit_only, make_plots=True):
    y_train = (y_train_cont >= cutoff).astype(int)
    y_test = (y_test_cont >= cutoff).astype(int)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    clfs = build_classifiers(best_params, X_train, y_train, refit_only=refit_only)
    rows = []
    pr_data = {}
    cost_curves = {}
    opt_thresh_vs_k = {}
    rel_data = {}

    for name, clf in clfs.items():
        oof_prob = cross_val_predict(clf, X_train, y_train, cv=cv5, method="predict_proba", n_jobs=-1)[:, 1]
        clf.fit(X_train, y_train)
        test_prob = clf.predict_proba(X_test)[:, 1]

        ece, slope, prob_true, prob_pred = compute_ece_and_slope(y_test, test_prob)
        cal_triggered = bool(ece > 0.05 or slope < 0.7 or slope > 1.3)

        variants = [("uncalibrated", oof_prob, test_prob, ece, slope, prob_true, prob_pred)]
        if cal_triggered:
            cal_clf = CalibratedClassifierCV(clf, method="isotonic", cv=5)
            oof_cal = cross_val_predict(cal_clf, X_train, y_train, cv=cv5, method="predict_proba", n_jobs=-1)[:, 1]
            cal_clf.fit(X_train, y_train)
            test_cal = cal_clf.predict_proba(X_test)[:, 1]
            ece_c, slope_c, pt_c, pp_c = compute_ece_and_slope(y_test, test_cal)
            variants.append(("calibrated", oof_cal, test_cal, ece_c, slope_c, pt_c, pp_c))

        for var_name, oof_p, test_p, v_ece, v_slope, v_pt, v_pp in variants:
            auc_pr = float(average_precision_score(y_test, test_p))
            auc_roc = float(roc_auc_score(y_test, test_p))
            brier = float(brier_score_loss(y_test, test_p))
            f1_05 = float(f1_score(y_test, (test_p >= 0.5).astype(int)))
            cost_05 = normalized_cost(y_test, test_p, 0.5, PRIMARY_K)

            # Optimal threshold on OOF for each k
            opt_k_map = {}
            for k in K_VALUES:
                oof_costs = [normalized_cost(y_train, oof_p, t, k) for t in THRESHOLDS]
                opt_k_map[k] = float(THRESHOLDS[int(np.argmin(oof_costs))])

            opt_t = opt_k_map[PRIMARY_K]
            y_pred_opt = (test_p >= opt_t).astype(int)
            prec_opt = float(precision_score(y_test, y_pred_opt, zero_division=0))
            rec_opt = float(recall_score(y_test, y_pred_opt, zero_division=0))
            f1_opt = float(f1_score(y_test, y_pred_opt, zero_division=0))
            cost_opt = normalized_cost(y_test, test_p, opt_t, PRIMARY_K)
            ci_lo, ci_hi = bootstrap_cost_ci(y_test, test_p, opt_t, PRIMARY_K)
            pct_red = float(100.0 * (cost_05 - cost_opt) / max(cost_05, 1e-12))

            rows.append({
                "label": label_name,
                "model": name,
                "variant": var_name,
                "cal_triggered": cal_triggered,
                "ece": v_ece,
                "cal_slope": v_slope,
                "auc_pr": auc_pr,
                "auc_roc": auc_roc,
                "brier": brier,
                "f1_at_05": f1_05,
                "cost_at_05": cost_05,
                "opt_threshold_k5": opt_t,
                "precision_opt": prec_opt,
                "recall_opt": rec_opt,
                "f1_opt": f1_opt,
                "cost_opt_k5": cost_opt,
                "cost_opt_ci_lo": ci_lo,
                "cost_opt_ci_hi": ci_hi,
                "pct_cost_reduction_vs_05": pct_red,
            })

            if var_name == "uncalibrated":
                pr_data[name] = (precision_recall_curve(y_test, test_p), auc_pr)
                cost_curves[name] = [normalized_cost(y_test, test_p, t, PRIMARY_K) for t in THRESHOLDS]
                opt_thresh_vs_k[name] = [opt_k_map[k] for k in K_VALUES]
                rel_data[name] = (v_pp, v_pt, v_ece)

        print(f"[DONE] {label_name} | {name}: AUC-PR={auc_pr:.4f}, opt_t={opt_t:.2f}, cost_opt={cost_opt:.4f}")

    if make_plots:
        palette = sns.color_palette("colorblind")
        plt.rcParams.update({"font.size": 9})

        # Fig 3: PR Curves
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        for idx, (m_name, ((prec, rec, _), ap)) in enumerate(pr_data.items()):
            ax.plot(rec, prec, label=f"{m_name} (AUC-PR = {ap:.3f})", color=palette[idx], lw=2)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curves (80th Percentile High-Risk)")
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("outputs/figures/pr_curves.png", dpi=300)
        fig.savefig("outputs/figures/pr_curves.pdf")
        plt.close(fig)

        # Fig 4: Normalized expected cost vs threshold (k=5)
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        for idx, (m_name, c_vals) in enumerate(cost_curves.items()):
            ax.plot(THRESHOLDS, c_vals, label=m_name, color=palette[idx], lw=2)
        ax.axvline(0.5, color="gray", linestyle="--", lw=1, label="Default t = 0.50")
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Normalized Expected Cost (k = 5)")
        ax.set_title("Normalized Expected Cost vs. Threshold (FN = 5 x FP)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("outputs/figures/cost_curve.png", dpi=300)
        fig.savefig("outputs/figures/cost_curve.pdf")
        plt.close(fig)

        # Fig 5: Optimal threshold vs k
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for idx, (m_name, t_vals) in enumerate(opt_thresh_vs_k.items()):
            ax.plot(K_VALUES, t_vals, marker="o", label=m_name, color=palette[idx], lw=2)
        ax.set_xlabel("Cost Ratio k (FN / FP)")
        ax.set_ylabel("Optimal Decision Threshold (OOF)")
        ax.set_title("Optimal Decision Threshold vs. Cost Ratio k")
        ax.set_xticks(K_VALUES)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("outputs/figures/threshold_vs_k.png", dpi=300)
        fig.savefig("outputs/figures/threshold_vs_k.pdf")
        plt.close(fig)

        # Supplementary: Reliability diagram
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        for idx, (m_name, (pp, pt, ece_v)) in enumerate(rel_data.items()):
            ax.plot(pp, pt, marker="s", label=f"{m_name} (ECE={ece_v:.3f})", color=palette[idx], lw=1.8)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Reliability Diagram (80th Percentile High-Risk)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("outputs/figures/reliability.png", dpi=300)
        fig.savefig("outputs/figures/reliability.pdf")
        plt.close(fig)

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit-only", action="store_true")
    parser.add_argument("--out-csv", default="outputs/threshold_results.csv")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs("outputs/figures", exist_ok=True)
    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]

    X_train, y_train_cont = train_df[features].values, train_df[TARGET].values
    X_test, y_test_cont = test_df[features].values, test_df[TARGET].values

    with open("outputs/best_params.json", "r") as f:
        best_params = json.load(f)

    p80 = float(np.percentile(y_train_cont, 80))
    med = float(np.median(y_train_cont))

    rows_p80 = run_label_regime("p80", p80, X_train, y_train_cont, X_test, y_test_cont, best_params, args.refit_only, make_plots=(not args.refit_only))
    rows_med = run_label_regime("median", med, X_train, y_train_cont, X_test, y_test_cont, best_params, args.refit_only, make_plots=False)

    df_out = pd.DataFrame(rows_p80 + rows_med)
    df_out.to_csv(args.out_csv, index=False)
    print(f"Phase 4 complete in {round(time.time() - t0, 2)}s.")


if __name__ == "__main__":
    main()
