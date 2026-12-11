import argparse
import itertools
import json
import os
import time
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


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def pairwise_metrics(mean_abs_matrix, features):
    # mean_abs_matrix: (n_resamples, n_features)
    n_res = mean_abs_matrix.shape[0]
    rhos, taus, j5s = [], [], []
    for i, j in itertools.combinations(range(n_res), 2):
        v1, v2 = mean_abs_matrix[i], mean_abs_matrix[j]
        rhos.append(spearmanr(v1, v2)[0])
        taus.append(kendalltau(v1, v2)[0])
        top5_1 = [features[k] for k in np.argsort(-v1)[:5]]
        top5_2 = [features[k] for k in np.argsort(-v2)[:5]]
        j5s.append(jaccard(top5_1, top5_2))
    return {
        "spearman_mean": float(np.mean(rhos)),
        "spearman_std": float(np.std(rhos)),
        "kendall_mean": float(np.mean(taus)),
        "kendall_std": float(np.std(taus)),
        "top5_jaccard_mean": float(np.mean(j5s)),
        "top5_jaccard_std": float(np.std(j5s)),
    }


def near_tie_overlap_fraction(sv_matrix, n_boot=1000):
    # sv_matrix: (n_eval, n_features)
    abs_sv = np.abs(sv_matrix)
    n_rows, n_feat = abs_sv.shape
    rng = np.random.default_rng(SEED)
    boot_means = np.zeros((n_boot, n_feat))
    for b in range(n_boot):
        idx = rng.integers(0, n_rows, size=n_rows)
        boot_means[b] = abs_sv[idx].mean(axis=0)
    ci_lo = np.percentile(boot_means, 2.5, axis=0)
    ci_hi = np.percentile(boot_means, 97.5, axis=0)
    point = abs_sv.mean(axis=0)
    order = np.argsort(-point)
    overlaps = 0
    for k in range(n_feat - 1):
        i1, i2 = order[k], order[k + 1]
        if ci_lo[i1] <= ci_hi[i2]:
            overlaps += 1
    return overlaps / (n_feat - 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs("outputs/figures", exist_ok=True)

    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]

    X_train, y_train = train_df[features].values, train_df[TARGET].values
    X_test = test_df[features].values

    with open("outputs/shap_config.json", "r") as f:
        shap_cfg = json.load(f)
    eval_idx = np.load("outputs/shap_eval_idx.npy")[:shap_cfg["stability_eval_n"]]
    X_eval = X_test[eval_idx]
    bg_idx = np.load("outputs/shap_bg_idx.npy")[:shap_cfg["bg_n"]]
    X_bg = X_train[bg_idx]
    pert = shap_cfg["stability_perturbation"]

    rf_ckpt = "outputs/stability_rf_mean_abs.csv"
    xgb_ckpt = "outputs/stability_xgb_mean_abs.csv"

    if os.path.exists(rf_ckpt) and not args.force:
        rf_df = pd.read_csv(rf_ckpt)
    else:
        rf_df = pd.DataFrame(columns=["seed"] + features)

    if os.path.exists(xgb_ckpt) and not args.force:
        xgb_df = pd.read_csv(xgb_ckpt)
    else:
        xgb_df = pd.DataFrame(columns=["seed"] + features)

    seeds = list(range(42, 52))
    for s in seeds:
        done_rf = s in rf_df["seed"].values
        done_xgb = s in xgb_df["seed"].values
        if done_rf and done_xgb:
            print(f"[SKIP] seed={s} already checkpointed.")
            continue

        rng = np.random.default_rng(s)
        sub_idx = rng.choice(len(X_train), size=int(0.8 * len(X_train)), replace=False)
        Xs, ys = X_train[sub_idx], y_train[sub_idx]

        if not done_rf:
            rf = RandomForestRegressor(
                n_estimators=100, max_depth=15, min_samples_leaf=5,
                random_state=SEED, n_jobs=-1
            )
            rf.fit(Xs, ys)
            exp_rf = shap.TreeExplainer(
                rf, data=(X_bg if pert == "interventional" else None),
                feature_perturbation=pert
            )
            sv_rf = exp_rf.shap_values(X_eval, check_additivity=False)
            row_rf = {"seed": s}
            for k, feat in enumerate(features):
                row_rf[feat] = float(np.mean(np.abs(sv_rf[:, k])))
            rf_df = pd.concat([rf_df, pd.DataFrame([row_rf])], ignore_index=True)
            rf_df.to_csv(rf_ckpt, index=False)

        if not done_xgb:
            xg = xgb.XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0
            )
            xg.fit(Xs, ys)
            exp_xgb = shap.TreeExplainer(
                xg, data=(X_bg if pert == "interventional" else None),
                feature_perturbation=pert
            )
            sv_xgb = exp_xgb.shap_values(X_eval, check_additivity=False)
            row_xgb = {"seed": s}
            for k, feat in enumerate(features):
                row_xgb[feat] = float(np.mean(np.abs(sv_xgb[:, k])))
            xgb_df = pd.concat([xgb_df, pd.DataFrame([row_xgb])], ignore_index=True)
            xgb_df.to_csv(xgb_ckpt, index=False)

        print(f"[DONE] resample seed={s}")

    rf_mat = rf_df[features].astype(float).values
    xgb_mat = xgb_df[features].astype(float).values

    rf_stats = pairwise_metrics(rf_mat, features)
    xgb_stats = pairwise_metrics(xgb_mat, features)

    # Near-tie CI overlap from Phase 2 SHAP matrices
    sv_rf_p2 = np.load("outputs/sv_rf.npy")
    sv_xgb_p2 = np.load("outputs/sv_xgb.npy")
    rf_stats["near_tie_ci_overlap_frac"] = float(near_tie_overlap_fraction(sv_rf_p2))
    xgb_stats["near_tie_ci_overlap_frac"] = float(near_tie_overlap_fraction(sv_xgb_p2))

    summary = {"RF": rf_stats, "XGB": xgb_stats, "elapsed_sec": round(time.time() - t0, 2)}
    with open("outputs/stability_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Stability summary:", json.dumps(summary, indent=2))

    # Per-feature rank table
    rf_ranks = np.argsort(np.argsort(-rf_mat, axis=1), axis=1) + 1
    xgb_ranks = np.argsort(np.argsort(-xgb_mat, axis=1), axis=1) + 1

    stab_table = pd.DataFrame({
        "feature": features,
        "rf_rank_mean": rf_ranks.mean(axis=0),
        "rf_rank_std": rf_ranks.std(axis=0),
        "xgb_rank_mean": xgb_ranks.mean(axis=0),
        "xgb_rank_std": xgb_ranks.std(axis=0),
    }).sort_values("xgb_rank_mean")
    stab_table.to_csv("outputs/stability_table.csv", index=False)

    # Fig 2: Stability heatmap (rank across 10 resamples for RF and XGB)
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    order_feats = stab_table["feature"].tolist()
    feat_idx = [features.index(f) for f in order_feats]

    sns.heatmap(
        rf_ranks[:, feat_idx].T, annot=True, fmt="d", annot_kws={"size": 7.5}, cmap="viridis",
        yticklabels=order_feats, xticklabels=[f"R{i+1}" for i in range(len(seeds))],
        ax=axes[0], cbar_kws={"label": "Rank (1 = most important, darker)"}
    )
    axes[0].set_title("Random Forest Rank Stability")
    axes[0].set_xlabel("Resample")

    sns.heatmap(
        xgb_ranks[:, feat_idx].T, annot=True, fmt="d", annot_kws={"size": 7.5}, cmap="viridis",
        yticklabels=order_feats, xticklabels=[f"R{i+1}" for i in range(len(seeds))],
        ax=axes[1], cbar_kws={"label": "Rank (1 = most important, darker)"}
    )
    axes[1].set_title("XGBoost Rank Stability")
    axes[1].set_xlabel("Resample")

    fig.tight_layout()
    fig.savefig("outputs/figures/stability_heatmap.png", dpi=300)
    fig.savefig("outputs/figures/stability_heatmap.pdf")
    plt.close(fig)
    print(f"Phase 3 complete in {summary['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
