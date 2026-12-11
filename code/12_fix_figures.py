import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

TARGET = "FloodProbability"


def fix_fig2_shap():
    rank_df = pd.read_csv("outputs/shap_rankings.csv")
    palette = sns.color_palette("colorblind")
    plt.rcParams.update({"font.size": 8.5})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    rf_top10 = rank_df.sort_values("rf_mean_abs_shap", ascending=False).head(10).iloc[::-1]
    xgb_top10 = rank_df.sort_values("xgb_mean_abs_shap", ascending=False).head(10).iloc[::-1]

    axes[0].barh(rf_top10["feature"], rf_top10["rf_mean_abs_shap"], color=palette[0])
    axes[0].set_title("Random Forest: Top-10 Mean |SHAP|")
    axes[0].set_xlabel("Mean |SHAP value|")

    axes[1].barh(xgb_top10["feature"], xgb_top10["xgb_mean_abs_shap"], color=palette[1])
    axes[1].set_title("XGBoost: Top-10 Mean |SHAP|")
    axes[1].set_xlabel("Mean |SHAP value|")

    fig.tight_layout()
    fig.subplots_adjust(left=0.28, wspace=0.55)
    fig.savefig("outputs/figures/shap_top10_comparison.png", dpi=300)
    fig.savefig("outputs/figures/shap_top10_comparison.pdf")
    plt.close(fig)
    print("Fixed Fig 2 (shap_top10_comparison).")


def fix_fig3_stability():
    rf_df = pd.read_csv("outputs/stability_rf_mean_abs.csv")
    xgb_df = pd.read_csv("outputs/stability_xgb_mean_abs.csv")
    stab_table = pd.read_csv("outputs/stability_table.csv")
    features = [c for c in rf_df.columns if c != "seed"]

    rf_mat = rf_df[features].astype(float).values
    xgb_mat = xgb_df[features].astype(float).values
    rf_ranks = np.argsort(np.argsort(-rf_mat, axis=1), axis=1) + 1
    xgb_ranks = np.argsort(np.argsort(-xgb_mat, axis=1), axis=1) + 1

    order_feats = stab_table["feature"].tolist()
    feat_idx = [features.index(f) for f in order_feats]

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    sns.heatmap(
        rf_ranks[:, feat_idx].T, annot=True, fmt="d", annot_kws={"size": 7.5}, cmap="viridis",
        yticklabels=order_feats, xticklabels=[f"R{i+1}" for i in range(len(rf_df))],
        ax=axes[0], cbar_kws={"label": "Rank (1 = most important, darker)"}
    )
    axes[0].set_title("RF", fontsize=11, pad=8)
    axes[0].set_xlabel("Resample")

    sns.heatmap(
        xgb_ranks[:, feat_idx].T, annot=True, fmt="d", annot_kws={"size": 7.5}, cmap="viridis",
        yticklabels=order_feats, xticklabels=[f"R{i+1}" for i in range(len(xgb_df))],
        ax=axes[1], cbar_kws={"label": "Rank (1 = most important, darker)"}
    )
    axes[1].set_title("XGB", fontsize=11, pad=8)
    axes[1].set_xlabel("Resample")

    fig.tight_layout()
    fig.savefig("outputs/figures/stability_heatmap.png", dpi=300)
    fig.savefig("outputs/figures/stability_heatmap.pdf")
    plt.close(fig)
    print("Fixed Fig 3 (stability_heatmap).")


if __name__ == "__main__":
    fix_fig2_shap()
    fix_fig3_stability()
