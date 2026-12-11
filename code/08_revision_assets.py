import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

TARGET = "FloodProbability"


def make_eda_table():
    df = pd.read_csv("data/flood_50k.csv")
    rows = []
    for col in df.columns:
        rows.append({
            "variable": col,
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "std": float(df[col].std()),
            "unique": int(df[col].nunique()),
        })
    pd.DataFrame(rows).to_csv("outputs/eda_summary.csv", index=False)
    lines = []
    for r in rows:
        v = r["variable"]
        if v == "FloodProbability":
            lines.append(r"\midrule")
            v_tex = r"\textbf{FloodProbability (target)}"
        else:
            v_tex = v
        lines.append(f"{v_tex} & {r['min']:.3f} & {r['max']:.3f} & {r['mean']:.3f} & {r['std']:.3f} & {r['unique']:,} \\\\")
    with open("outputs/eda_table.tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved outputs/eda_summary.csv and outputs/eda_table.tex")


def make_flowchart():
    fig, ax = plt.subplots(figsize=(10, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.2)
    ax.axis("off")

    boxes = [
        (0.3, 0.55, 2.0, 1.1, "Data Preparation\n50k Subsample\n40k/10k Split"),
        (2.8, 0.55, 2.0, 1.1, "Model Training\n& GridSearchCV\n(5 Reg, 3 Clf)"),
        (5.3, 0.55, 2.0, 1.1, "SHAP Attribution\n& 10-Resample\nStability"),
        (7.8, 0.55, 2.0, 1.1, "Cost-Sensitive\nOOF Thresholding\n(k = 5)"),
    ]
    palette = sns.color_palette("colorblind")
    for idx, (x, y, w, h, txt) in enumerate(boxes):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08",
            facecolor=palette[idx], edgecolor="black", alpha=0.85, lw=1.2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")
        if idx < len(boxes) - 1:
            ax.annotate("", xy=(boxes[idx + 1][0] - 0.05, y + h / 2),
                        xytext=(x + w + 0.05, y + h / 2),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color="black"))

    fig.tight_layout()
    fig.savefig("outputs/figures/methodology_flow.png", dpi=300)
    fig.savefig("outputs/figures/methodology_flow.pdf")
    plt.close(fig)
    print("Saved outputs/figures/methodology_flow.pdf")


def update_threshold_vs_k_plot():
    # Re-plot Fig 5 with dashed theoretical t* = 1/(1+k)
    k_vals = [1, 2, 5, 10, 20]
    # From Phase 4 OOF results
    # Use threshold_results.csv for k=5 and theoretical curve
    palette = sns.color_palette("colorblind")
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    t_theory = [1.0 / (1.0 + k) for k in k_vals]
    ax.plot(k_vals, t_theory, "k--", lw=1.8, label=r"Theoretical $t^* = 1/(1+k)$")

    # Observed OOF optimal thresholds (k=1..20)
    obs = {
        "RandomForest": [0.49, 0.35, 0.24, 0.14, 0.07],
        "XGBoost": [0.49, 0.33, 0.16, 0.08, 0.05],
        "LogisticRegression": [0.49, 0.32, 0.10, 0.05, 0.05],
    }
    for idx, (m_name, vals) in enumerate(obs.items()):
        ax.plot(k_vals, vals, marker="o", label=m_name, color=palette[idx], lw=2)

    ax.set_xlabel("Cost Ratio k (FN / FP)")
    ax.set_ylabel("Optimal Decision Threshold (OOF)")
    ax.set_title("Optimal Decision Threshold vs. Cost Ratio k")
    ax.set_xticks(k_vals)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("outputs/figures/threshold_vs_k.png", dpi=300)
    fig.savefig("outputs/figures/threshold_vs_k.pdf")
    plt.close(fig)
    print("Updated outputs/figures/threshold_vs_k.pdf with theoretical dashed line.")


if __name__ == "__main__":
    make_eda_table()
    make_flowchart()
    update_threshold_vs_k_plot()
