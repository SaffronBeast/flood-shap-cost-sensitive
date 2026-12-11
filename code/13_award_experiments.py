import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, root_mean_squared_error
import xgboost as xgb
import lightgbm as lgb

SEED = 42
TARGET = "FloodProbability"


def run_nonlinear_3scenarios():
    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]
    X_train = train_df[features].values
    X_test = test_df[features].values
    rng = np.random.default_rng(SEED)

    def lin_base(X):
        return 0.1 * X[:, :10].sum(axis=1)

    scenarios = {
        "A_Mild": lambda X: lin_base(X) + 0.05 * (X[:, 0] - 5.0) ** 2,
        "B_Moderate": lambda X: lin_base(X) + 0.35 * (X[:, 0] - 5.0) * (X[:, 1] - 5.0) + 0.25 * (X[:, 2] - 5.0) * (X[:, 3] - 5.0),
        "C_Strong": lambda X: 0.4 * (X[:, 0] - 5.0) * (X[:, 1] - 5.0) + 1.5 * np.maximum(X[:, 2] - 6.0, 0.0) + 0.3 * (X[:, 3] - 5.0) ** 2 + 0.2 * X[:, 4],
    }

    rows = []
    for sc_name, fn in scenarios.items():
        y_tr = fn(X_train) + rng.normal(0, 0.5, size=len(X_train))
        y_te = fn(X_test) + rng.normal(0, 0.5, size=len(X_test))
        models = {
            "MeanBaseline": DummyRegressor(strategy="mean"),
            "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=SEED))]),
            "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
            "XGBoost": xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0),
            "LightGBM": lgb.LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=SEED, n_jobs=-1, verbose=-1),
        }
        for m_name, m in models.items():
            m.fit(X_train, y_tr)
            preds = m.predict(X_test)
            rows.append({"scenario": sc_name, "model": m_name, "test_r2": float(r2_score(y_te, preds)), "test_rmse": float(root_mean_squared_error(y_te, preds))})
        print(f"[DONE] Nonlinear scenario {sc_name}")

    df_nl = pd.DataFrame(rows)
    df_nl.to_csv("outputs/nonlinear_3scenarios.csv", index=False)

    # Fig 9: Crossover plot
    palette = sns.color_palette("colorblind")
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sc_order = ["A_Mild", "B_Moderate", "C_Strong"]
    sc_labels = ["Scenario A\n(Mild)", "Scenario B\n(Moderate)", "Scenario C\n(Strong)"]
    for idx, m_name in enumerate(["Ridge", "RandomForest", "XGBoost", "LightGBM"]):
        vals = [df_nl[(df_nl["scenario"] == s) & (df_nl["model"] == m_name)]["test_r2"].values[0] for s in sc_order]
        ax.plot(range(3), vals, marker="o", lw=2, label=m_name, color=palette[idx])
    ax.set_xticks(range(3))
    ax.set_xticklabels(sc_labels)
    ax.set_ylabel("Test $R^2$")
    ax.set_title("Model Performance Across Nonlinearity Regimes")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("outputs/figures/nonlinear_crossover.png", dpi=300)
    fig.savefig("outputs/figures/nonlinear_crossover.pdf")
    plt.close(fig)


def run_500k_check():
    raw_df = pd.read_csv("data/train.csv")
    if "id" in raw_df.columns:
        raw_df = raw_df.drop(columns=["id"])
    df500 = raw_df.sample(n=500_000, random_state=SEED).reset_index(drop=True)
    features = [c for c in df500.columns if c != TARGET]
    train_df, test_df = train_test_split(df500, test_size=0.2, random_state=SEED)
    X_train, y_train = train_df[features].values, train_df[TARGET].values
    X_test, y_test = test_df[features].values, test_df[TARGET].values

    with open("outputs/best_params.json") as f:
        bp = json.load(f)

    models = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=bp["Ridge"]["model__alpha"], random_state=SEED))]),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=bp["XGBoost"]["n_estimators"], max_depth=bp["XGBoost"]["max_depth"], learning_rate=bp["XGBoost"]["learning_rate"], subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=bp["LightGBM"]["n_estimators"], num_leaves=bp["LightGBM"]["num_leaves"], learning_rate=bp["LightGBM"]["learning_rate"], random_state=SEED, n_jobs=-1, verbose=-1),
    }
    rows = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        rows.append({"model": name, "test_r2_500k": float(r2_score(y_test, preds))})
    pd.DataFrame(rows).to_csv("outputs/subsample_500k_results.csv", index=False)
    print("500k subsample results saved.")


def make_eda_and_trajectory_figures():
    df = pd.read_csv("data/flood_50k.csv")
    features = [c for c in df.columns if c != TARGET]
    palette = sns.color_palette("colorblind")
    plt.rcParams.update({"font.size": 9})

    # Fig Ia: Target distribution with quantile markers
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    sns.histplot(df[TARGET], bins=40, kde=True, color=palette[0], ax=ax)
    for q, lbl, col in [(0.5, "Median", "black"), (0.8, "80th pct", "red"), (0.9, "90th pct", "darkred")]:
        v = np.percentile(df[TARGET], q * 100)
        ax.axvline(v, color=col, linestyle="--", lw=1.5, label=f"{lbl} ({v:.3f})")
    ax.set_xlabel("FloodProbability")
    ax.set_ylabel("Count")
    ax.set_title("Target Distribution with Risk Quantile Thresholds")
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/figures/target_distribution.png", dpi=300)
    fig.savefig("outputs/figures/target_distribution.pdf")
    plt.close(fig)

    # Fig 2a: Rank-trajectory plot for top-8 features (XGB across 10 resamples)
    xgb_df = pd.read_csv("outputs/stability_xgb_mean_abs.csv")
    xgb_mat = xgb_df[features].astype(float).values
    xgb_ranks = np.argsort(np.argsort(-xgb_mat, axis=1), axis=1) + 1
    mean_ranks = xgb_ranks.mean(axis=0)
    top8_idx = np.argsort(mean_ranks)[:8]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, f_idx in enumerate(top8_idx):
        ax.plot(range(1, 11), xgb_ranks[:, f_idx], marker="o", lw=1.6, label=features[f_idx])
    ax.invert_yaxis()
    ax.set_xticks(range(1, 11))
    ax.set_xticklabels([f"R{i}" for i in range(1, 11)])
    ax.set_ylabel("Importance Rank (1 = highest)")
    ax.set_xlabel("Training Resample")
    ax.set_title("XGBoost Top-8 Feature Rank Trajectories Across 10 Resamples")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig("outputs/figures/rank_trajectories.png", dpi=300)
    fig.savefig("outputs/figures/rank_trajectories.pdf")
    plt.close(fig)
    print("Saved target_distribution.pdf and rank_trajectories.pdf")


if __name__ == "__main__":
    t0 = time.time()
    run_nonlinear_3scenarios()
    run_500k_check()
    make_eda_and_trajectory_figures()
    print(f"Award experiments complete in {round(time.time() - t0, 2)}s.")
