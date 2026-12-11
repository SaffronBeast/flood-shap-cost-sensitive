import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold, train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline

SEED = 42
EXPECTED_PREDICTORS = [
    "MonsoonIntensity", "TopographyDrainage", "RiverManagement", "Deforestation",
    "Urbanization", "ClimateChange", "DamsQuality", "Siltation",
    "AgriculturalPractices", "Encroachments", "IneffectiveDisasterPreparedness",
    "DrainageSystems", "CoastalVulnerability", "Landslides", "Watersheds",
    "DeterioratingInfrastructure", "PopulationScore", "WetlandLoss",
    "InadequatePlanning", "PoliticalFactors"
]
TARGET = "FloodProbability"

def main():
    t0 = time.time()
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    raw_path = "data/train.csv"
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Dataset not found at {raw_path}")

    df = pd.read_csv(raw_path)
    raw_shape = list(df.shape)
    print(f"Raw shape: {raw_shape}")

    # Subsample if ~1.1M rows
    subsampled = False
    if len(df) > 100_000:
        df = df.sample(n=50_000, random_state=SEED).reset_index(drop=True)
        subsampled = True
        print(f"Subsampled to 50,000 rows (seed={SEED}).")

    # Drop id if present
    dropped_id = False
    if "id" in df.columns:
        df = df.drop(columns=["id"])
        dropped_id = True
        print("Dropped 'id' column.")

    # Check duplicates
    n_dups = int(df.duplicated().sum())
    if n_dups > 0:
        df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicates found and dropped: {n_dups}")

    # Spatial/temporal check
    spatial_temporal_keywords = ["latitude", "longitude", "region", "time", "date", "year", "month", "day", "coord"]
    st_cols = [c for c in df.columns if any(k in c.lower() for k in spatial_temporal_keywords)]
    assert len(st_cols) == 0, f"Unexpected spatial/temporal columns: {st_cols}"
    print("Confirmed: No latitude, longitude, region, or time columns present.")

    # Assert exactly 20 numeric predictors + 1 target
    expected_cols = set(EXPECTED_PREDICTORS + [TARGET])
    actual_cols = set(df.columns)
    assert actual_cols == expected_cols, f"Column mismatch! Missing: {expected_cols - actual_cols}, Extra: {actual_cols - expected_cols}"
    assert len(df.columns) == 21, f"Expected 21 columns, got {len(df.columns)}"

    # Dtype check
    for col in EXPECTED_PREDICTORS + [TARGET]:
        assert pd.api.types.is_numeric_dtype(df[col]), f"Column {col} is not numeric: {df[col].dtype}"
    print("Confirmed: Exactly 20 numeric predictors + 1 numeric target (FloodProbability).")

    # Missing values
    n_missing = int(df.isna().sum().sum())
    print(f"Total missing values: {n_missing}")

    # Ordinal-feature check (<= 10 unique values)
    ordinal_features = {}
    for col in EXPECTED_PREDICTORS:
        n_uniq = int(df[col].nunique())
        if n_uniq <= 10:
            ordinal_features[col] = n_uniq
    print(f"Ordinal/score features (<=10 unique values): {len(ordinal_features)}/{len(EXPECTED_PREDICTORS)}")

    # Save fixed 50k dataset and 80/20 train/test split
    df.to_csv("data/flood_50k.csv", index=False)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED)
    train_df.to_csv("data/train_split.csv", index=False)
    test_df.to_csv("data/test_split.csv", index=False)
    print(f"Saved train_split.csv ({len(train_df)} rows) and test_split.csv ({len(test_df)} rows).")

    # Linearity check on TRAIN only (5-fold CV R^2)
    X_train = train_df[EXPECTED_PREDICTORS].values
    y_train = train_df[TARGET].values
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
    ols_r2 = cross_val_score(ols_pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)

    inter_pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ("scaler", StandardScaler()),
        ("lr", LinearRegression())
    ])
    inter_r2 = cross_val_score(inter_pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)

    ols_mean, ols_std = float(ols_r2.mean()), float(ols_r2.std())
    inter_mean, inter_std = float(inter_r2.mean()), float(inter_r2.std())
    delta_r2 = inter_mean - ols_mean
    is_near_linear = bool(delta_r2 < 0.01)
    print(f"Linearity check (TRAIN 5-fold CV R2): OLS={ols_mean:.5f}+/-{ols_std:.5f}, OLS+Interactions={inter_mean:.5f}+/-{inter_std:.5f}, Delta={delta_r2:.5f}, near_linear={is_near_linear}")

    # EDA Figures
    palette = sns.color_palette("colorblind")
    plt.rcParams.update({"font.size": 9})

    # 1. Target histogram
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df[TARGET], bins=40, kde=True, color=palette[0], ax=ax)
    ax.set_xlabel("FloodProbability")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of FloodProbability (n = {:,})".format(len(df)))
    fig.tight_layout()
    fig.savefig("outputs/figures/target_histogram.png", dpi=300)
    fig.savefig("outputs/figures/target_histogram.pdf")
    plt.close(fig)

    # 2. Correlation heatmap
    corr = df[EXPECTED_PREDICTORS + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature and Target Correlation Matrix")
    fig.tight_layout()
    fig.savefig("outputs/figures/correlation_heatmap.png", dpi=300)
    fig.savefig("outputs/figures/correlation_heatmap.pdf")
    plt.close(fig)

    summary = {
        "raw_shape": raw_shape,
        "subsampled": subsampled,
        "final_shape": list(df.shape),
        "dropped_id": dropped_id,
        "duplicates_dropped": n_dups,
        "missing_values": n_missing,
        "n_predictors": len(EXPECTED_PREDICTORS),
        "spatial_temporal_columns": st_cols,
        "ordinal_features_count": len(ordinal_features),
        "ordinal_features": ordinal_features,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "target_mean": float(df[TARGET].mean()),
        "target_std": float(df[TARGET].std()),
        "target_min": float(df[TARGET].min()),
        "target_max": float(df[TARGET].max()),
        "target_median": float(df[TARGET].median()),
        "target_p80_train": float(np.percentile(y_train, 80)),
        "target_median_train": float(np.median(y_train)),
        "linearity_ols_cv_r2_mean": ols_mean,
        "linearity_ols_cv_r2_std": ols_std,
        "linearity_inter_cv_r2_mean": inter_mean,
        "linearity_inter_cv_r2_std": inter_std,
        "linearity_delta_r2": delta_r2,
        "is_near_linear": is_near_linear,
        "elapsed_sec": round(time.time() - t0, 2)
    }
    with open("outputs/preflight_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Phase 0 complete in {summary['elapsed_sec']}s.")

if __name__ == "__main__":
    main()
