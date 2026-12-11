import json
import time
import joblib
import numpy as np
import pandas as pd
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


def run_nonlinear_sim():
    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]
    X_train = train_df[features].values
    X_test = test_df[features].values

    # Controlled nonlinear DGP: pairwise interaction + threshold + quadratic
    def f_nl(X):
        return (
            0.4 * (X[:, 0] - 5.0) * (X[:, 1] - 5.0)
            + 1.5 * np.maximum(X[:, 2] - 6.0, 0.0)
            + 0.3 * (X[:, 3] - 5.0) ** 2
            + 0.2 * X[:, 4]
        )

    rng = np.random.default_rng(SEED)
    y_train = f_nl(X_train) + rng.normal(0, 0.5, size=len(X_train))
    y_test = f_nl(X_test) + rng.normal(0, 0.5, size=len(X_test))

    models = {
        "MeanBaseline": DummyRegressor(strategy="mean"),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=SEED))]),
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=300, num_leaves=31, learning_rate=0.05, random_state=SEED, n_jobs=-1, verbose=-1),
    }

    rows = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        rows.append({
            "model": name,
            "test_r2": float(r2_score(y_test, preds)),
            "test_rmse": float(root_mean_squared_error(y_test, preds)),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv("outputs/nonlinear_sim_results.csv", index=False)
    print("Nonlinear simulation results:")
    print(df_out.to_string(index=False))


def run_200k_check():
    raw_df = pd.read_csv("data/train.csv")
    if "id" in raw_df.columns:
        raw_df = raw_df.drop(columns=["id"])
    df200 = raw_df.sample(n=200_000, random_state=SEED).reset_index(drop=True)
    features = [c for c in df200.columns if c != TARGET]
    train_df, test_df = train_test_split(df200, test_size=0.2, random_state=SEED)
    X_train, y_train = train_df[features].values, train_df[TARGET].values
    X_test, y_test = test_df[features].values, test_df[TARGET].values

    with open("outputs/best_params.json") as f:
        bp = json.load(f)

    models = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=bp["Ridge"]["model__alpha"], random_state=SEED))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_leaf=5, random_state=SEED, n_jobs=-1
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=bp["XGBoost"]["n_estimators"],
            max_depth=bp["XGBoost"]["max_depth"],
            learning_rate=bp["XGBoost"]["learning_rate"],
            subsample=0.8, random_state=SEED, n_jobs=-1, verbosity=0
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=bp["LightGBM"]["n_estimators"],
            num_leaves=bp["LightGBM"]["num_leaves"],
            learning_rate=bp["LightGBM"]["learning_rate"],
            random_state=SEED, n_jobs=-1, verbose=-1
        ),
    }
    rows = []
    for name, m in models.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        rows.append({"model": name, "test_r2_200k": float(r2_score(y_test, preds))})
    df_out = pd.DataFrame(rows)
    df_out.to_csv("outputs/subsample_200k_results.csv", index=False)
    print("200k subsample results:")
    print(df_out.to_string(index=False))


def run_r2_bootstrap_ci():
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in test_df.columns if c != TARGET]
    X_test, y_test = test_df[features].values, test_df[TARGET].values

    preds = {
        m: joblib.load(f"outputs/models/{m}.joblib").predict(X_test)
        for m in ["Ridge", "XGBoost", "LightGBM"]
    }
    rng = np.random.default_rng(SEED)
    n = len(y_test)
    d_ridge_xgb, d_xgb_lgbm = [], []
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        yt = y_test[idx]
        r_r = r2_score(yt, preds["Ridge"][idx])
        r_x = r2_score(yt, preds["XGBoost"][idx])
        r_l = r2_score(yt, preds["LightGBM"][idx])
        d_ridge_xgb.append(r_r - r_x)
        d_xgb_lgbm.append(r_x - r_l)

    out = {
        "ridge_minus_xgb_ci": [float(np.percentile(d_ridge_xgb, 2.5)), float(np.percentile(d_ridge_xgb, 97.5))],
        "xgb_minus_lgbm_ci": [float(np.percentile(d_xgb_lgbm, 2.5)), float(np.percentile(d_xgb_lgbm, 97.5))],
    }
    with open("outputs/r2_bootstrap_ci.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Paired bootstrap R2 CIs:", out)


if __name__ == "__main__":
    t0 = time.time()
    run_nonlinear_sim()
    run_200k_check()
    run_r2_bootstrap_ci()
    print(f"Done in {round(time.time() - t0, 2)}s.")
