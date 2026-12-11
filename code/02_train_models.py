import argparse
import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb

SEED = 42
TARGET = "FloodProbability"


def get_model_specs():
    return {
        "MeanBaseline": (
            DummyRegressor(strategy="mean"),
            {}
        ),
        "Ridge": (
            Pipeline([("scaler", StandardScaler()), ("model", Ridge(random_state=SEED))]),
            {"model__alpha": [0.1, 1.0, 10.0]}
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            {
                "n_estimators": [100, 300],
                "max_depth": [None, 15],
                "min_samples_leaf": [1, 5],
            }
        ),
        "XGBoost": (
            xgb.XGBRegressor(random_state=SEED, n_jobs=-1, subsample=0.8, verbosity=0),
            {
                "n_estimators": [200, 500],
                "max_depth": [4, 6],
                "learning_rate": [0.05, 0.1],
            }
        ),
        "LightGBM": (
            lgb.LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1),
            {
                "n_estimators": [200, 500],
                "num_leaves": [31, 63],
                "learning_rate": [0.05, 0.1],
            }
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--refit-only", action="store_true", help="Refit from outputs/best_params.json without GridSearchCV")
    parser.add_argument("--metrics-out", default="outputs/model_metrics.csv")
    args = parser.parse_args()

    os.makedirs("outputs/models", exist_ok=True)
    train_df = pd.read_csv("data/train_split.csv")
    test_df = pd.read_csv("data/test_split.csv")
    features = [c for c in train_df.columns if c != TARGET]

    X_train, y_train = train_df[features].values, train_df[TARGET].values
    X_test, y_test = test_df[features].values, test_df[TARGET].values

    metrics_path = args.metrics_out
    best_params_path = "outputs/best_params.json"

    if os.path.exists(metrics_path) and not args.force and not args.refit_only:
        metrics_df = pd.read_csv(metrics_path)
    else:
        metrics_df = pd.DataFrame(columns=[
            "model", "test_r2", "test_rmse", "test_mae",
            "cv_r2_mean", "cv_r2_std", "cv_rmse_mean", "cv_rmse_std",
            "cv_mae_mean", "cv_mae_std", "train_time_sec"
        ])

    if os.path.exists(best_params_path):
        with open(best_params_path, "r") as f:
            best_params_all = json.load(f)
    else:
        best_params_all = {}

    specs = get_model_specs()
    cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)

    for name, (estimator, grid) in specs.items():
        model_file = f"outputs/models/{name}.joblib"
        if not args.force and not args.refit_only and name in metrics_df["model"].values and os.path.exists(model_file):
            print(f"[SKIP] {name} already trained.")
            continue

        t0 = time.time()
        if args.refit_only and name in best_params_all and best_params_all[name]:
            estimator.set_params(**best_params_all[name])
            best_est = estimator.fit(X_train, y_train)
            best_p = best_params_all[name]
        elif grid:
            gs = GridSearchCV(
                estimator, grid, cv=3, scoring="neg_root_mean_squared_error",
                n_jobs=-1, refit=True
            )
            gs.fit(X_train, y_train)
            best_est = gs.best_estimator_
            best_p = gs.best_params_
        else:
            best_est = estimator.fit(X_train, y_train)
            best_p = {}

        train_time = round(time.time() - t0, 3)
        best_params_all[name] = best_p
        with open(best_params_path, "w") as f:
            json.dump(best_params_all, f, indent=2)

        # 5-fold CV on TRAIN
        cv_res = cross_validate(
            best_est, X_train, y_train, cv=cv5,
            scoring=["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"],
            n_jobs=-1
        )
        cv_r2_mean, cv_r2_std = float(cv_res["test_r2"].mean()), float(cv_res["test_r2"].std())
        cv_rmse_mean = float((-cv_res["test_neg_root_mean_squared_error"]).mean())
        cv_rmse_std = float((-cv_res["test_neg_root_mean_squared_error"]).std())
        cv_mae_mean = float((-cv_res["test_neg_mean_absolute_error"]).mean())
        cv_mae_std = float((-cv_res["test_neg_mean_absolute_error"]).std())

        # TEST evaluation (once)
        preds = best_est.predict(X_test)
        test_r2 = float(r2_score(y_test, preds))
        test_rmse = float(root_mean_squared_error(y_test, preds))
        test_mae = float(mean_absolute_error(y_test, preds))

        if not args.refit_only:
            joblib.dump(best_est, model_file)

        row = {
            "model": name,
            "test_r2": test_r2,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "cv_r2_mean": cv_r2_mean,
            "cv_r2_std": cv_r2_std,
            "cv_rmse_mean": cv_rmse_mean,
            "cv_rmse_std": cv_rmse_std,
            "cv_mae_mean": cv_mae_mean,
            "cv_mae_std": cv_mae_std,
            "train_time_sec": train_time,
        }
        metrics_df = metrics_df[metrics_df["model"] != name]
        metrics_df = pd.concat([metrics_df, pd.DataFrame([row])], ignore_index=True)
        metrics_df.to_csv(metrics_path, index=False)
        print(f"[DONE] {name}: TEST R2={test_r2:.4f}, RMSE={test_rmse:.4f}, MAE={test_mae:.4f}, time={train_time}s")


if __name__ == "__main__":
    main()
