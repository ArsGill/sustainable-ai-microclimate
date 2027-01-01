"""This file is for Predictive ML modeling for Land Surface Temperature (LST) anomalies.

It trains Random Forest and XGBoost to predict `lst_anomaly_c`
from distance ring, post-commissioning status, NDVI, NDBI, site, and month.

"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("thermal_ml")

INPUT_PATH = Path("data/processed/did_panel.parquet")
OUTPUT_DIR = Path("data/processed/models")


def run_ml_models() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Panel not found: {INPUT_PATH}")

    df = pd.read_parquet(INPUT_PATH).copy()
    logger.info(f"Loaded {len(df)} rows from {INPUT_PATH}")

    # I have to xtract month number for seasonality
    df["month"] = pd.to_datetime(df["year_month"] + "-01").dt.month

    feature_num = ["post", "treated", "ndvi_mean", "ndbi_mean", "month"]
    feature_cat = ["site_id", "ring"]
    target = "lst_anomaly_c"

    X = df[feature_num + feature_cat]
    y = df[target]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", feature_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cat),
        ]
    )

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        )
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
        )
    else:
        logger.warning("xgboost not installed; running RandomForest only.")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for name, est in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        preds = cross_val_predict(pipe, X, y, cv=cv)
        pred_df = df[["site_id", "year_month", "ring", "post", "treated", "lst_anomaly_c"]].copy()
        pred_df["predicted_lst_anomaly_c"] = preds
        pred_df["residual_c"] = pred_df["lst_anomaly_c"] - pred_df["predicted_lst_anomaly_c"]
        pred_path = OUTPUT_DIR / f"{name.lower()}_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        logger.info(f"Saved predictions to {pred_path}")
        r2 = r2_score(y, preds)
        mae = mean_absolute_error(y, preds)
        results.append({"model": name, "cv_r2": round(r2, 4), "cv_mae_c": round(mae, 4)})
        print(f"\n=== {name} (5-Fold CV) ===  R² = {r2:.4f} | MAE = {mae:.4f} °C")

        # Now fitting full pipeline for feature importances
        pipe.fit(X, y)
        cat_names = list(
            pipe.named_steps["prep"]
            .named_transformers_["cat"]
            .get_feature_names_out(feature_cat)
        )
        all_names = feature_num + cat_names
        importances = pipe.named_steps["model"].feature_importances_
        imp_df = (
            pd.DataFrame({"feature": all_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        imp_path = OUTPUT_DIR / f"{name.lower()}_feature_importance.csv"
        imp_df.to_csv(imp_path, index=False)
        print(imp_df.head(8).to_string(index=False))

    res_df = pd.DataFrame(results)
    res_path = OUTPUT_DIR / "ml_metrics.csv"
    res_df.to_csv(res_path, index=False)
    logger.info(f"Saved ML metrics to {res_path}")


if __name__ == "__main__":
    run_ml_models()