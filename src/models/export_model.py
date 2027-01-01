"""I will export trained LST prediction model and feature metadata for Streamlit App."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

PANEL_PATH = Path("data/processed/did_panel_with_grid.parquet")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "lst_model.joblib"
META_PATH = MODEL_DIR / "model_metadata.json"

TARGET_COL = "lst_mean_c"
CANDIDATE_FEATURES = [
    "ndvi_mean",
    "ndbi_mean",
    "grid_load_mw",
    "inner_m",
    "outer_m",
    "capacity_mw",
    "sun_elevation",
    "month",
    "year",
]


def export_model() -> None:
    df = pd.read_parquet(PANEL_PATH)

    # Keep only numeric candidate features that exist in the dataset
    features = [c for c in CANDIDATE_FEATURES if c in df.columns]
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in {PANEL_PATH}")
    if not features:
        raise ValueError("No candidate feature columns found in dataset.")

    sub = df[features + [TARGET_COL]].apply(pd.to_numeric, errors="coerce").dropna()
    X = sub[features]
    y = sub[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Prefer XGBoost; fall back to RandomForest if unavailable
    try:
        from xgboost import XGBRegressor

        model = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
        )
        model_name = "XGBRegressor"
    except ImportError:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        )
        model_name = "RandomForestRegressor"

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, preds)),
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_name": model_name,
        "target": TARGET_COL,
        "features": features,
        "n_rows": int(len(sub)),
        "metrics": metrics,
        "feature_ranges": {
            f: {
                "min": float(X[f].min()),
                "median": float(X[f].median()),
                "max": float(X[f].max()),
            }
            for f in features
        },
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved model:    {MODEL_PATH} ({model_name})")
    print(f"Saved metadata: {META_PATH}")
    print(f"Features used:  {features}")
    print(f"Test metrics:   R²={metrics['r2']:.4f} | MAE={metrics['mae']:.3f} °C | RMSE={metrics['rmse']:.3f} °C")


if __name__ == "__main__":
    export_model()