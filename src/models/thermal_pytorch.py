"""PyTorch MLP Regressor benchmark for Land Surface Temperature (LST) anomalies.

It uses the exact same 5-fold CV split and features as thermal_ml.py so R² and MAE
are directly comparable against RandomForest and XGBoost.

"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("thermal_pytorch")

INPUT_PATH = Path("data/processed/did_panel.parquet")
OUTPUT_DIR = Path("data/processed/models")
METRICS_PATH = OUTPUT_DIR / "ml_metrics.csv"

SEED = 42
EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-3


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class ThermalMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def run_pytorch_benchmark() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Panel not found: {INPUT_PATH}")

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    df = pd.read_parquet(INPUT_PATH).copy()
    logger.info(f"Loaded {len(df)} rows from {INPUT_PATH}")

    df["month"] = pd.to_datetime(df["year_month"] + "-01").dt.month

    feature_num = ["post", "treated", "ndvi_mean", "ndbi_mean", "month"]
    feature_cat = ["site_id", "ring"]
    target = "lst_anomaly_c"

    X = df[feature_num + feature_cat]
    y = df[target].to_numpy(dtype=np.float32)

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros(len(df), dtype=np.float32)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
        prep = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), feature_num),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), feature_cat),
            ]
        )
        X_train = prep.fit_transform(X.iloc[train_idx]).astype(np.float32)
        X_val = prep.transform(X.iloc[val_idx]).astype(np.float32)
        y_train = y[train_idx]

        ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

        model = ThermalMLP(X_train.shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        criterion = nn.MSELoss()

        model.train()
        for _ in range(EPOCHS):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = model(torch.from_numpy(X_val).to(device)).cpu().numpy()
        oof_preds[val_idx] = preds
        fold_r2 = r2_score(y[val_idx], preds)
        logger.info(f"Fold {fold}/5 | R² = {fold_r2:.4f}")

    r2 = r2_score(y, oof_preds)
    mae = mean_absolute_error(y, oof_preds)
    print(f"\n=== PyTorch_MLP (5-Fold CV) ===  R² = {r2:.4f} | MAE = {mae:.4f} °C")

    # Append/update row in ml_metrics.csv
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_df = df[["site_id", "year_month", "ring", "post", "treated", "lst_anomaly_c"]].copy()
    pred_df["predicted_lst_anomaly_c"] = oof_preds
    pred_df["residual_c"] = pred_df["lst_anomaly_c"] - pred_df["predicted_lst_anomaly_c"]
    pred_path = OUTPUT_DIR / "pytorch_mlp_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    logger.info(f"Saved predictions to {pred_path}")
    new_row = pd.DataFrame(
        [{"model": "PyTorch_MLP", "cv_r2": round(float(r2), 4), "cv_mae_c": round(float(mae), 4)}]
    )
    if METRICS_PATH.exists():
        existing = pd.read_csv(METRICS_PATH)
        existing = existing[existing["model"] != "PyTorch_MLP"]
        updated = pd.concat([existing, new_row], ignore_index=True)
    else:
        updated = new_row

    updated.to_csv(METRICS_PATH, index=False)
    logger.info(f"Updated ML metrics in {METRICS_PATH}")


if __name__ == "__main__":
    run_pytorch_benchmark()