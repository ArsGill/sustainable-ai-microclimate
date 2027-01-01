"""Generates publication-ready Matplotlib charts from saved model outputs.

"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("make_charts")

MODELS_DIR = Path("data/processed/models")
FIGURES_DIR = Path("reports/figures")


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )


def plot_model_comparison() -> None:
    df = pd.read_csv(MODELS_DIR / "ml_metrics.csv").sort_values("cv_r2", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].barh(df["model"], df["cv_r2"], color=["#6c8ebf", "#f28e2b", "#2ca02c"])
    axes[0].set_title("5-Fold CV R² (Higher is Better)")
    axes[0].set_xlabel("R²")
    for i, v in enumerate(df["cv_r2"]):
        axes[0].text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=9)
    axes[0].set_xlim(0, max(df["cv_r2"]) * 1.18)

    axes[1].barh(df["model"], df["cv_mae_c"], color=["#6c8ebf", "#f28e2b", "#2ca02c"])
    axes[1].set_title("5-Fold CV MAE °C (Lower is Better)")
    axes[1].set_xlabel("MAE (°C)")
    for i, v in enumerate(df["cv_mae_c"]):
        axes[1].text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=9)
    axes[1].set_xlim(0, max(df["cv_mae_c"]) * 1.18)

    plt.suptitle("LST Anomaly Model Benchmark (n = 2,524)", fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIGURES_DIR / "model_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_actual_vs_predicted() -> None:
    df = pd.read_csv(MODELS_DIR / "pytorch_mlp_predictions.csv")
    y_true = df["lst_anomaly_c"].to_numpy()
    y_pred = df["predicted_lst_anomaly_c"].to_numpy()

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(y_true, y_pred, alpha=0.3, s=16, color="#1f77b4", edgecolors="none")
    ax.plot([lo, hi], [lo, hi], "--", color="#d62728", linewidth=1.5, label="Ideal (y = x)")
    ax.set_xlabel("Actual LST Anomaly (°C)")
    ax.set_ylabel("Predicted LST Anomaly (°C)")
    ax.set_title("PyTorch MLP: Actual vs. Predicted (5-Fold OOF)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out = FIGURES_DIR / "actual_vs_predicted_pytorch.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_feature_importance() -> None:
    rf = pd.read_csv(MODELS_DIR / "randomforest_feature_importance.csv").head(8).iloc[::-1]
    xgb = pd.read_csv(MODELS_DIR / "xgboost_feature_importance.csv").head(8).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].barh(rf["feature"], rf["importance"], color="#2ca02c")
    axes[0].set_title("RandomForest — Top 8 Features")
    axes[0].set_xlabel("Importance")

    axes[1].barh(xgb["feature"], xgb["importance"], color="#f28e2b")
    axes[1].set_title("XGBoost — Top 8 Features")
    axes[1].set_xlabel("Importance")

    plt.suptitle("What Drives LST Anomalies?", fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIGURES_DIR / "feature_importance_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_residuals_by_site() -> None:
    df = pd.read_csv(MODELS_DIR / "pytorch_mlp_predictions.csv")
    sites = sorted(df["site_id"].unique())
    data = [df.loc[df["site_id"] == s, "residual_c"].to_numpy() for s in sites]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(data, tick_labels=sites, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#aec7e8", color="#1f77b4"))
    ax.axhline(0, linestyle="--", color="#d62728", linewidth=1.2)
    ax.set_ylabel("Residual Error (°C) [Actual − Predicted]")
    ax.set_title("PyTorch MLP Residual Distribution by Site", fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    out = FIGURES_DIR / "residuals_by_site.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def main() -> None:
    set_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_model_comparison()
    plot_actual_vs_predicted()
    plot_feature_importance()
    plot_residuals_by_site()
    logger.info(f"All charts saved to {FIGURES_DIR.resolve()}")


if __name__ == "__main__":
    main()