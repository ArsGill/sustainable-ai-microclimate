"""Now we assemble the regression-ready Difference-in-Differences (DiD) panel.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("build_panel")

INPUT_PATH = Path("data/processed/zonal_rings.parquet")
OUTPUT_DIR = Path("data/processed")
OUTPUT_PARQUET = OUTPUT_DIR / "did_panel.parquet"
OUTPUT_CSV = OUTPUT_DIR / "did_panel.csv"


def build_panel() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    df = pd.read_parquet(INPUT_PATH)
    logger.info(f"Loaded {len(df)} ring observations from {INPUT_PATH}")

    # Ensure datetime types
    df["date"] = pd.to_datetime(df["date"])
    df["commission_date"] = pd.to_datetime(df["commission_date"])

    # I will have to drop rows where LST anomaly couldn't be computed (e.g., fully masked ring)
    before_drop = len(df)
    df = df.dropna(subset=["lst_mean_c", "lst_anomaly_c"]).copy()
    logger.info(f"Dropped {before_drop - len(df)} rows with missing LST/anomaly; {len(df)} remain.")

    # Temporal features for fixed effects & event studies
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df["season"] = df["month"].map(
        {
            12: "Winter", 1: "Winter", 2: "Winter",
            3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer",
            9: "Fall", 10: "Fall", 11: "Fall",
        }
    )

    # Relative time to commissioning (in months and years)
    df["days_since_commission"] = (df["date"] - df["commission_date"]).dt.days
    df["months_since_commission"] = (df["days_since_commission"] / 30.4375).round().astype(int)
    df["years_since_commission"] = np.floor(df["days_since_commission"] / 365.25).astype(int)

    # Core DiD treatment indicators
    # post = 1 on or after facility commission date
    df["post"] = (df["date"] >= df["commission_date"]).astype(int)
    # treated = 1 for inner rings (< 6 km); 0 for the 6-12 km rural/suburban control ring
    df["treated"] = (df["ring"] != "6_12km").astype(int)
    # Key DiD interaction term
    df["did_post_x_treated"] = df["post"] * df["treated"]

    # Individual ring treatment indicators (for distance-decay DiD)
    df["is_0_1km"] = (df["ring"] == "0_1km").astype(int)
    df["is_1_3km"] = (df["ring"] == "1_3km").astype(int)
    df["is_3_6km"] = (df["ring"] == "3_6km").astype(int)

    df["post_x_0_1km"] = df["post"] * df["is_0_1km"]
    df["post_x_1_3km"] = df["post"] * df["is_1_3km"]
    df["post_x_3_6km"] = df["post"] * df["is_3_6km"]

    # Sort cleanly for panel inspection
    df = df.sort_values(["site_id", "date", "inner_m"]).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PARQUET, index=False)
    df.to_csv(OUTPUT_CSV, index=False)

    logger.info(f"Saved {len(df)} panel rows to {OUTPUT_PARQUET} and {OUTPUT_CSV}")

    print("\n--- Pre vs. Post Observation Counts by Site ---")
    print(df.groupby(["site_id", "post"]).size().unstack(fill_value=0).rename(columns={0: "Pre", 1: "Post"}))

    print("\n--- Mean LST Anomaly (°C): Pre vs. Post by Ring ---")
    print(
        df.groupby(["ring", "post"])["lst_anomaly_c"]
        .mean()
        .unstack()
        .rename(columns={0: "Pre", 1: "Post"})
        .round(3)
    )


if __name__ == "__main__":
    build_panel()