"""Fetches regional electricity demand (MW) from EIA-930 API v2 and merges it onto did_panel.parquet.

"""

import logging
import os
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fetch_grid_load")

PANEL_PATH = Path("data/processed/did_panel.parquet")
RAW_OUT = Path("data/raw/grid/eia930_monthly.parquet")
MERGED_OUT = Path("data/processed/did_panel_with_grid.parquet")

EIA_ENDPOINT = "https://api.eia.gov/v2/electricity/rto/region-data/data/"

SITE_TO_RESPONDENT = {
    "nova_loudoun_01": "PJM",
    "oh_newalbany_01": "PJM",
    "tx_ercot_dfw_01": "ERCO",
    "az_mesa_01": "SRP",
}


def fetch_respondent_hourly(
    respondent: str,
    start_ym: str,
    end_ym: str,
    api_key: str,
) -> pd.DataFrame:
    """Pulls hourly demand (type=D, MW) from EIA-930 with pagination."""
    rows = []
    offset = 0
    page_size = 5000

    while True:
        params = {
            "api_key": api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": respondent,
            "facets[type][]": "D",
            "start": f"{start_ym}-01T00",
            "end": f"{end_ym}-28T23",
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": page_size,
        }
        resp = requests.get(EIA_ENDPOINT, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json().get("response", {})
        data = payload.get("data", [])
        if not data:
            break

        rows.extend(data)
        total = int(payload.get("total", len(rows)))
        offset += len(data)
        logger.info(f"[{respondent}] fetched {offset}/{total} hourly rows")
        if offset >= total:
            break

    if not rows:
        return pd.DataFrame(columns=["year_month", "respondent", "grid_load_mw", "grid_peak_mw"])

    df = pd.DataFrame(rows)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["year_month"] = pd.to_datetime(df["period"]).dt.strftime("%Y-%m")

    monthly = (
        df.groupby("year_month", as_index=False)["value"]
        .agg(grid_load_mw="mean", grid_peak_mw="max")
    )
    monthly["respondent"] = respondent
    return monthly


def main() -> None:
    api_key = os.getenv("EIA_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Missing EIA_API_KEY. Register free at https://www.eia.gov/opendata/register.php "
            "and set it in your environment before running."
        )
    if not PANEL_PATH.exists():
        raise FileNotFoundError(f"Panel not found: {PANEL_PATH}")

    panel = pd.read_parquet(PANEL_PATH)
    start_ym = str(panel["year_month"].min())
    end_ym = str(panel["year_month"].max())
    logger.info(f"Panel range: {start_ym} to {end_ym} ({len(panel)} rows)")

    frames = []
    for respondent in sorted(set(SITE_TO_RESPONDENT.values())):
        logger.info(f"Fetching EIA-930 demand for respondent={respondent}...")
        frames.append(fetch_respondent_hourly(respondent, start_ym, end_ym, api_key))

    grid_monthly = pd.concat(frames, ignore_index=True)
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    grid_monthly.to_parquet(RAW_OUT, index=False)
    logger.info(f"Saved raw monthly grid load -> {RAW_OUT}")

    panel["respondent"] = panel["site_id"].map(SITE_TO_RESPONDENT)
    merged = panel.merge(grid_monthly, on=["respondent", "year_month"], how="left")
    merged.to_parquet(MERGED_OUT, index=False)
    missing = int(merged["grid_load_mw"].isna().sum())
    logger.info(f"Saved merged panel -> {MERGED_OUT} (rows={len(merged)}, missing grid_load_mw={missing})")


if __name__ == "__main__":
    main()