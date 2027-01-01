"""Concentric ring zonal extraction for LST, NDVI, and NDBI.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("zonal_rings")

# Defining concentric distance rings in meters: (ring_label, inner_m, outer_m)
RINGS = [
    ("0_1km", 0.0, 1000.0),
    ("1_3km", 1000.0, 3000.0),
    ("3_6km", 3000.0, 6000.0),
    ("6_12km", 6000.0, 12000.0),
]

MANIFEST_PATH = Path("data/raw/landsat/scene_manifest.parquet")
OUTPUT_DIR = Path("data/processed")
OUTPUT_PARQUET = OUTPUT_DIR / "zonal_rings.parquet"
OUTPUT_CSV = OUTPUT_DIR / "zonal_rings.csv"


def compute_pixel_distances(
    height: int,
    width: int,
    transform: rasterio.Affine,
) -> np.ndarray:
    """Returns a 2D array of Euclidean distances (meters) from every pixel center to the raster center."""
    # Since each GeoTIFF is centered on the facility AOI, the grid midpoint is the facility center
    col_center = width / 2.0
    row_center = height / 2.0
    cx = transform.c + col_center * transform.a + row_center * transform.b
    cy = transform.f + col_center * transform.d + row_center * transform.e

    cols = np.arange(width) + 0.5
    rows = np.arange(height) + 0.5
    col_grid, row_grid = np.meshgrid(cols, rows)

    xs = transform.c + col_grid * transform.a + row_grid * transform.b
    ys = transform.f + col_grid * transform.d + row_grid * transform.e

    return np.hypot(xs - cx, ys - cy)


def extract_scene_rings(row: pd.Series) -> list[dict]:
    """Extracts mean/median/std LST, NDVI, and NDBI for each concentric ring in a single GeoTIFF."""
    raster_path = Path(row["raster_path"])
    if not raster_path.exists():
        logger.warning(f"Missing file: {raster_path}")
        return []

    with rasterio.open(raster_path) as src:
        lst = src.read(1)
        ndvi = src.read(2)
        ndbi = src.read(3)

        dist_m = compute_pixel_distances(
            height=src.height,
            width=src.width,
            transform=src.transform,
        )

    base_meta = {
        "site_id": row["site_id"],
        "region": row.get("region", ""),
        "iso_grid": row.get("iso_grid", ""),
        "cooling_type": row.get("cooling_type", ""),
        "baseline_water_stress": row.get("baseline_water_stress", ""),
        "capacity_mw": row.get("capacity_mw", np.nan),
        "commission_date": pd.to_datetime(row.get("commission_date")),
        "scene_id": row.get("scene_id", ""),
        "date": pd.to_datetime(row["acquisition_date"]),
        "platform": row.get("platform", ""),
        "sun_elevation": row.get("sun_elevation", np.nan),
    }

    ring_records = []
    control_lst_mean = np.nan

    for label, inner_m, outer_m in RINGS:
        in_ring = (dist_m >= inner_m) & (dist_m < outer_m)
        valid_mask = in_ring & np.isfinite(lst)

        valid_count = int(np.sum(valid_mask))
        if valid_count == 0:
            mean_lst = med_lst = std_lst = mean_ndvi = mean_ndbi = np.nan
        else:
            vals_lst = lst[valid_mask]
            mean_lst = float(np.mean(vals_lst))
            med_lst = float(np.median(vals_lst))
            std_lst = float(np.std(vals_lst))
            mean_ndvi = float(np.nanmean(ndvi[valid_mask]))
            mean_ndbi = float(np.nanmean(ndbi[valid_mask]))

        if label == "6_12km":
            control_lst_mean = mean_lst

        rec = base_meta.copy()
        rec.update(
            {
                "ring": label,
                "inner_m": inner_m,
                "outer_m": outer_m,
                "valid_pixels": valid_count,
                "lst_mean_c": mean_lst,
                "lst_median_c": med_lst,
                "lst_std_c": std_lst,
                "ndvi_mean": mean_ndvi,
                "ndbi_mean": mean_ndbi,
            }
        )
        ring_records.append(rec)

    # Attach same-day local UHI anomaly relative to the 6-12 km rural/suburban baseline
    for rec in ring_records:
        rec["lst_anomaly_c"] = (
            rec["lst_mean_c"] - control_lst_mean
            if np.isfinite(rec["lst_mean_c"]) and np.isfinite(control_lst_mean)
            else np.nan
        )

    return ring_records


def run_zonal_extraction() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found at {MANIFEST_PATH}")

    manifest = pd.read_parquet(MANIFEST_PATH)
    logger.info(f"Loaded {len(manifest)} clean scenes from {MANIFEST_PATH}")

    all_records = []
    for _, row in manifest.iterrows():
        all_records.extend(extract_scene_rings(row))

    df = pd.DataFrame(all_records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PARQUET, index=False)
    df.to_csv(OUTPUT_CSV, index=False)

    logger.info(f"Saved {len(df)} ring observations to {OUTPUT_PARQUET} and {OUTPUT_CSV}")
    print("\n--- Mean LST Anomaly (°C vs. 6–12 km Control Ring) ---")
    summary = df.groupby(["site_id", "ring"])["lst_anomaly_c"].mean().unstack()
    print(summary.round(3))


if __name__ == "__main__":
    run_zonal_extraction()