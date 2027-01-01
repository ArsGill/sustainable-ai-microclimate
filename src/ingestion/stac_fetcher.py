"""
Step 2 Ingestion Runner: Queries Microsoft Planetary Computer STAC API for Tier-1 Landsat 8/9
Collection 2 Level-2 scenes across the 4 U.S. study hubs, saves cloud-masked GeoTIFF stacks,
and writes scene_manifest.parquet for downstream zonal ring aggregation.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pystac_client
import rasterio
import yaml

from src.processing.lst_calibration import create_aoi_bbox_utm, extract_scene_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("stac_fetcher")

STAC_ENDPOINT = "https://planetarycomputer.microsoft.com/api/stac/v1"


def query_landsat_items(
    lat: float, lon: float, date_range: str, max_cloud_pct: float
) -> List[Any]:
    """Queries STAC for Tier-1 Landsat 8/9 L2SP scenes intersecting the facility coordinates."""
    catalog = pystac_client.Client.open(STAC_ENDPOINT)
    search = catalog.search(
        collections=["landsat-c2-l2"],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=date_range,
        query={
            "platform": {"in": ["landsat-8", "landsat-9"]},
            "landsat:collection_category": {"eq": "T1"},
            "eo:cloud_cover": {"lt": max_cloud_pct},
        },
    )
    return sorted(search.items(), key=lambda item: item.datetime)


def process_site(
    site_cfg: Dict[str, Any],
    raw_dir: Path,
    radius_m: float,
    max_cloud_pct: float,
    min_valid_frac: float,
) -> pd.DataFrame:
    """Downloads and calibrates all valid overpasses for a single facility AOI."""
    site_id = site_cfg["site_id"]
    site_out_dir = raw_dir / site_id
    site_out_dir.mkdir(parents=True, exist_ok=True)

    utm_crs, bounds_utm = create_aoi_bbox_utm(
        lat=site_cfg["lat"], lon=site_cfg["lon"], radius_m=radius_m
    )
    date_range = f"{site_cfg['start_date']}/{site_cfg['end_date']}"
    items = query_landsat_items(site_cfg["lat"], site_cfg["lon"], date_range, max_cloud_pct)
    logger.info(f"[{site_id}] Retrieved {len(items)} Tier-1 candidate scenes.")

    manifest_rows: List[Dict[str, Any]] = []
    seen_dates: set[str] = set()

    for item in items:
        acq_dt = item.datetime
        date_str = acq_dt.strftime("%Y%m%d")
        if date_str in seen_dates:
            continue

        tif_path = site_out_dir / f"{site_id}_{date_str}_{item.properties['platform']}.tif"
        if not tif_path.exists():
            metrics = None
            for attempt in range(3):
                try:
                    metrics = extract_scene_metrics(item, bounds_utm, utm_crs)
                    break
                except Exception as exc:
                    if attempt == 2:
                        logger.warning(f"[{site_id}] Failed {item.id}: {exc}")
                    else:
                        time.sleep(2 ** attempt)

            if metrics is None or metrics["valid_fraction"] < min_valid_frac:
                continue

            stack = [metrics["lst_c"], metrics["ndvi"], metrics["ndbi"]]
            height, width = metrics["lst_c"].shape
            with rasterio.open(
                tif_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=3,
                dtype="float32",
                crs=metrics["crs"],
                transform=metrics["transform"],
                compress="deflate",
                nodata=float("nan"),
            ) as dst:
                for band_idx, arr in enumerate(stack, start=1):
                    dst.write(arr, band_idx)
                dst.descriptions = ("LST_Celsius", "NDVI", "NDBI")

        seen_dates.add(date_str)
        manifest_rows.append(
            {
                "site_id": site_id,
                "region": site_cfg["region"],
                "iso_grid": site_cfg["iso_grid"],
                "cooling_type": site_cfg["cooling_type"],
                "baseline_water_stress": site_cfg["baseline_water_stress"],
                "capacity_mw": site_cfg["capacity_mw"],
                "commission_date": site_cfg["commission_date"],
                "acquisition_date": acq_dt.strftime("%Y-%m-%d"),
                "platform": item.properties["platform"],
                "scene_id": item.id,
                "sun_elevation": item.properties.get("view:sun_elevation"),
                "raster_path": str(tif_path),
            }
        )

    return pd.DataFrame(manifest_rows)


def run_pipeline(config_path: Path, out_dir: Path) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dfs = [
        process_site(
            site_cfg=site,
            raw_dir=out_dir,
            radius_m=cfg.get("aoi_radius_m", 12000.0),
            max_cloud_pct=cfg.get("max_scene_cloud_pct", 20.0),
            min_valid_frac=cfg.get("min_aoi_valid_fraction", 0.85),
        )
        for site in cfg["sites"]
    ]
    manifest_df = pd.concat(dfs, ignore_index=True)
    manifest_path = out_dir / "scene_manifest.parquet"
    manifest_df.to_parquet(manifest_path, index=False)
    logger.info(f"Exported {len(manifest_df)} clean scenes to {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Landsat C2 L2 windows via STAC.")
    parser.add_argument("--config", type=Path, default=Path("configs/study_sites.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/landsat"))
    args = parser.parse_args()
    run_pipeline(args.config, args.out_dir)