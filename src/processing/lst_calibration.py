"""
Landsat 8/9 Collection 2 Level-2 Land Surface Temperature (LST) & Spectral Index Extractor.
Streams Cloud-Optimized GeoTIFF (COG) subsets via STAC without downloading full scenes.
"""

from __future__ import annotations

from typing import Dict, Tuple

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds
from shapely.geometry import Point

# Landsat Collection 2 Level-2 Official Scale & Offset Constants
ST_SCALE = 0.00341802
ST_OFFSET = 149.0
KELVIN_TO_CELSIUS = 273.15

SR_SCALE = 0.0000275
SR_OFFSET = -0.2


def create_aoi_bbox_utm(
    lat: float, lon: float, radius_m: float = 12000.0
) -> Tuple[str, Tuple[float, float, float, float]]:
    """Projects a WGS84 point to its local UTM zone and returns a metric bounding box."""
    gdf = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:4326")
    utm_crs = gdf.estimate_utm_crs()
    gdf_utm = gdf.to_crs(utm_crs)
    geom_buf = gdf_utm.geometry.iloc[0].buffer(radius_m)
    return utm_crs.to_string(), geom_buf.bounds


def decode_qa_mask(qa_array: np.ndarray) -> np.ndarray:
    """
    Returns a boolean mask where True indicates valid, clear land pixels.
    Masks out Fill (bit 0), Dilated Cloud (bit 1), Cloud (bit 3),
    Cloud Shadow (bit 4), Snow (bit 5), and Water (bit 7).
    """
    invalid_bits = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 7)
    return (qa_array & invalid_bits) == 0


def read_cog_window(
    signed_href: str, bounds_utm: Tuple[float, float, float, float], src_utm_crs: str
) -> Tuple[np.ndarray, rasterio.Affine, str]:
    """Reads a spatial subset from a remote COG matching the target AOI bounds."""
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_USE_HEAD": "NO",
        "GDAL_HTTP_MULTIPLEX": "NO",
        "GDAL_HTTP_VERSION": "1.1",
        "CURL_CA_BUNDLE": "",
        "SSL_CERT_FILE": "",
    }
    with rasterio.Env(**gdal_env):
        with rasterio.open(signed_href) as src:
            if str(src.crs) != src_utm_crs:
                transformer = Transformer.from_crs(src_utm_crs, src.crs, always_xy=True)
                minx, miny = transformer.transform(bounds_utm[0], bounds_utm[1])
                maxx, maxy = transformer.transform(bounds_utm[2], bounds_utm[3])
                target_bounds = (minx, miny, maxx, maxy)
            else:
                target_bounds = bounds_utm

            window = from_bounds(*target_bounds, transform=src.transform)
            data = src.read(1, window=window, boundless=True, fill_value=0)
            win_transform = src.window_transform(window)
            return data, win_transform, str(src.crs)


def extract_scene_metrics(
    item: pystac_client.Item,
    bounds_utm: Tuple[float, float, float, float],
    utm_crs: str,
) -> Dict[str, np.ndarray | rasterio.Affine | str | float]:
    """Computes cloud-masked LST (°C), NDVI, and NDBI for a single Landsat 8/9 scene."""
    signed_item = planetary_computer.sign(item)

    dn_st, transform, crs = read_cog_window(signed_item.assets["lwir11"].href, bounds_utm, utm_crs)
    qa, _, _ = read_cog_window(signed_item.assets["qa_pixel"].href, bounds_utm, utm_crs)
    dn_red, _, _ = read_cog_window(signed_item.assets["red"].href, bounds_utm, utm_crs)
    dn_nir, _, _ = read_cog_window(signed_item.assets["nir08"].href, bounds_utm, utm_crs)
    dn_swir1, _, _ = read_cog_window(signed_item.assets["swir16"].href, bounds_utm, utm_crs)

    valid_mask = decode_qa_mask(qa) & (dn_st > 0)
    lst_c = np.where(valid_mask, (dn_st * ST_SCALE + ST_OFFSET) - KELVIN_TO_CELSIUS, np.nan)

    red = np.clip(dn_red * SR_SCALE + SR_OFFSET, 0.0, 1.0)
    nir = np.clip(dn_nir * SR_SCALE + SR_OFFSET, 0.0, 1.0)
    swir1 = np.clip(dn_swir1 * SR_SCALE + SR_OFFSET, 0.0, 1.0)

    eps = 1e-6
    ndvi = np.where(valid_mask, (nir - red) / (nir + red + eps), np.nan)
    ndbi = np.where(valid_mask, (swir1 - nir) / (swir1 + nir + eps), np.nan)

    return {
        "lst_c": lst_c.astype(np.float32),
        "ndvi": ndvi.astype(np.float32),
        "ndbi": ndbi.astype(np.float32),
        "valid_fraction": float(np.mean(valid_mask)),
        "transform": transform,
        "crs": crs,
    }