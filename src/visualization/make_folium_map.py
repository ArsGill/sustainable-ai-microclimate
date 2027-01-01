"""Builds an interactive Folium map of the 4 US data center hubs and distance rings.
"""

from pathlib import Path

import folium
import pandas as pd

PANEL_PATH = Path("data/processed/did_panel_with_grid.parquet")
OUT_HTML = Path("reports/interactive_map.html")

HUB_COORDS = {
    "nova_loudoun_01": (39.0438, -77.4874, "Northern Virginia (Loudoun County)"),
    "oh_newalbany_01": (40.0812, -82.8088, "Central Ohio (New Albany)"),
    "tx_ercot_dfw_01": (32.7767, -96.7970, "Dallas–Fort Worth, TX"),
    "az_mesa_01": (33.4152, -111.8315, "Phoenix / Mesa, AZ"),
}

RING_RADII_M = {
    "0_1km": 1000,
    "1_3km": 3000,
    "3_6km": 6000,
    "6_12km": 12000,
}


def delta_to_color(delta: float) -> str:
    if delta >= 0.5:
        return "#b2182b"
    if delta >= 0.2:
        return "#ef8a62"
    if delta >= 0.0:
        return "#fddbc7"
    return "#67a9cf"


def main() -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PANEL_PATH)

    m = folium.Map(
    location=[37.5, -95.5],
    zoom_start=4,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
)
    for site_id, (lat, lon, label) in HUB_COORDS.items():
        site_df = df[df["site_id"] == site_id]
        avg_load = site_df["grid_load_mw"].mean() if "grid_load_mw" in site_df.columns else float("nan")

        for ring_name, radius_m in sorted(RING_RADII_M.items(), key=lambda x: -x[1]):
            r_df = site_df[site_df["ring"] == ring_name]
            if r_df.empty:
                continue
            pre_lst = r_df[r_df["post"] == 0]["lst_anomaly_c"].mean()
            post_lst = r_df[r_df["post"] == 1]["lst_anomaly_c"].mean()
            delta = post_lst - pre_lst if pd.notna(pre_lst) and pd.notna(post_lst) else 0.0

            popup_html = (
                f"<b>{label}</b><br>"
                f"Ring: {ring_name}<br>"
                f"Δ LST (Post − Pre): <b>{delta:+.2f} °C</b><br>"
                f"Mean Grid Load: <b>{avg_load:,.0f} MW</b>"
            )
            folium.Circle(
                location=[lat, lon],
                radius=radius_m,
                color=delta_to_color(delta),
                fill=True,
                fill_opacity=0.28,
                weight=2,
                popup=folium.Popup(popup_html, max_width=260),
            ).add_to(m)

        folium.Marker(
            location=[lat, lon],
            tooltip=label,
            icon=folium.Icon(color="red", icon="cloud"),
        ).add_to(m)

    m.save(str(OUT_HTML))
    print(f"Saved: {OUT_HTML}")


if __name__ == "__main__":
    main()