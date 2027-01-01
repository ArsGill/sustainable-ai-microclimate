""" I am now creating the app to visualize the results of the simulation and prediction models. 
This app will allow users to interact with the data and see how 
different parameters affect the outcomes and also you will be able to use our proposed solution. """


import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.simulation.edge_routing import simulate_edge_routing

st.set_page_config(
    page_title="Sustainable AI — Data Center Microclimate & Grid Mitigation",
    layout="wide",
)

ROOT = Path(__file__).parent
PANEL_PATH = ROOT / "data" / "processed" / "did_panel_with_grid.parquet"
MAP_PATH = ROOT / "reports" / "interactive_map.html"
HEATMAP_PATH = ROOT / "reports"/"figures" / "site_ring_delta_heatmap.png"
DECAY_PATH = ROOT / "reports" /"figures"/ "distance_decay_pre_post.png"
SIM_CSV_PATH = ROOT / "reports" / "edge_routing_summary.csv"
MODEL_PATH = ROOT / "models" / "lst_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

st.title("Sustainable AI: Data Center Microclimate & Grid Mitigation")
st.caption(
    "Geospatial LST analysis (Landsat 2018–2025) + EIA-930 grid load simulation "
    "across Northern Virginia, Central Ohio, Dallas–Fort Worth, and Phoenix/Mesa."
)

tab_map, tab_charts, tab_sim, tab_pred = st.tabs(
    ["Interactive Map", "Evidence Charts", "Edge-Cloud Simulator", "LST Predictor"]
)

# --- Tab 1: Interactive Map ---
with tab_map:
    st.subheader("US Hyperscale Data Center Hubs (Esri Basemap)")
    if MAP_PATH.exists():
        html_content = MAP_PATH.read_text(encoding="utf-8")
        components.html(html_content, height=600, scrolling=True)
    else:
        st.warning(f"Map not found at `{MAP_PATH}`. Run `python -m src.visualization.make_folium_map`.")

# --- Tab 2: Evidence Charts ---
with tab_charts:
    st.subheader("Observed Thermal & Distance-Decay Evidence")
    col1, col2 = st.columns(2)
    with col1:
        if HEATMAP_PATH.exists():
            st.image(str(HEATMAP_PATH), caption="Site × Ring ΔLST Heatmap", use_container_width=True)
        else:
            st.info(f"Chart not found: `{HEATMAP_PATH}`")
    with col2:
        if DECAY_PATH.exists():
            st.image(str(DECAY_PATH), caption="Pre vs. Post Distance Decay", use_container_width=True)
        else:
            st.info(f"Chart not found: `{DECAY_PATH}`")

# --- Tab 3: Edge-Cloud Mitigation Simulator ---
with tab_sim:
    st.subheader("Grid-Aware Edge-Cloud Routing Simulator")
    if PANEL_PATH.exists():
        df_panel = pd.read_parquet(PANEL_PATH)

        c1, c2, c3 = st.columns(3)
        tau = c1.slider("Load threshold (τ)", min_value=0.1, max_value=0.95, value=0.5, step=0.05)
        offload_frac = c2.slider("Offload fraction", min_value=0.05, max_value=0.8, value=0.35, step=0.05)
        quant_mode = c3.radio("Edge quantization", ["INT8", "INT4"], horizontal=True)

        res = simulate_edge_routing(
            df_panel,
            load_col="grid_load_mw",
            tau=tau,
            offload_fraction=offload_frac,
            quant_mode=quant_mode,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Peak Shaved (MW)", f"{res['peak_shaved_mw']:,.1f}")
        m2.metric("Peak Reduction (%)", f"{res['pct_peak_shaved']:.2f}%")
        m3.metric("Total MW Shifted", f"{res['total_mw_shifted']:,.0f}")
        m4.metric("Est. ΔLST Offset", f"-{res['est_lst_reduction_c']:.3f} °C")

        st.markdown("#### Baseline vs. Proposed Solution Comparison")
        st.caption("The direct effect of our grid-aware offloading solution on hyperscale data centers and the regional power grid.")
        comp_df = pd.DataFrame(
            [
                {
                    "Metric": "Peak Load (MW)",
                    "Normal (No Routing)": f"{res['orig_peak_mw']:,.1f}",
                    f"Proposed ({quant_mode}, τ={tau:.2f})": f"{res['new_peak_mw']:,.1f}",
                    "Difference": f"-{res['peak_shaved_mw']:,.1f} MW (-{res['pct_peak_shaved']:.2f}%)",
                },
                {
                    "Metric": "Cumulative Shifted Load (MW)",
                    "Normal (No Routing)": "0",
                    f"Proposed ({quant_mode}, τ={tau:.2f})": f"{res['total_mw_shifted']:,.0f}",
                    "Difference": f"+{res['total_mw_shifted']:,.0f} MW offloaded",
                },
                {
                    "Metric": "Estimated ΔLST Impact (°C)",
                    "Normal (No Routing)": "0.000 °C (baseline)",
                    f"Proposed ({quant_mode}, τ={tau:.2f})": f"-{res['est_lst_reduction_c']:.3f} °C",
                    "Difference": f"-{res['est_lst_reduction_c']:.3f} °C cooler",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        if SIM_CSV_PATH.exists():
            st.markdown("#### Saved Sweep Summary (`reports/edge_routing_summary.csv`)")
            st.dataframe(pd.read_csv(SIM_CSV_PATH), use_container_width=True)
    else:
        st.warning(f"Panel dataset not found at `{PANEL_PATH}`.")

# --- Tab 4: Live LST Predictor ---
with tab_pred:
    st.subheader("Predict Land Surface Temperature (`lst_mean_c`)")
    if MODEL_PATH.exists() and META_PATH.exists():
        model = joblib.load(MODEL_PATH)
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))

        st.caption(
            f"Loaded **{meta['model_name']}** | "
            f"R² = **{meta['metrics']['r2']:.4f}** | "
            f"MAE = **{meta['metrics']['mae']:.3f} °C** | "
            f"RMSE = **{meta['metrics']['rmse']:.3f} °C**"
        )

        inputs = {}
        cols = st.columns(3)
        for i, feat in enumerate(meta["features"]):
            r = meta["feature_ranges"][feat]
            with cols[i % 3]:
                inputs[feat] = st.slider(
                    feat,
                    min_value=float(r["min"]),
                    max_value=float(r["max"]),
                    value=float(r["median"]),
                )

        input_df = pd.DataFrame([inputs])
        pred_lst = float(model.predict(input_df)[0])
        st.metric("Predicted Mean LST", f"{pred_lst:.2f} °C")
    else:
        st.warning("Model or metadata not found. Run `python -m src.models.export_model`.")