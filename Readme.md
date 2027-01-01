# Sustainable AI: Data Center Microclimate & Grid Mitigation
**Live Dashboard:** [arslan-sustainable-ai.streamlit.app](https://arslan-sustainable-ai.streamlit.app)
Geospatial and machine learning pipeline looking at how hyperscale AI data centers affect local Land Surface Temperature (NDVI, NDBI) and regional power grid load across four U.S. hubs (2018–2025):

- **Northern Virginia** (PJM)
- **Central Ohio** (PJM)
- **Dallas–Fort Worth, Texas** (ERCOT)
- **Phoenix / Mesa, Arizona** (SRP / AZ)

Combines Landsat satellite imagery and EIA-930 regional grid load data with Difference-in-Differences (DiD) regression, an `XGBRegressor` LST model (`R² = 0.9817`, `MAE = 1.589 °C`, `RMSE = 2.094 °C`), and a **Streamlit** dashboard with a **Grid-Aware Edge-Cloud Routing Simulator**.

---

## Dashboard Overview (`app.py`)
1. **Interactive Map:** Esri-backed Folium web map showing the four data center hubs with concentric distance rings.
2. **Evidence Charts:** Observed thermal shift heatmap (`site_ring_delta_heatmap.png`) and pre- vs. post-expansion distance-decay plots (`distance_decay_pre_post.png`).
3. **Edge-Cloud Simulator:** Models threshold-based workload offloading from cloud data centers to local edge devices during high grid demand. Adjust the three controls to see the direct effect on data center peak load and local temperature:
   - **Load threshold (τ, `0.10–0.95`):** Controls how busy the regional grid (EIA-930) must be before offloading begins. Lower values (e.g., `0.30`) trigger offloading early to protect the grid more aggressively; higher values (e.g., `0.90`) only trigger during extreme spikes, keeping most work on the cloud.
   - **Offload fraction (`0.05–0.80`):** Sets the share of AI workload shifted away from the data center once τ is crossed. Increasing it shaves more peak demand off the cloud; decreasing it keeps more tasks centralized.
   - **Edge quantization (`INT8` vs. `INT4`):** Controls model compression on local devices. `INT8` is lighter compression (better accuracy retention); `INT4` compresses models further, allowing edge devices to absorb more load and increasing peak reduction and estimated ΔLST cooling offset.
   - **Reading the outputs:** Compare **Normal (No Routing)** (`100%` load on the data center, `0 MW` shifted) against **Proposed** to see **Peak Shaved (MW)**, **Peak Reduction (%)**, **Cumulative Shifted Load (MW)**, and **Est. ΔLST Offset (°C)**.
4. **LST Predictor:** Interactive `XGBRegressor` inference tab with sliders for NDVI, NDBI, grid load, ring distance, capacity, sun elevation, month, and year.

---

## Quick Start (Run the Dashboard Locally)

conda activate geo_ai
cd <path-to-cloned-repo>"
pip install -r requirements.txt
streamlit run app.py

---

## Pipeline Execution

> **Note:** Run these scripts directly in Anaconda Prompt (`geo_ai`) if heavy geospatial/ML cells crash the Jupyter kernel in VS Code. The notebook version is in `sustainable-Ai.ipynb`.

### 1. Activate Environment & Navigate to Project Root
conda activate geo_ai
cd /d "D:\Data Science\Sustainable"

### 2. Download, Clean & Calibrate Landsat Imagery
python -m src.ingestion.stac_fetcher

### 3. (Optional) Inspect Scene Manifest Counts
python -c "import pandas as pd; df = pd.read_parquet('data/raw/landsat/scene_manifest.parquet'); print(df['site_id'].value_counts()); print('\nTotal scenes:', len(df)); print(df.head(3))"

### 4. Extract Concentric Ring Zonal Metrics
python -m src.processing.zonal_rings

### 5. Build Difference-in-Differences (DiD) Panel
python -m src.processing.build_panel

### 6. Run Two-Way Fixed Effects DiD Regression
python -m src.models.did_regression

### 7. Train Random Forest & XGBoost Models
python -m src.models.thermal_ml

### 8. Benchmark PyTorch MLP Regressor (5-fold CV)
python -m src.models.thermal_pytorch

### 9. Generate Model Comparison & Residual Charts
python -m src.visualization.make_charts

### 10. Fetch Real EIA-930 Regional Grid Load Data
Replace `YOUR_EIA_API_KEY` with your own free key from eia.gov:
set EIA_API_KEY=YOUR_EIA_API_KEY
python -m src.data.fetch_grid_load

### 11. Generate Static Evidence Charts
python -m src.visualization.make_evidence_charts

### 12. Build Interactive Folium Web Map
python -m src.visualization.make_folium_map

### 13. Run Grid-Aware Edge-Cloud Mitigation Simulation
Models routine inference on `INT8` / `INT4` edge models, escalating high-complexity queries ($s(x) \ge \tau$) to the cloud to shave peak demand and evaluate $\Delta$LST / grid strain:
python -m src.simulation.edge_routing

### 14. Export Trained LST Model & Metadata for Streamlit
python -m src.models.export_model

### 15. Launch Streamlit App
streamlit run app.py

### 16. Deployment
Deployed via **Streamlit Community Cloud** from this repository (`app.py`).
