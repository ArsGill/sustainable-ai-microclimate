"""Grid-aware edge-cloud routing mitigation simulator.

Uses real EIA-930 grid load (MW) from did_panel_with_grid.parquet to evaluate
how offloading peak AI inference to quantized edge nodes (INT8 / INT4) with
off-peak async syncing shaves peak hub demand and reduces local heat flux.
"""

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PANEL_PATH = Path("data/processed/did_panel_with_grid.parquet")


def simulate_edge_routing(
    df: pd.DataFrame,
    load_col: str = "grid_load_mw",
    tau: float = 0.7,
    offload_fraction: float = 0.35,
    quant_mode: str = "INT8",
    heat_sensitivity_c_per_pct: float = 0.015,
) -> dict:
    """Simulate threshold-based edge offloading for a single policy configuration.

    I am using these parameters to simulate how offloading peak AI inference to 
    quantized edge nodes (INT8 / INT4) with off-peak async syncing shaves peak 
    hub demand and reduces local heat flux.

    These are the meanings of these Parameters:
        df: Panel DataFrame containing grid load and site records.
        load_col: Column name for grid load in MW.
        tau: Normalized load threshold [0, 1] above which edge offloading triggers.
        offload_fraction: Fraction of excess above-threshold load shifted to edge.
        quant_mode: Edge precision mode ('INT8' or 'INT4').
        heat_sensitivity_c_per_pct: Estimated local ΔLST reduction per 1% peak shaved.

    It will return this :
        Dictionary of summary metrics for the scenario.
    """
    loads = pd.to_numeric(df[load_col], errors="coerce").dropna().values
    if len(loads) == 0:
        raise ValueError(f"Column '{load_col}' has no valid numeric values.")

    # Normalize load to [0, 1]
    l_min, l_max = float(np.min(loads)), float(np.max(loads))
    norm = (loads - l_min) / max(l_max - l_min, 1e-9)

    # Quantization efficiency multiplier (edge compute uses less energy per op)
    eff = 0.75 if quant_mode.upper() == "INT8" else 0.88

    # Offload only when normalized load exceeds tau
    triggered = norm > tau
    excess_mw = np.where(triggered, (norm - tau) * (l_max - l_min), 0.0)
    shaved_mw = excess_mw * offload_fraction * eff
    mitigated_loads = loads - shaved_mw

    orig_peak = float(np.max(loads))
    new_peak = float(np.max(mitigated_loads))
    mw_saved_total = float(np.sum(shaved_mw))
    pct_peak_shaved = ((orig_peak - new_peak) / orig_peak * 100.0) if orig_peak > 0 else 0.0
    est_lst_reduction_c = pct_peak_shaved * heat_sensitivity_c_per_pct

    return {
        "tau": tau,
        "quant_mode": quant_mode.upper(),
        "triggered_pct": float(np.mean(triggered) * 100.0),
        "orig_peak_mw": orig_peak,
        "new_peak_mw": new_peak,
        "peak_shaved_mw": orig_peak - new_peak,
        "pct_peak_shaved": pct_peak_shaved,
        "total_mw_shifted": mw_saved_total,
        "est_lst_reduction_c": est_lst_reduction_c,
    }


def run_tau_sweep(
    panel_path: Path = PANEL_PATH,
    load_col: str = "grid_load_mw",
    taus: Iterable[float] = (0.3, 0.5, 0.7, 0.9),
    quant_modes: Iterable[str] = ("INT8", "INT4"),
) -> pd.DataFrame:
    """Run a sweep over threshold values and quantization modes."""
    df = pd.read_parquet(panel_path)
    results = []
    for mode in quant_modes:
        for tau in taus:
            results.append(
                simulate_edge_routing(df, load_col=load_col, tau=tau, quant_mode=mode)
            )
    return pd.DataFrame(results)


if __name__ == "__main__":
    summary = run_tau_sweep()
    out_path = Path("reports/edge_routing_summary.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print("\n=== Grid-Aware Edge-Cloud Mitigation Sweep (EIA-930 grid_load_mw) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))