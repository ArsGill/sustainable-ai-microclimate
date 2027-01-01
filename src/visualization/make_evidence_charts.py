"""Generates static evidence charts from did_panel_with_grid.parquet.

"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PANEL_PATH = Path("data/processed/did_panel_with_grid.parquet")
OUT_DIR = Path("reports/figures")
RING_ORDER = ["0-1km", "1-3km", "3-6km", "6-12km"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PANEL_PATH)

    # Normalize ring column if needed
    ring_vals = [r for r in RING_ORDER if r in df["ring"].unique()]
    if not ring_vals:
        ring_vals = sorted(df["ring"].dropna().unique())

    # 1. Site x Ring ΔLST (Post - Pre) Heatmap
    agg = df.groupby(["site_id", "ring", "post"])["lst_anomaly_c"].mean().unstack("post")
    agg["delta_c"] = agg[1] - agg[0]
    pivot = agg["delta_c"].unstack("ring").reindex(columns=ring_vals)

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(pivot.values, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iat[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:+.2f}°C", ha="center", va="center", color="black", fontsize=10, fontweight="bold")

    fig.colorbar(im, ax=ax, label="Δ LST Anomaly (Post − Pre, °C)")
    ax.set_title("Data Center Microclimate Warming Shift by Hub & Distance Ring (2018–2025)")
    plt.tight_layout()
    heatmap_path = OUT_DIR / "site_ring_delta_heatmap.png"
    fig.savefig(heatmap_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {heatmap_path}")

    # 2. Pre vs Post Distance-Decay Curves
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for post_val, label, color in [(0, "Pre-Expansion (post=0)", "#1f77b4"), (1, "Post-Expansion (post=1)", "#d62728")]:
        sub = (
            df[df["post"] == post_val]
            .groupby("ring")["lst_anomaly_c"]
            .mean()
            .reindex(ring_vals)
        )
        ax.plot(sub.index, sub.values, marker="o", linewidth=2.2, label=label, color=color)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Distance Ring from Data Center Hub")
    ax.set_ylabel("Mean LST Anomaly (°C)")
    ax.set_title("Pre vs. Post Expansion Thermal Distance-Decay Across All 4 Hubs")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    decay_path = OUT_DIR / "distance_decay_pre_post.png"
    fig.savefig(decay_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {decay_path}")


if __name__ == "__main__":
    main()