"""Two-Way Fixed Effects Difference-in-Differences (DiD) regression.

Estimates the causal local Land Surface Temperature (LST) anomaly around
hyperscale data centers after commissioning, controlling for site, year-month,
NDVI, and NDBI """

import logging
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("did_regression")

INPUT_PATH = Path("data/processed/did_panel.parquet")
OUTPUT_DIR = Path("data/processed/models")


def run_did_models() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Panel not found: {INPUT_PATH}")

    df = pd.read_parquet(INPUT_PATH)
    logger.info(f"Loaded {len(df)} rows from {INPUT_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Model 1: Pooled DiD (Site + Year-Month Fixed Effects, clustered by site)
    m1_formula = (
        "lst_anomaly_c ~ did_post_x_treated + post + treated "
        "+ C(site_id) + C(year_month)"
    )
    m1 = smf.ols(m1_formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["site_id"]}
    )

    # Model 2: Distance-Decay DiD (separate effect for 0-1km, 1-3km, 3-6km)
    m2_formula = (
        "lst_anomaly_c ~ post_x_0_1km + post_x_1_3km + post_x_3_6km "
        "+ is_0_1km + is_1_3km + is_3_6km + post "
        "+ C(site_id) + C(year_month)"
    )
    m2 = smf.ols(m2_formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["site_id"]}
    )

    # Model 3: Distance-Decay DiD with Land Cover Controls (NDVI & NDBI)
    m3_formula = (
        "lst_anomaly_c ~ post_x_0_1km + post_x_1_3km + post_x_3_6km "
        "+ is_0_1km + is_1_3km + is_3_6km + post "
        "+ ndvi_mean + ndbi_mean + C(site_id) + C(year_month)"
    )
    m3 = smf.ols(m3_formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["site_id"]}
    )

    key_terms_m1 = ["did_post_x_treated"]
    key_terms_m2 = ["post_x_0_1km", "post_x_1_3km", "post_x_3_6km"]
    key_terms_m3 = ["post_x_0_1km", "post_x_1_3km", "post_x_3_6km", "ndvi_mean", "ndbi_mean"]

    def summarize_terms(model, terms, label):
        print(f"\n=== {label} (R² = {model.rsquared:.3f}, N = {int(model.nobs)}) ===")
        rows = []
        for t in terms:
            rows.append(
                {
                    "term": t,
                    "coef_c": round(model.params[t], 4),
                    "std_err": round(model.bse[t], 4),
                    "p_value": round(model.pvalues[t], 4),
                }
            )
        summary_df = pd.DataFrame(rows)
        print(summary_df.to_string(index=False))
        return summary_df

    s1 = summarize_terms(m1, key_terms_m1, "Model 1: Pooled DiD (0-6 km vs. 6-12 km)")
    s2 = summarize_terms(m2, key_terms_m2, "Model 2: Distance-Decay DiD (no land-cover controls)")
    s3 = summarize_terms(m3, key_terms_m3, "Model 3: Distance-Decay DiD (+ NDVI & NDBI controls)")

    # Now I save tidy results to CSV
    s1["model"] = "M1_Pooled_DiD"
    s2["model"] = "M2_Distance_DiD"
    s3["model"] = "M3_Distance_DiD_Controls"
    out = pd.concat([s1, s2, s3], ignore_index=True)
    out_path = OUTPUT_DIR / "did_summary.csv"
    out.to_csv(out_path, index=False)
    logger.info(f"Saved DiD summary table to {out_path}")


if __name__ == "__main__":
    run_did_models()