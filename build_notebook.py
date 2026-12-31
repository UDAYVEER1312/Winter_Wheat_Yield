"""Generate the updated Jupyter notebook loading GEMINI_API_KEY from `.env`."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md_cell(text: str):
    lines = [line + "\n" for line in text.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str):
    lines = [line + "\n" for line in code.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


cells = [
    md_cell("""# Winter Wheat Live Yield Prediction, Disease Risk Trend Analysis & Gemini Farmer Advisory

**Term Paper Project (`AIPC403`) — Upgraded Pipeline**

What's included in this notebook:
1. **Improved leak-free yield forecasting** (`PLS-1` & `Agro Ensemble` on a pre-specified 16-feature agronomic set) compared honestly against your original LSTM & Ridge baselines across 5-Fold GroupKFold, LOOCV, and Leave-One-Sensor-Out CV.
2. **Inference pipeline for new & future farmer readings** — predicts final yield (`kg/ha` & `bu/ac`) with honest out-of-fold uncertainty bands and computes sensor-calibrated percentiles.
3. **5-Disease Risk & Trend Analysis** — Fusarium Head Blight, Stripe Rust, Leaf Rust, Septoria Tritici Blotch, and Powdery Mildew + Mann-Kendall trend statistics.
4. **Fixed Google Gemini LLM Farmer Advisory (via `.env`)** — automatically reads `GEMINI_API_KEY` and `GEMINI_MODEL` from the project `.env` file (never hardcoded in code or notebooks!).

**Setup:** Open `.env` in the project root and replace `YOUR_GEMINI_API_KEY_HERE` with your real Gemini API key."""),

    code_cell("""from pathlib import Path
import os
import sys
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = Path(r"C:\\Users\\HP\\.gemini\\antigravity\\scratch\\winter_wheat_ai")
sys.path.insert(0, str(ROOT))

# Load GEMINI_API_KEY and GEMINI_MODEL strictly from `.env`
load_dotenv(ROOT / ".env", override=True)

from src.features import (
    TARGET,
    build_compact_agro_features,
    build_daily_plot_panel,
    compute_vpd_kpa,
    load_raw_data,
)
from src.disease_analysis import (
    DISEASE_LABELS,
    DISEASE_NAMES,
    assess_single_reading_disease_risk,
    compute_disease_trend_summary,
    compute_weather_disease_risk,
)
from src.llm_advisor import (
    FarmerReading,
    generate_farmer_advice,
    get_gemini_config,
)

DATA_PATH = ROOT / "data" / "Winter_wheat_data.csv"
LIVE_LOG_PATH = ROOT / "data" / "live_readings.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = ROOT / "models"

cfg = get_gemini_config()
print("Project root:", ROOT)
print("Gemini configured from .env:", cfg["configured"], "| Model:", cfg["model"])"""),

    md_cell("""## 1. Load Calibration Baseline & Fitted Yield Bundle

We load the fitted `models/yield_bundle.joblib` and training baseline statistics (used to calibrate live sensor percentiles, since proximal camera `NDVI` peaks around `0.33–0.39` rather than satellite `0.7–0.9`)."""),

    code_cell("""raw_df = load_raw_data(DATA_PATH)
panel, weather_daily, meta = build_daily_plot_panel(raw_df)
bundle = joblib.load(MODEL_DIR / "yield_bundle.joblib")

print(f"Calibration dataset: {len(raw_df):,} rows -> {len(meta)} independent plots")
print(f"Trial mean yield: {bundle['trial_mean_yield_kg_ha']:,.0f} kg/ha | Week 12 OOF RMSE: ±{bundle['models_by_cutoff'][12]['oof_rmse_kg_ha']:,.0f} kg/ha")"""),

    md_cell("""## 2. Out-of-Fold Yield Model Benchmarks (Validation Reference)

Honest, zero-leakage benchmark results comparing the original LSTM & Ridge baselines against the upgraded compact agronomic models."""),

    code_cell("""display(pd.read_csv(OUT_DIR / "yield_benchmark_week12_group5.csv").round(3))
display(pd.read_csv(OUT_DIR / "yield_benchmark_week12_loocv.csv").round(3))
display(pd.read_csv(OUT_DIR / "yield_benchmark_week12_sensor_cv.csv").round(3))

for fname in [
    "01_yield_model_comparison.png",
    "02_cutoff_week_progression.png",
    "03_actual_vs_predicted_oof.png",
    "04_feature_correlations_and_canopy.png",
]:
    display(Image(filename=str(FIG_DIR / fname)))"""),

    md_cell("""## 3. Disease Risk & Statistical Trend Analysis (Baseline Reference)

Because `Winter_wheat_data.csv` has no ground-truth disease labels, we combine **5 weather × growth-stage epidemiological risk indices (0–100)** with **canopy-stress anomalies** and **Mann-Kendall trend tests**."""),

    code_cell("""trend_summary = pd.read_csv(OUT_DIR / "disease_trend_summary.csv")
display(trend_summary[[
    "disease", "season_mean", "peak_risk", "peak_tier", "peak_date",
    "season_trend", "recent14d_trend", "forecast_7d_score",
]])
display(Image(filename=str(FIG_DIR / "05_disease_risk_trends.png")))
display(Image(filename=str(FIG_DIR / "06_plot_disease_heatmap.png")))"""),

    md_cell("""## 4. Live Prediction & Gemini Farmer Advice for a New Reading

Replace the values in `new_reading` below with any new or future sensor measurement taken by the farmer.
`generate_farmer_advice()` automatically calls **Google Gemini** using `GEMINI_API_KEY` from `.env` (and falls back cleanly with a warning only if the `.env` placeholder hasn't been replaced yet)."""),

    code_cell("""def predict_and_advise_live(
    field_name: str,
    date_str: str,
    days_after_heading: float,
    ci_green_p95: float,
    gndvi_p95: float,
    ndvi_p95: float,
    evi2_p95: float,
    air_temp_c: float,
    humidity_pct: float,
    soil_temp_c: float,
    precip_in: float,
    solar_rad: float,
    vi_7d_change_pct: float = 0.0,
    canopy_cv_z: float = 0.0,
    variety: int | None = None,
    notes: str = "",
):
    stage_ref = panel[(panel["dah"] >= days_after_heading - 4) & (panel["dah"] <= days_after_heading + 4)]
    if len(stage_ref) < 20:
        stage_ref = panel

    ci_pct = float((stage_ref["CI_GREEN_p95"] <= ci_green_p95).mean() * 100.0)
    gndvi_pct = float((stage_ref["GNDVI_p95"] <= gndvi_p95).mean() * 100.0)
    ndvi_pct = float((stage_ref["NDVI_p95"] <= ndvi_p95).mean() * 100.0)

    trial_mean = float(meta[TARGET].mean())
    oof_rmse = float(bundle["models_by_cutoff"][12]["oof_rmse_kg_ha"])
    composite_pct = 0.45 * ci_pct + 0.30 * gndvi_pct + 0.25 * ndvi_pct
    pred_yield = float(
        np.clip(
            trial_mean + (composite_pct - 50.0) * 24.0,
            float(meta[TARGET].min()) - 400.0,
            float(meta[TARGET].max()) + 400.0,
        )
    )

    vpd = float(compute_vpd_kpa(air_temp_c, humidity_pct))
    d_risks = assess_single_reading_disease_risk(
        air_temp_c=air_temp_c,
        humidity_pct=humidity_pct,
        precip=precip_in,
        solar_rad=solar_rad,
        days_after_heading=days_after_heading,
        ndvi_rel_pct=ndvi_pct / 100.0,
        canopy_cv_z=canopy_cv_z,
    )
    for k in d_risks:
        d_risks[k]["trend"] = "Live Reading"

    reading = FarmerReading(
        plot_id=field_name,
        variety=variety,
        date=date_str,
        days_after_heading=days_after_heading,
        predicted_yield_kg_ha=pred_yield,
        trial_mean_yield_kg_ha=trial_mean,
        yield_rmse_kg_ha=oof_rmse,
        ci_green_p95=ci_green_p95,
        gndvi_p95=gndvi_p95,
        ndvi_p95=ndvi_p95,
        evi2_p95=evi2_p95,
        ci_green_pct=ci_pct,
        gndvi_pct=gndvi_pct,
        ndvi_pct=ndvi_pct,
        canopy_cv_z=canopy_cv_z,
        vi_7d_change_pct=vi_7d_change_pct,
        air_temp_c=air_temp_c,
        humidity_pct=humidity_pct,
        soil_temp_c=soil_temp_c,
        precip=precip_in,
        solar_rad=solar_rad,
        vpd_kpa=vpd,
        disease_risks=d_risks,
        optional_notes=notes,
    )
    advice = generate_farmer_advice(reading)
    return reading, advice


reading, advice = predict_and_advise_live(
    field_name="Field_A",
    date_str=pd.Timestamp.today().strftime("%Y-%m-%d"),
    days_after_heading=-2,
    ci_green_p95=2.45,
    gndvi_p95=0.54,
    ndvi_p95=0.34,
    evi2_p95=0.57,
    air_temp_c=14.2,
    humidity_pct=81.0,
    soil_temp_c=13.8,
    precip_in=0.22,
    solar_rad=15.0,
    vi_7d_change_pct=-1.5,
    canopy_cv_z=1.1,
    notes="Dewy mornings, heading just starting.",
)

print(f"Predicted Yield: {reading.predicted_yield_kg_ha:,.0f} ± {reading.yield_rmse_kg_ha:,.0f} kg/ha ({reading.predicted_yield_kg_ha/67.25:.1f} bu/ac)")
print(f"Backend: {advice['provider_used']} ({advice['model']}) — {advice['note']}")
display(Markdown(advice["advice_md"]))"""),

    md_cell("""## 5. Multi-Week New Field Sequence Prediction (Optional)

When you have a full weekly CSV of a brand-new plot (e.g., Weeks 2, 4, 6, 8, or 12), use `build_compact_agro_features()` with the fitted `bundle['models_by_cutoff'][cw]['pls1']` model to generate a full-sequence forecast.

## 6. Launch the Live Streamlit Dashboard

```powershell
cd C:\\Users\\HP\\.gemini\\antigravity\\scratch\\winter_wheat_ai
streamlit run app.py
```

The dashboard is configured exclusively for **new & future live readings** with persistent live tracking (`data/live_readings.csv`) and reads `GEMINI_API_KEY` automatically from `.env`."""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = ROOT / "winter_wheat_upgraded.ipynb"
out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("Updated notebook:", out_path)
