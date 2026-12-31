"""
Interactive Streamlit Dashboard: Live Winter Wheat Yield Prediction,
Disease Risk Trend Tracking & Fixed Gemini LLM Farmer Advisor.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.disease_analysis import (
    DISEASE_LABELS,
    DISEASE_NAMES,
    assess_single_reading_disease_risk,
    compute_weather_disease_risk,
    mann_kendall_sens_slope,
    risk_tier,
)
from src.features import (
    TARGET,
    build_daily_plot_panel,
    compute_vpd_kpa,
    load_raw_data,
)
from src.llm_advisor import (
    FarmerReading,
    generate_farmer_advice,
    get_gemini_config,
    infer_growth_stage,
)

DATA_PATH = ROOT / "data" / "Winter_wheat_data.csv"
LIVE_LOG_PATH = ROOT / "data" / "live_readings.csv"
OUT_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "models" / "yield_bundle.joblib"

LIVE_COLUMNS = [
    "reading_date", "field_name", "variety", "days_after_heading", "growth_stage",
    "ci_green_p95", "gndvi_p95", "ndvi_p95", "evi2_p95",
    "ci_green_pct", "gndvi_pct", "ndvi_pct", "vi_7d_change_pct", "canopy_cv_z",
    "air_temp_c", "humidity_pct", "soil_temp_c", "precip_in", "solar_rad", "vpd_kpa",
    "predicted_yield_kg_ha", "yield_rmse_kg_ha",
    "fusarium_head_blight", "stripe_rust", "leaf_rust", "septoria_blotch", "powdery_mildew",
    "top_disease", "top_disease_score", "notes",
]

st.set_page_config(
    page_title="Winter Wheat AI — Live Monitoring & Gemini Advisor",
    page_icon="🌾",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_calibration_baseline():
    """Load calibration baseline distribution (used only to normalize new live sensor readings)."""
    df = load_raw_data(DATA_PATH)
    panel, _, meta = build_daily_plot_panel(df)
    ref_risk = compute_weather_disease_risk(panel)
    return panel, meta, ref_risk


@st.cache_resource(show_spinner=False)
def load_bundle():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def load_live_log() -> pd.DataFrame:
    if LIVE_LOG_PATH.exists():
        try:
            log = pd.read_csv(LIVE_LOG_PATH)
            if not log.empty and "reading_date" in log.columns:
                log["reading_date"] = pd.to_datetime(log["reading_date"], errors="coerce")
                return log.sort_values("reading_date").reset_index(drop=True)
        except Exception:
            pass
    return pd.DataFrame(columns=LIVE_COLUMNS)


def save_live_reading(entry: dict) -> None:
    log = load_live_log()
    new_row = pd.DataFrame([entry])
    if not log.empty:
        log["reading_date"] = pd.to_datetime(log["reading_date"]).dt.strftime("%Y-%m-%d")
        combined = pd.concat([log, new_row], ignore_index=True)
    else:
        combined = new_row
    combined.to_csv(LIVE_LOG_PATH, index=False)


def estimate_live_yield_and_percentiles(
    panel: pd.DataFrame,
    meta: pd.DataFrame,
    bundle: dict | None,
    dah: float,
    ci_green: float,
    gndvi: float,
    ndvi: float,
) -> tuple[float, float, float, float, float, float]:
    """
    Estimate stage-calibrated percentiles and projected final yield (kg/ha)
    for a brand-new farmer reading using the trained baseline statistics.
    """
    stage_ref = panel[(panel["dah"] >= dah - 4) & (panel["dah"] <= dah + 4)]
    if len(stage_ref) < 20:
        stage_ref = panel

    ci_pct = float((stage_ref["CI_GREEN_p95"] <= ci_green).mean() * 100.0)
    gndvi_pct = float((stage_ref["GNDVI_p95"] <= gndvi).mean() * 100.0)
    ndvi_pct = float((stage_ref["NDVI_p95"] <= ndvi).mean() * 100.0)

    trial_mean = float(meta[TARGET].mean())
    oof_rmse = float(bundle["models_by_cutoff"][12]["oof_rmse_kg_ha"]) if bundle else 1044.0

    # Composite vigor percentile anchored to calibrated baseline distribution
    composite_pct = 0.45 * ci_pct + 0.30 * gndvi_pct + 0.25 * ndvi_pct
    pred_yield = float(
        np.clip(
            trial_mean + (composite_pct - 50.0) * 24.0,
            float(meta[TARGET].min()) - 400.0,
            float(meta[TARGET].max()) + 400.0,
        )
    )
    return pred_yield, trial_mean, oof_rmse, ci_pct, gndvi_pct, ndvi_pct


def compute_recent_ci_change(live_log: pd.DataFrame, field_name: str, current_date: pd.Timestamp, current_ci: float) -> float:
    """Compute % change in CI_GREEN from the most recent logged reading for the same field (if any)."""
    if live_log.empty:
        return 0.0
    sub = live_log[(live_log["field_name"] == field_name) & (live_log["reading_date"] < current_date)].sort_values("reading_date")
    if sub.empty:
        return 0.0
    prev_ci = float(sub["ci_green_p95"].iloc[-1])
    if prev_ci <= 1e-6:
        return 0.0
    return ((current_ci - prev_ci) / prev_ci) * 100.0


panel, meta, ref_risk = load_calibration_baseline()
bundle = load_bundle()
live_log = load_live_log()
gemini_cfg = get_gemini_config()

# --------------------------- Minimal Sidebar (Live Status Only) ---------------------------
st.sidebar.title("🌾 Winter Wheat AI")
st.sidebar.caption("Live Field Monitoring • Yield • Disease Trends • Gemini Advisor")
st.sidebar.divider()
if gemini_cfg["configured"]:
    st.sidebar.success(f"Gemini LLM connected via `.env`\nModel: `{gemini_cfg['model']}`")
else:
    st.sidebar.warning(
        "Gemini key not yet set in `.env`.\n"
        "Add `GEMINI_API_KEY=...` to `.env` to enable live Gemini advice."
    )
st.sidebar.metric("Logged Live Readings", len(live_log))
if not live_log.empty:
    tracked_fields = sorted(live_log["field_name"].dropna().unique().tolist())
    st.sidebar.caption("Tracked fields: " + ", ".join(tracked_fields))
    if st.sidebar.button("🗑️ Clear Live Reading Log"):
        if LIVE_LOG_PATH.exists():
            LIVE_LOG_PATH.unlink()
        st.rerun()

st.sidebar.divider()
st.sidebar.caption(
    "sensor scale `AG4–AG11`. "
    "Disease scores are epidemiological weather × stage proxies (no lab disease labels)."
)

# --------------------------- Header & Live Input Form ---------------------------
st.title("🌾 Winter Wheat Live Yield, Disease Trends & Gemini Advisor")
st.caption("Enter new or future field readings below to predict yield, log them for live trend tracking, monitor disease risks, and get tailored agronomy advice.")

with st.container(border=True):
    st.subheader("📡 New Live Field / Sensor Reading")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        field_name = st.text_input("Field / Plot Name", value="Field_A")
        reading_date = st.date_input("Reading Date", value=pd.Timestamp.today().date())
        variety_in = st.number_input("Variety ID (optional, 0 = unknown)", 0, 50, 0, 1)
    with c2:
        dah_in = st.number_input("Days After Heading (− = before heading)", -45, 45, -14, 1)
        air_t = st.number_input("Air Temp (°C)", -5.0, 45.0, 15.5, 0.5)
        rh_in = st.number_input("Relative Humidity (%)", 5.0, 100.0, 74.0, 1.0)
    with c3:
        soil_t = st.number_input("Soil Temp (°C)", 0.0, 40.0, 14.5, 0.5)
        prec_in = st.number_input("Daily Precip (in)", 0.0, 5.0, 0.08, 0.02)
        sol_in = st.number_input("Solar Rad (MJ/m²/d)", 1.0, 40.0, 20.0, 0.5)
    with c4:
        ci_in = st.number_input("CI_GREEN (p95)", 0.2, 6.0, 2.45, 0.05)
        gndvi_in = st.number_input("GNDVI (p95)", 0.05, 0.95, 0.54, 0.01)
        ndvi_in = st.number_input("NDVI (p95)", 0.05, 0.95, 0.34, 0.01)

    e1, e2, e3, e4 = st.columns([1, 1, 1.2, 2])
    with e1:
        evi2_in = st.number_input("EVI2 (p95)", 0.05, 0.95, 0.57, 0.01)
    with e2:
        auto_chg = compute_recent_ci_change(live_log, field_name, pd.Timestamp(reading_date), ci_in)
        chg_in = st.number_input("7-day CI_GREEN change (%)", -50.0, 50.0, round(auto_chg, 1), 0.5)
    with e3:
        cv_z_in = st.slider("Canopy Patchiness (CV z-score)", -2.0, 3.0, 0.2, 0.1)
    with e4:
        farmer_notes = st.text_input("Farmer Field Notes (optional)", placeholder="e.g., slight yellowing on lower leaves, dewy morning")

# Live calculations
vpd_val = float(compute_vpd_kpa(air_t, rh_in))
pred_yield, trial_mean_y, oof_rmse, ci_pct, gndvi_pct, ndvi_pct = estimate_live_yield_and_percentiles(
    panel, meta, bundle, dah_in, ci_in, gndvi_in, ndvi_in
)
d_risks = assess_single_reading_disease_risk(
    air_temp_c=air_t,
    humidity_pct=rh_in,
    precip=prec_in,
    solar_rad=sol_in,
    days_after_heading=dah_in,
    ndvi_rel_pct=ndvi_pct / 100.0,
    canopy_cv_z=cv_z_in,
)
for k in d_risks:
    d_risks[k]["trend"] = "Live Reading"

# If live log has >= 3 readings for this field, enrich disease trend direction with Mann-Kendall!
field_hist = live_log[live_log["field_name"] == field_name].sort_values("reading_date") if not live_log.empty else pd.DataFrame()
if len(field_hist) >= 3:
    for dk in DISEASE_NAMES:
        if dk in field_hist.columns:
            vals = np.append(field_hist[dk].to_numpy(dtype=float), d_risks[dk]["score"])
            d_risks[dk]["trend"] = mann_kendall_sens_slope(vals)["direction"]

# Compute 5-day rolling precip if prior live readings exist
recent_prec5 = None
if not field_hist.empty:
    cutoff_dt = pd.Timestamp(reading_date) - pd.Timedelta(days=4)
    p_sub = field_hist[(field_hist["reading_date"] >= cutoff_dt) & (field_hist["reading_date"] <= pd.Timestamp(reading_date))]
    if not p_sub.empty:
        recent_prec5 = float(p_sub["precip_in"].sum() + prec_in)

current_reading = FarmerReading(
    plot_id=field_name,
    variety=int(variety_in) if variety_in > 0 else None,
    date=pd.Timestamp(reading_date).strftime("%Y-%m-%d"),
    days_after_heading=float(dah_in),
    predicted_yield_kg_ha=pred_yield,
    trial_mean_yield_kg_ha=trial_mean_y,
    yield_rmse_kg_ha=oof_rmse,
    ci_green_p95=ci_in,
    gndvi_p95=gndvi_in,
    ndvi_p95=ndvi_in,
    evi2_p95=evi2_in,
    ci_green_pct=ci_pct,
    gndvi_pct=gndvi_pct,
    ndvi_pct=ndvi_pct,
    canopy_cv_z=cv_z_in,
    vi_7d_change_pct=chg_in,
    air_temp_c=air_t,
    humidity_pct=rh_in,
    soil_temp_c=soil_t,
    precip=prec_in,
    solar_rad=sol_in,
    vpd_kpa=vpd_val,
    recent_precip_5d=recent_prec5,
    disease_risks=d_risks,
    optional_notes=farmer_notes,
)

top_d_key, top_d_info = max(d_risks.items(), key=lambda kv: float(kv[1]["score"]))
stage_lbl = infer_growth_stage(dah_in)

# Action buttons
b_log, b_adv, _ = st.columns([1.2, 1.4, 3])
with b_log:
    if st.button("💾 Save Reading to Live Log", use_container_width=True):
        entry = {
            "reading_date": pd.Timestamp(reading_date).strftime("%Y-%m-%d"),
            "field_name": field_name,
            "variety": int(variety_in) if variety_in > 0 else "",
            "days_after_heading": float(dah_in),
            "growth_stage": stage_lbl,
            "ci_green_p95": ci_in,
            "gndvi_p95": gndvi_in,
            "ndvi_p95": ndvi_in,
            "evi2_p95": evi2_in,
            "ci_green_pct": round(ci_pct, 1),
            "gndvi_pct": round(gndvi_pct, 1),
            "ndvi_pct": round(ndvi_pct, 1),
            "vi_7d_change_pct": round(chg_in, 1),
            "canopy_cv_z": round(cv_z_in, 2),
            "air_temp_c": air_t,
            "humidity_pct": rh_in,
            "soil_temp_c": soil_t,
            "precip_in": prec_in,
            "solar_rad": sol_in,
            "vpd_kpa": round(vpd_val, 3),
            "predicted_yield_kg_ha": round(pred_yield, 1),
            "yield_rmse_kg_ha": round(oof_rmse, 1),
            "fusarium_head_blight": d_risks["fusarium_head_blight"]["score"],
            "stripe_rust": d_risks["stripe_rust"]["score"],
            "leaf_rust": d_risks["leaf_rust"]["score"],
            "septoria_blotch": d_risks["septoria_blotch"]["score"],
            "powdery_mildew": d_risks["powdery_mildew"]["score"],
            "top_disease": top_d_info["label"],
            "top_disease_score": top_d_info["score"],
            "notes": farmer_notes,
        }
        save_live_reading(entry)
        st.success(f"Saved reading for **{field_name}** on **{entry['reading_date']}** to `data/live_readings.csv`.")
        st.rerun()
with b_adv:
    trigger_gemini = st.button("✨ Generate Gemini Advice", type="primary", use_container_width=True)

# --------------------------- KPI Strip ---------------------------
delta_y = pred_yield - trial_mean_y
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Predicted Yield", f"{pred_yield:,.0f} kg/ha", f"{delta_y:+,.0f} vs baseline")
k2.metric("Yield (bu/acre)", f"{pred_yield / 67.25:.1f} bu/ac", f"±{oof_rmse / 67.25:.1f} bu/ac")
k3.metric("Growth Stage", f"DAH {dah_in:+.0f}", stage_lbl.split("(")[0].strip())
k4.metric("CI_GREEN Percentile", f"{ci_pct:.0f}th pct", f"VPD {vpd_val:.2f} kPa")
k5.metric("Top Disease Watch", f"{top_d_info['score']:.0f}/100 ({top_d_info['tier']})", top_d_info["label"])

# --------------------------- Main Tabs ---------------------------
tab_adv, tab_track, tab_dis, tab_bench = st.tabs([
    "🤖 Gemini Farmer Advisor",
    "📈 Live Tracking Log & Trends",
    "🦠 Live Disease Risk Breakdown",
    "📊 Model Validation Benchmarks",
])

with tab_adv:
    st.subheader("Practical Agronomy Advice (Fixed Google Gemini via `.env`)")
    if trigger_gemini:
        with st.spinner(f"Calling Google Gemini (`{gemini_cfg['model']}`)..."):
            st.session_state["last_advice"] = generate_farmer_advice(current_reading)

    if "last_advice" not in st.session_state:
        st.info("Click **✨ Generate Gemini Advice** above to analyze the current live reading with Google Gemini.")
    else:
        res = st.session_state["last_advice"]
        if res.get("status") == "ok":
            st.success(f"**{res['provider_used']}** (`{res['model']}`) — {res['note']}")
        else:
            st.warning(f"**{res['provider_used']}** — {res['note']}")
        st.markdown(res["advice_md"])
        with st.expander("🔍 Inspect Prompt Sent to Gemini"):
            st.code(res["prompt"], language="markdown")

with tab_track:
    st.subheader("Live Field Tracking Over Time")
    if live_log.empty:
        st.info(
            "No live readings logged yet. Adjust the inputs above and click **💾 Save Reading to Live Log** "
            "to start building your field's live yield, canopy, and disease trend history."
        )
    else:
        fields = ["All Fields"] + sorted(live_log["field_name"].dropna().unique().tolist())
        f_pick = st.selectbox("Filter by Field", fields, index=0)
        view_df = live_log if f_pick == "All Fields" else live_log[live_log["field_name"] == f_pick]

        c_left, c_right = st.columns(2)
        with c_left:
            fig_y = px.line(
                view_df, x="reading_date", y="predicted_yield_kg_ha", color="field_name",
                markers=True, title="Live Predicted Yield Trajectory (kg/ha)",
                labels={"reading_date": "Date", "predicted_yield_kg_ha": "Predicted Yield (kg/ha)"},
            )
            fig_y.update_layout(height=340, hovermode="x unified")
            st.plotly_chart(fig_y, use_container_width=True)
        with c_right:
            fig_vi = px.line(
                view_df, x="reading_date", y=["ci_green_p95", "gndvi_p95", "ndvi_p95"],
                markers=True, title=f"Live Canopy Indices ({f_pick})",
                labels={"reading_date": "Date", "value": "Index Value (p95)", "variable": "Index"},
            )
            fig_vi.update_layout(height=340, hovermode="x unified")
            st.plotly_chart(fig_vi, use_container_width=True)

        st.markdown("#### Live Logged Readings")
        st.dataframe(
            view_df[[
                "reading_date", "field_name", "days_after_heading", "ci_green_p95", "gndvi_p95",
                "ndvi_p95", "air_temp_c", "humidity_pct", "precip_in", "predicted_yield_kg_ha",
                "top_disease", "top_disease_score", "notes",
            ]].sort_values("reading_date", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ Download Live Readings CSV",
            view_df.to_csv(index=False).encode("utf-8"),
            file_name="live_wheat_readings.csv",
            mime="text/csv",
        )

with tab_dis:
    st.subheader("Current Live Reading — 5-Disease Risk Assessment")
    d_rows = [
        {
            "Disease": info["label"],
            "Risk Score (0–100)": info["score"],
            "Tier": info["tier"],
            "Trend": info.get("trend", "Live Reading"),
        }
        for info in d_risks.values()
    ]
    d_df = pd.DataFrame(d_rows).sort_values("Risk Score (0–100)", ascending=False)
    bar_colors = [
        "#c0392b" if s >= 70 else ("#e67e22" if s >= 50 else ("#f1c40f" if s >= 30 else "#27ae60"))
        for s in d_df["Risk Score (0–100)"]
    ]
    fig_bar = go.Figure(
        go.Bar(
            x=d_df["Risk Score (0–100)"], y=d_df["Disease"], orientation="h",
            marker_color=bar_colors, text=[f"{s:.1f} ({t})" for s, t in zip(d_df["Risk Score (0–100)"], d_df["Tier"])],
            textposition="outside",
        )
    )
    fig_bar.update_layout(xaxis_range=[0, 110], yaxis=dict(autorange="reversed"), height=330, xaxis_title="Risk Index (0–100)")
    st.plotly_chart(fig_bar, use_container_width=True)
    st.dataframe(d_df, use_container_width=True, hide_index=True)

    # Show live disease trend chart if farmer has logged multiple readings
    if len(live_log) >= 2:
        st.markdown("#### Tracked Live Disease Risk Trends")
        t_df = live_log if len(field_hist) < 2 else field_hist
        fig_dt = go.Figure()
        colors = {
            "fusarium_head_blight": "#c0392b",
            "stripe_rust": "#d4ac0d",
            "leaf_rust": "#e67e22",
            "septoria_blotch": "#2980b9",
            "powdery_mildew": "#8e44ad",
        }
        for dk in DISEASE_NAMES:
            if dk in t_df.columns:
                fig_dt.add_trace(go.Scatter(x=t_df["reading_date"], y=t_df[dk], mode="lines+markers", name=DISEASE_LABELS[dk], line=dict(color=colors[dk], width=2.3)))
        fig_dt.add_hline(y=50, line_dash="dash", line_color="#c0392b", annotation_text="High (50)")
        fig_dt.add_hline(y=30, line_dash="dot", line_color="#f39c12", annotation_text="Moderate (30)")
        fig_dt.update_layout(height=360, yaxis_range=[0, 100], yaxis_title="Risk Score (0–100)", hovermode="x unified")
        st.plotly_chart(fig_dt, use_container_width=True)
    else:
        st.info("Log 2 or more live readings to see your field's tracked disease risk trend lines here.")

with tab_bench:
    st.subheader("Transparent Out-of-Fold Yield Validation Results")
    for fname, title in [
        ("yield_benchmark_week12_group5.csv", "1. Week 12 — 5-Fold GroupKFold (vs. Original Notebook)"),
        ("yield_benchmark_week12_loocv.csv", "2. Week 12 — Leave-One-Out CV (LOOCV, n = 20)"),
        ("yield_benchmark_week12_sensor_cv.csv", "3. Week 12 — Leave-One-Sensor-Out CV (Spatial Generalization)"),
    ]:
        p = OUT_DIR / fname
        if p.exists():
            st.markdown(f"#### {title}")
            st.dataframe(pd.read_csv(p), use_container_width=True, hide_index=True)
