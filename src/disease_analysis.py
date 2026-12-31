"""
Wheat Disease Risk Assessment & Statistical Trend Analysis Engine.

Scientific Honesty Note:
    `Winter_wheat_data.csv` does NOT include ground-truth field disease scores.
    Therefore, this module does NOT train a fake supervised disease classifier.
    Instead, it combines:
      1. Established plant-pathology epidemiological weather risk models (0-100):
         - Fusarium Head Blight (FHB / Scab) — heading/flowering wet+humid+warm window
         - Stripe (Yellow) Rust (Puccinia striiformis) — cool-mild + high RH / low DPD
         - Leaf (Brown) Rust (Puccinia triticina) — mild-warm + high RH + moisture
         - Septoria Tritici Blotch (Zymoseptoria tritici) — rain-splash + humidity
         - Powdery Mildew (Blumeria graminis) — mild + high RH + low wash-off + dense canopy
      2. Unsupervised plot-level canopy-stress anomaly detection using sensor-calibrated
         deviations in chlorophyll/greenness indices (CI_GREEN, GNDVI, NDVI) and
         spatial heterogeneity spikes (std / CV — early signature of focal lesions).
      3. Non-parametric Mann-Kendall trend test, Sen's slope, peak-risk episode
         detection, and short-horizon (7-day) damped trend projection.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

DISEASE_NAMES: List[str] = [
    "fusarium_head_blight",
    "stripe_rust",
    "leaf_rust",
    "septoria_blotch",
    "powdery_mildew",
]

DISEASE_LABELS: Dict[str, str] = {
    "fusarium_head_blight": "Fusarium Head Blight (FHB)",
    "stripe_rust": "Stripe (Yellow) Rust",
    "leaf_rust": "Leaf (Brown) Rust",
    "septoria_blotch": "Septoria Tritici Blotch",
    "powdery_mildew": "Powdery Mildew",
}


def _bell_score(x: np.ndarray, low: float, opt_low: float, opt_high: float, high: float) -> np.ndarray:
    """Piecewise-linear trapezoid response curve returning [0, 1]."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x, dtype=float)
    rise = (x > low) & (x < opt_low)
    plateau = (x >= opt_low) & (x <= opt_high)
    fall = (x > opt_high) & (x < high)
    out[rise] = (x[rise] - low) / max(opt_low - low, 1e-9)
    out[plateau] = 1.0
    out[fall] = (high - x[fall]) / max(high - opt_high, 1e-9)
    return np.clip(out, 0.0, 1.0)


def _ramp_score(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Monotonic ramp from 0 at `low` to 1 at `high`."""
    return np.clip((np.asarray(x, dtype=float) - low) / max(high - low, 1e-9), 0.0, 1.0)


def risk_tier(score: float) -> str:
    if score >= 70.0:
        return "Critical"
    if score >= 50.0:
        return "High"
    if score >= 30.0:
        return "Moderate"
    return "Low"


def mann_kendall_sens_slope(values: np.ndarray) -> Dict[str, float | str]:
    """
    Compute non-parametric Mann-Kendall trend via Kendall's tau (scipy) + Sen's median slope.
    """
    y = np.asarray(values, dtype=float)
    y = y[~np.isnan(y)]
    n = len(y)
    if n < 5 or np.std(y) < 1e-9:
        return {"tau": 0.0, "p_value": 1.0, "sens_slope_per_day": 0.0, "direction": "Stable"}

    t = np.arange(n, dtype=float)
    res = kendalltau(t, y)
    tau = float(res.statistic) if not np.isnan(res.statistic) else 0.0
    pval = float(res.pvalue) if not np.isnan(res.pvalue) else 1.0

    # Sen's slope = median pairwise slope
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((y[j] - y[i]) / (j - i))
    sens = float(np.median(slopes)) if slopes else 0.0

    if pval < 0.05 and tau > 0.15:
        direction = "Increasing"
    elif pval < 0.05 and tau < -0.15:
        direction = "Decreasing"
    elif abs(sens) >= 0.4 and tau > 0.1:
        direction = "Slightly Rising"
    elif abs(sens) >= 0.4 and tau < -0.1:
        direction = "Slightly Falling"
    else:
        direction = "Stable"
    return {
        "tau": round(tau, 3),
        "p_value": round(pval, 4),
        "sens_slope_per_day": round(sens, 3),
        "direction": direction,
    }


def compute_weather_disease_risk(daily_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily plot-level environmental disease risk scores (0-100) for all 5
    major winter wheat diseases, incorporating plot-specific heading timing and canopy density.
    """
    out = daily_panel[[
        "plot_id", "variety", "rep_var", "sensor", "date", "dah", "week_idx",
        "avg_air_temp", "humidity", "avg_soil_temp_8_in", "precip", "precip_mm_est",
        "solar_rad", "vpd_kpa", "dew_point_c", "dpd_c", "wet_day", "consec_wet_days",
        "NDVI_p95", "CI_GREEN_p95", "GNDVI_p95", "EVI2_p95",
        "NDVI_std", "CI_GREEN_std", "GNDVI_std", "NDVI_cv", "CI_GREEN_cv", "GNDVI_cv",
    ]].copy().sort_values(["plot_id", "date"]).reset_index(drop=True)

    # Sensor-calibrated canopy density percentile (0..1) per date/across season
    out["canopy_density_pct"] = out.groupby("date")["NDVI_p95"].rank(pct=True)

    # Precompute rolling weather features per plot (same weather, clean rolling windows)
    parts = []
    for pid, g in out.groupby("plot_id", sort=True):
        g = g.sort_values("date").copy()
        temp = g["avg_air_temp"].to_numpy()
        rh = g["humidity"].to_numpy()
        precip = g["precip"].to_numpy()
        solar = g["solar_rad"].to_numpy()
        dpd = g["dpd_c"].to_numpy()
        dah = g["dah"].to_numpy()
        canopy = g["canopy_density_pct"].to_numpy()

        # Rolling moisture persistence (3-day and 5-day)
        rh_3d = pd.Series(rh).rolling(3, min_periods=1).mean().to_numpy()
        rh_7d = pd.Series(rh).rolling(7, min_periods=1).mean().to_numpy()
        prec_3d = pd.Series(precip).rolling(3, min_periods=1).sum().to_numpy()
        prec_5d = pd.Series(precip).rolling(5, min_periods=1).sum().to_numpy()
        temp_3d = pd.Series(temp).rolling(3, min_periods=1).mean().to_numpy()
        temp_5d = pd.Series(temp).rolling(5, min_periods=1).mean().to_numpy()
        rain_days_5d = pd.Series((precip >= 0.05).astype(float)).rolling(5, min_periods=1).sum().to_numpy()
        heavy_rain_3d = pd.Series((precip >= 0.30).astype(float)).rolling(3, min_periods=1).sum().to_numpy()

        # 1. Fusarium Head Blight (FHB): De Wolf / heading-window moisture × warm temp
        #    Note: heavily gated by flowering/heading window (-10 to +16 days after heading)
        fhb_temp = _bell_score(temp_3d, 8.0, 18.0, 28.0, 34.0)
        fhb_rh = _ramp_score(rh_3d, 58.0, 86.0)
        fhb_rain = _ramp_score(prec_3d, 0.02, 0.70)
        fhb_stage = _bell_score(dah, -14.0, -3.0, 12.0, 24.0)  # peak susceptibility at anthesis
        fhb_raw = 100.0 * (0.35 * fhb_temp + 0.35 * fhb_rh + 0.30 * fhb_rain) * (0.20 + 0.80 * fhb_stage)

        # 2. Stripe (Yellow) Rust: thrives in cool-mild (8-20°C), high RH / low dew-point depression
        sr_temp = _bell_score(temp_3d, 3.0, 10.0, 17.5, 25.0)
        sr_rh = _ramp_score(rh_3d, 55.0, 84.0)
        sr_dew = 1.0 - _ramp_score(dpd, 1.5, 9.0)  # low T-Td => long dew duration
        sr_sun = 1.0 - 0.35 * _ramp_score(solar, 22.0, 32.0)  # strong UV slightly slows urediniospores
        sr_stage = _bell_score(dah, -45.0, -25.0, 20.0, 38.0)  # active from stem elongation to grain fill
        sr_raw = 100.0 * (0.35 * sr_temp + 0.30 * sr_rh + 0.25 * sr_dew + 0.10 * sr_sun) * (0.35 + 0.65 * sr_stage)

        # 3. Leaf (Brown) Rust: warmer optimum (14-26°C), high humidity & dew
        lr_temp = _bell_score(temp_5d, 8.0, 16.0, 24.0, 32.0)
        lr_rh = _ramp_score(rh_3d, 55.0, 85.0)
        lr_dew = 1.0 - _ramp_score(dpd, 2.0, 10.0)
        lr_stage = _bell_score(dah, -35.0, -10.0, 25.0, 42.0)
        lr_raw = 100.0 * (0.40 * lr_temp + 0.35 * lr_rh + 0.25 * lr_dew) * (0.35 + 0.65 * lr_stage)

        # 4. Septoria Tritici Blotch: rain-splash dispersal + sustained humidity, 10-22°C
        stb_temp = _bell_score(temp_5d, 5.0, 12.0, 21.0, 28.0)
        stb_rh = _ramp_score(rh_7d, 56.0, 82.0)
        stb_splash = _ramp_score(rain_days_5d, 0.0, 3.0) * 0.6 + _ramp_score(prec_5d, 0.05, 1.0) * 0.4
        stb_stage = _bell_score(dah, -45.0, -25.0, 25.0, 42.0)
        stb_raw = 100.0 * (0.30 * stb_temp + 0.30 * stb_rh + 0.40 * stb_splash) * (0.45 + 0.55 * stb_stage)

        # 5. Powdery Mildew: mild (13-22°C), high RH, dense canopy, inhibited by heavy wash-off rain
        pm_temp = _bell_score(temp_5d, 7.0, 14.0, 21.0, 28.0)
        pm_rh = _ramp_score(rh_3d, 55.0, 82.0)
        pm_dry_penalty = 1.0 - 0.55 * np.clip(heavy_rain_3d, 0.0, 1.0)
        pm_canopy = 0.55 + 0.45 * canopy
        pm_raw = 100.0 * (0.40 * pm_temp + 0.60 * pm_rh) * pm_dry_penalty * pm_canopy

        # Smooth 5-day epidemiological incubation index (represents cumulative infection pressure)
        g["fhb_raw"] = np.clip(fhb_raw, 0.0, 100.0)
        g["sr_raw"] = np.clip(sr_raw, 0.0, 100.0)
        g["lr_raw"] = np.clip(lr_raw, 0.0, 100.0)
        g["stb_raw"] = np.clip(stb_raw, 0.0, 100.0)
        g["pm_raw"] = np.clip(pm_raw, 0.0, 100.0)

        g["fusarium_head_blight"] = pd.Series(g["fhb_raw"]).ewm(span=5, adjust=False).mean().to_numpy()
        g["stripe_rust"] = pd.Series(g["sr_raw"]).ewm(span=6, adjust=False).mean().to_numpy()
        g["leaf_rust"] = pd.Series(g["lr_raw"]).ewm(span=6, adjust=False).mean().to_numpy()
        g["septoria_blotch"] = pd.Series(g["stb_raw"]).ewm(span=7, adjust=False).mean().to_numpy()
        g["powdery_mildew"] = pd.Series(g["pm_raw"]).ewm(span=6, adjust=False).mean().to_numpy()

        # Peak environmental risk across all 5 diseases
        d_mat = g[DISEASE_NAMES].to_numpy()
        g["env_max_risk"] = d_mat.max(axis=1)
        g["env_mean_risk"] = d_mat.mean(axis=1)
        g["top_disease"] = [DISEASE_LABELS[DISEASE_NAMES[i]] for i in d_mat.argmax(axis=1)]
        parts.append(g)

    risk_df = pd.concat(parts, ignore_index=True)

    # ---- Unsupervised Canopy-Stress Anomaly Score (per plot relative to peers & own history) ----
    # z-score of greenness on the SAME date across plots (negative => greener than average; flip sign)
    for col in ["CI_GREEN_p95", "GNDVI_p95", "NDVI_p95"]:
        peer_mean = risk_df.groupby("date")[col].transform("mean")
        peer_std = risk_df.groupby("date")[col].transform("std").replace(0, np.nan).fillna(1.0)
        risk_df[f"{col}_drop_z"] = np.clip(-(risk_df[col] - peer_mean) / peer_std, 0.0, 4.0)

    # Patchiness (higher CV relative to peer plots often signals focal lesions/lodging/stress)
    for col in ["CI_GREEN_cv", "NDVI_cv"]:
        peer_mean = risk_df.groupby("date")[col].transform("mean")
        peer_std = risk_df.groupby("date")[col].transform("std").replace(0, np.nan).fillna(1.0)
        risk_df[f"{col}_spike_z"] = np.clip((risk_df[col] - peer_mean) / peer_std, 0.0, 4.0)

    # Within-plot rolling 7-day sharp chlorophyll drop (faster than normal senescence before dah=20)
    anom_parts = []
    for pid, g in risk_df.groupby("plot_id", sort=True):
        g = g.sort_values("date").copy()
        ci_diff_7 = g["CI_GREEN_p95"].diff(7).fillna(0.0)
        # Only penalize rapid drop strongly during active green/grain-fill phase (dah <= 25)
        active = np.where(g["dah"].to_numpy() <= 25, 1.0, 0.3)
        rel_drop = np.clip((-ci_diff_7.to_numpy() / (g["CI_GREEN_p95"].rolling(7, min_periods=1).mean().to_numpy() + 1e-6)), 0.0, 0.5)
        g["rapid_chlor_drop_score"] = np.clip(rel_drop * 220.0 * active, 0.0, 100.0)

        peer_drop_z = (g["CI_GREEN_p95_drop_z"] + g["GNDVI_p95_drop_z"] + g["NDVI_p95_drop_z"]) / 3.0
        patch_z = (g["CI_GREEN_cv_spike_z"] + g["NDVI_cv_spike_z"]) / 2.0
        # Map z-score [0..3] -> [0..100]
        g["canopy_stress_score"] = np.clip(
            0.45 * (peer_drop_z / 2.5) * 100.0
            + 0.25 * (patch_z / 2.5) * 100.0
            + 0.30 * g["rapid_chlor_drop_score"],
            0.0,
            100.0,
        )
        # Composite alert: high environmental pressure amplified by observable canopy anomaly
        g["composite_alert_score"] = np.clip(
            0.65 * g["env_max_risk"] + 0.35 * g["canopy_stress_score"],
            0.0,
            100.0,
        )
        g["alert_tier"] = [risk_tier(v) for v in g["composite_alert_score"]]
        anom_parts.append(g)

    return pd.concat(anom_parts, ignore_index=True)


def compute_disease_trend_summary(risk_df: pd.DataFrame) -> pd.DataFrame:
    """
    Field-wide (trial-average) statistical trend summary for each disease across:
      - Full season (2022-05-12 to 2022-07-31)
      - Pre-heading / Vegetative (dah < -7)
      - Heading / Flowering (-7 <= dah <= 7)
      - Grain Fill / Late (dah > 7)
    """
    # Daily trial mean across all 20 plots
    daily_mean = risk_df.groupby("date", as_index=False)[DISEASE_NAMES + ["composite_alert_score", "canopy_stress_score", "dah"]].mean().sort_values("date")

    rows = []
    for dcol in DISEASE_NAMES + ["composite_alert_score"]:
        label = DISEASE_LABELS.get(dcol, "Composite Disease Alert")
        series = daily_mean[dcol].to_numpy()
        dates = daily_mean["date"].to_numpy()
        mk_all = mann_kendall_sens_slope(series)

        # Recent 14-day window trend
        recent = series[-14:]
        mk_rec = mann_kendall_sens_slope(recent)

        peak_idx = int(np.argmax(series))
        peak_val = float(series[peak_idx])
        peak_date = pd.Timestamp(dates[peak_idx]).strftime("%Y-%m-%d")
        high_days = int((series >= 50.0).sum())
        mod_days = int((series >= 30.0).sum())

        # Simple 7-day damped trend forecast from last 10 days (clamped to 0-100)
        last_10 = series[-10:]
        x10 = np.arange(len(last_10), dtype=float)
        slope_10 = float(np.polyfit(x10, last_10, 1)[0])
        forecast_7d = float(np.clip(series[-1] + slope_10 * 7.0 * 0.5, 0.0, 100.0))

        # Phase means
        pre_m = float(daily_mean.loc[daily_mean["dah"] < -7, dcol].mean())
        hd_m = float(daily_mean.loc[daily_mean["dah"].between(-7, 7), dcol].mean())
        gf_m = float(daily_mean.loc[daily_mean["dah"] > 7, dcol].mean())

        rows.append({
            "disease_key": dcol,
            "disease": label,
            "season_mean": round(float(np.mean(series)), 1),
            "peak_risk": round(peak_val, 1),
            "peak_tier": risk_tier(peak_val),
            "peak_date": peak_date,
            "days_mod_or_high": mod_days,
            "days_high_or_crit": high_days,
            "pre_heading_mean": round(pre_m, 1),
            "heading_mean": round(hd_m, 1),
            "grainfill_mean": round(gf_m, 1),
            "season_mk_tau": mk_all["tau"],
            "season_mk_pval": mk_all["p_value"],
            "season_trend": mk_all["direction"],
            "recent14d_slope": mk_rec["sens_slope_per_day"],
            "recent14d_trend": mk_rec["direction"],
            "current_score": round(float(series[-1]), 1),
            "forecast_7d_score": round(forecast_7d, 1),
        })

    return pd.DataFrame(rows)


def detect_risk_episodes(
    risk_df: pd.DataFrame,
    disease_col: str,
    threshold: float = 40.0,
    min_days: int = 2,
) -> List[Dict[str, object]]:
    """Detect contiguous calendar episodes where field-average risk exceeds `threshold`."""
    daily_mean = risk_df.groupby("date", as_index=False)[
        [disease_col, "avg_air_temp", "humidity", "precip"]
    ].mean().sort_values("date").reset_index(drop=True)

    above = (daily_mean[disease_col] >= threshold).to_numpy()
    episodes: List[Dict[str, object]] = []
    start = None
    for i, flag in enumerate(above):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if (i - start) >= min_days:
                seg = daily_mean.iloc[start:i]
                episodes.append({
                    "disease": DISEASE_LABELS.get(disease_col, disease_col),
                    "start_date": seg["date"].iloc[0].strftime("%Y-%m-%d"),
                    "end_date": seg["date"].iloc[-1].strftime("%Y-%m-%d"),
                    "duration_days": int(len(seg)),
                    "peak_risk": round(float(seg[disease_col].max()), 1),
                    "mean_temp_c": round(float(seg["avg_air_temp"].mean()), 1),
                    "mean_rh_pct": round(float(seg["humidity"].mean()), 1),
                    "total_precip": round(float(seg["precip"].sum()), 2),
                })
            start = None
    if start is not None and (len(above) - start) >= min_days:
        seg = daily_mean.iloc[start:]
        episodes.append({
            "disease": DISEASE_LABELS.get(disease_col, disease_col),
            "start_date": seg["date"].iloc[0].strftime("%Y-%m-%d"),
            "end_date": seg["date"].iloc[-1].strftime("%Y-%m-%d"),
            "duration_days": int(len(seg)),
            "peak_risk": round(float(seg[disease_col].max()), 1),
            "mean_temp_c": round(float(seg["avg_air_temp"].mean()), 1),
            "mean_rh_pct": round(float(seg["humidity"].mean()), 1),
            "total_precip": round(float(seg["precip"].sum()), 2),
        })
    return episodes


def assess_single_reading_disease_risk(
    air_temp_c: float,
    humidity_pct: float,
    precip: float,
    solar_rad: float,
    days_after_heading: float,
    ndvi_rel_pct: float = 0.5,
    canopy_cv_z: float = 0.0,
) -> Dict[str, Dict[str, float | str]]:
    """
    Quick single-reading risk estimate for live farmer input (Streamlit UI / CLI).
    Note: uses instantaneous readings as a proxy for the 3-5 day rolling window when
    historical readings aren't supplied.
    """
    from src.features import compute_dew_point_c

    dp = float(compute_dew_point_c(air_temp_c, humidity_pct))
    dpd = max(air_temp_c - dp, 0.0)
    rain_flag = 1.0 if precip >= 0.05 else 0.0

    scores = {
        "fusarium_head_blight": float(
            100.0 * (0.35 * _bell_score([air_temp_c], 8, 18, 28, 34)[0]
                     + 0.35 * _ramp_score([humidity_pct], 58, 86)[0]
                     + 0.30 * _ramp_score([precip * 2.5], 0.02, 0.70)[0])
            * (0.20 + 0.80 * _bell_score([days_after_heading], -14, -3, 12, 24)[0])
        ),
        "stripe_rust": float(
            100.0 * (0.35 * _bell_score([air_temp_c], 3, 10, 17.5, 25)[0]
                     + 0.30 * _ramp_score([humidity_pct], 55, 84)[0]
                     + 0.25 * (1.0 - _ramp_score([dpd], 1.5, 9.0)[0])
                     + 0.10 * (1.0 - 0.35 * _ramp_score([solar_rad], 22, 32)[0]))
            * (0.35 + 0.65 * _bell_score([days_after_heading], -45, -25, 20, 38)[0])
        ),
        "leaf_rust": float(
            100.0 * (0.40 * _bell_score([air_temp_c], 8, 16, 24, 32)[0]
                     + 0.35 * _ramp_score([humidity_pct], 55, 85)[0]
                     + 0.25 * (1.0 - _ramp_score([dpd], 2.0, 10.0)[0]))
            * (0.35 + 0.65 * _bell_score([days_after_heading], -35, -10, 25, 42)[0])
        ),
        "septoria_blotch": float(
            100.0 * (0.30 * _bell_score([air_temp_c], 5, 12, 21, 28)[0]
                     + 0.30 * _ramp_score([humidity_pct], 56, 82)[0]
                     + 0.40 * (rain_flag * 0.6 + _ramp_score([precip * 3.0], 0.05, 1.0)[0] * 0.4))
            * (0.45 + 0.55 * _bell_score([days_after_heading], -45, -25, 25, 42)[0])
        ),
        "powdery_mildew": float(
            100.0 * (0.40 * _bell_score([air_temp_c], 7, 14, 21, 28)[0]
                     + 0.60 * _ramp_score([humidity_pct], 55, 82)[0])
            * (1.0 - 0.55 * (1.0 if precip >= 0.30 else 0.0))
            * (0.55 + 0.45 * np.clip(ndvi_rel_pct, 0.0, 1.0))
        ),
    }

    patch_bonus = np.clip(canopy_cv_z, 0.0, 2.5) * 4.0
    out: Dict[str, Dict[str, float | str]] = {}
    for k, v in scores.items():
        val = round(float(np.clip(v + patch_bonus, 0.0, 100.0)), 1)
        out[k] = {"label": DISEASE_LABELS[k], "score": val, "tier": risk_tier(val)}
    return out
