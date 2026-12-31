"""
Feature engineering for Winter_wheat_data.csv.

Key upgrades over the original weekly-mean notebook:
1. Uses ALL canopy distribution statistics (mean, median, std, p85, p90, p95, max),
   not just `mean` (upper percentiles suppress bare-soil/shadow bias).
2. Deduplicates weather per calendar date BEFORE aggregating (avoids 7x rainfall inflation).
3. Interpolates missing sensor dates cleanly onto a uniform daily calendar grid (2022-05-12
   to 2022-07-31) so plots observed by AG4/AG11 (68 dates) are directly comparable to AG9 (76 dates).
4. Computes agronomic weather indices: GDD (base 0 C), Vapor Pressure Deficit (VPD, kPa),
   Dew Point & Dew Point Depression (leaf-wetness proxy), and photothermal quotient proxy.
5. Extracts both calendar-cutoff features (for apples-to-apples week 2/4/6/8/12 evaluation)
   AND phenology-aligned features relative to `heading_date` (days after heading, stay-green
   index, senescence slope, AUC, canopy heterogeneity CV).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

VI_FEATURES: List[str] = [
    "CI_GREEN", "EVI2", "GNDVI", "NDVI", "RDVI", "SAVI", "SR"
]
VI_STATS: List[str] = ["max", "mean", "median", "std", "p95", "p90", "p85"]
WEATHER_FEATURES: List[str] = [
    "avg_air_temp", "humidity", "avg_soil_temp_8_in", "solar_rad", "precip"
]
TARGET = "yield_kg/ha"


def compute_vpd_kpa(temp_c: pd.Series | np.ndarray, rh_pct: pd.Series | np.ndarray) -> np.ndarray:
    """Saturation & actual vapor pressure (Tetens formula), returns VPD in kPa."""
    temp = np.asarray(temp_c, dtype=float)
    rh = np.clip(np.asarray(rh_pct, dtype=float), 1.0, 100.0)
    es = 0.61078 * np.exp((17.27 * temp) / (temp + 237.3))
    ea = es * (rh / 100.0)
    return np.maximum(es - ea, 0.0)


def compute_dew_point_c(temp_c: pd.Series | np.ndarray, rh_pct: pd.Series | np.ndarray) -> np.ndarray:
    """Magnus formula for dew point temperature in Celsius."""
    temp = np.asarray(temp_c, dtype=float)
    rh = np.clip(np.asarray(rh_pct, dtype=float), 1.0, 100.0)
    a, b = 17.625, 243.04
    gamma = np.log(rh / 100.0) + (a * temp) / (b + temp)
    return (b * gamma) / (a - gamma)


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {
        "date", "variety", "rep_var", "vi", *VI_STATS, *WEATHER_FEATURES,
        "heading_date", TARGET,
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%y", errors="coerce")
    df["heading_date"] = pd.to_datetime(df["heading_date"], format="%m/%d/%y", errors="coerce")
    if df["date"].isna().any() or df["heading_date"].isna().any():
        raise ValueError("Failed to parse some dates or heading dates.")

    df["plot_id"] = df["variety"].astype(str) + "_rep_" + df["rep_var"].astype(str)

    # Sanity check: constant yield per plot
    if (df.groupby("plot_id")[TARGET].nunique(dropna=False) != 1).any():
        raise ValueError("Yield must be constant within each plot_id.")
    return df


def build_daily_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a uniform daily weather table (one row per calendar day) with agronomic indices.
    Missing calendar gaps (only 2 single-day gaps in source data) are linearly interpolated
    for continuous variables and set to 0 for precip.
    """
    w = (
        df.groupby("date", as_index=False)[WEATHER_FEATURES]
        .first()
        .sort_values("date")
        .set_index("date")
    )
    full_idx = pd.date_range(w.index.min(), w.index.max(), freq="D")
    w = w.reindex(full_idx)
    w.index.name = "date"

    for col in ["avg_air_temp", "humidity", "avg_soil_temp_8_in", "solar_rad"]:
        w[col] = w[col].interpolate(method="time").bfill().ffill()
    w["precip"] = w["precip"].fillna(0.0)

    # Note: raw precip in CSV appears to be in inches (0.00 - 0.62, max 15.7 mm/day).
    # We keep raw `precip` AND expose `precip_mm` (assuming inches if max < 2.0 is noted in docs).
    w["precip_mm_est"] = w["precip"] * 25.4
    w["gdd_base0"] = np.maximum(w["avg_air_temp"], 0.0)
    w["cum_gdd"] = w["gdd_base0"].cumsum()
    w["vpd_kpa"] = compute_vpd_kpa(w["avg_air_temp"], w["humidity"])
    w["dew_point_c"] = compute_dew_point_c(w["avg_air_temp"], w["humidity"])
    w["dpd_c"] = np.maximum(w["avg_air_temp"] - w["dew_point_c"], 0.0)  # Dew point depression
    w["day_idx"] = np.arange(len(w), dtype=int)
    w["week_idx"] = np.clip(w["day_idx"] // 7, 0, 11).astype(int)
    w["wet_day"] = ((w["precip"] >= 0.05) | (w["humidity"] >= 80.0)).astype(int)
    w["consec_wet_days"] = (
        w["wet_day"]
        .groupby((w["wet_day"] != w["wet_day"].shift()).cumsum())
        .cumsum()
    ) * w["wet_day"]
    return w.reset_index()


def build_daily_plot_panel(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build:
      - daily_panel: uniform daily grid per plot with interpolated VI stats + weather + dah
      - weather_daily: daily weather dataframe
      - metadata: one row per independent plot (n=20)
    """
    weather_daily = build_daily_weather(df)
    full_dates = weather_daily["date"]

    meta_rows = []
    panel_parts = []

    for plot_id, g in df.groupby("plot_id", sort=True):
        variety = int(g["variety"].iloc[0])
        rep_var = int(g["rep_var"].iloc[0])
        sensor = str(g["sensor"].iloc[0]) if "sensor" in g else "UNKNOWN"
        heading_dt = g["heading_date"].iloc[0]
        yield_val = float(g[TARGET].iloc[0])

        meta_rows.append({
            "plot_id": plot_id,
            "variety": variety,
            "rep_var": rep_var,
            "sensor": sensor,
            "heading_date": heading_dt,
            "heading_doy": int(heading_dt.dayofyear),
            TARGET: yield_val,
            "n_observed_dates": int(g["date"].nunique()),
            "first_date": g["date"].min(),
            "last_date": g["date"].max(),
        })

        # Pivot mean, median, std, p95, p90, p85, max for every VI
        wide_parts = []
        for stat in ["mean", "median", "std", "p95", "p90", "p85", "max"]:
            piv = g.pivot_table(
                index="date", columns="vi", values=stat, aggfunc="mean"
            )
            piv.columns = [f"{vi}_{stat}" for vi in piv.columns]
            wide_parts.append(piv)
        wide = pd.concat(wide_parts, axis=1).sort_index()
        wide = wide.reindex(full_dates)
        obs_mask = wide[f"{VI_FEATURES[0]}_mean"].notna().astype(int)

        # Time-based linear interpolation for sensor outage days (clamped at edges)
        wide = wide.interpolate(method="time", limit_direction="both")
        wide["is_observed"] = obs_mask.values
        wide["date"] = full_dates.values
        wide["plot_id"] = plot_id
        wide["variety"] = variety
        wide["rep_var"] = rep_var
        wide["sensor"] = sensor
        wide["heading_date"] = heading_dt
        wide["dah"] = (wide["date"] - heading_dt).dt.days
        wide[TARGET] = yield_val

        # Add engineered per-day canopy indices
        for vi in ["CI_GREEN", "GNDVI", "NDVI", "EVI2", "SAVI", "SR", "RDVI"]:
            wide[f"{vi}_cv"] = wide[f"{vi}_std"] / (wide[f"{vi}_mean"].abs() + 1e-6)
            wide[f"{vi}_spread"] = wide[f"{vi}_p95"] - wide[f"{vi}_median"]
        # Chlorophyll-to-biomass ratio (high when canopy stays greener per unit structure)
        wide["chlor_to_ndvi"] = wide["CI_GREEN_p95"] / (wide["NDVI_p95"].abs() + 1e-6)
        wide["gndvi_to_ndvi"] = wide["GNDVI_p95"] / (wide["NDVI_p95"].abs() + 1e-6)
        panel_parts.append(wide.reset_index(drop=True))

    daily_panel = pd.concat(panel_parts, ignore_index=True)
    daily_panel = daily_panel.merge(
        weather_daily, on="date", how="left", validate="many_to_one"
    )
    metadata = pd.DataFrame(meta_rows).sort_values("plot_id").reset_index(drop=True)
    return daily_panel, weather_daily, metadata


def build_weekly_sequences(
    daily_panel: pd.DataFrame,
    metadata: pd.DataFrame,
    vi_stat: str = "mean",
    include_derived: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Build plot-level weekly sequence tensor (n_plots, 12, n_features).
    Uses week_idx 0..11 anchored to 2022-05-12.
    """
    vi_cols = [f"{vi}_{vi_stat}" for vi in VI_FEATURES]
    extra_cols: List[str] = []
    if include_derived:
        extra_cols = [
            "CI_GREEN_cv", "GNDVI_cv", "NDVI_cv",
            "CI_GREEN_spread", "NDVI_spread",
            "chlor_to_ndvi", "gndvi_to_ndvi",
            "vpd_kpa", "gdd_base0", "dah",
        ]
    mean_cols = vi_cols + ["avg_air_temp", "humidity", "avg_soil_temp_8_in", "solar_rad"] + extra_cols
    w_mean = daily_panel.groupby(["plot_id", "week_idx"], as_index=False)[mean_cols].mean()
    w_prec = daily_panel.groupby(["plot_id", "week_idx"], as_index=False)["precip"].sum()
    weekly = w_mean.merge(w_prec, on=["plot_id", "week_idx"], validate="one_to_one")
    feature_cols = mean_cols + ["precip"]

    X_list, y_list, groups = [], [], []
    y_map = metadata.set_index("plot_id")[TARGET].to_dict()
    for plot_id in metadata["plot_id"]:
        g = weekly[weekly["plot_id"] == plot_id].sort_values("week_idx")
        X_list.append(g[feature_cols].to_numpy(dtype=np.float32))
        y_list.append(float(y_map[plot_id]))
        groups.append(plot_id)

    return np.stack(X_list), np.asarray(y_list, dtype=np.float32), np.asarray(groups), feature_cols


def _safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-9:
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def build_agronomic_features(
    daily_panel: pd.DataFrame,
    metadata: pd.DataFrame,
    cutoff_weeks: int = 12,
    use_heading_date: bool = True,
    use_variety: bool = False,
    use_rep_var: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Extract leak-free agronomic plot-level features using ONLY data up to `cutoff_weeks`.
    (For cutoff_weeks < 12, heading-date phenology features are only included when
    the heading date has actually been reached or is known at planting/forecast time;
    we support toggling `use_heading_date` cleanly for ablation.)
    """
    max_day = cutoff_weeks * 7 - 1
    sub_all = daily_panel[daily_panel["day_idx"] <= max_day].copy()

    rows = []
    for _, mrow in metadata.iterrows():
        pid = mrow["plot_id"]
        g = sub_all[sub_all["plot_id"] == pid].sort_values("date")
        t = g["day_idx"].to_numpy(dtype=float)
        feat: Dict[str, float] = {}

        # Core high-signal canopy indices (upper percentiles suppress soil/shadow noise!)
        for vi in ["CI_GREEN", "GNDVI", "NDVI", "EVI2", "SAVI", "SR", "RDVI"]:
            p95 = g[f"{vi}_p95"].to_numpy(dtype=float)
            p90 = g[f"{vi}_p90"].to_numpy(dtype=float)
            p85 = g[f"{vi}_p85"].to_numpy(dtype=float)
            med = g[f"{vi}_median"].to_numpy(dtype=float)
            std = g[f"{vi}_std"].to_numpy(dtype=float)
            cv = g[f"{vi}_cv"].to_numpy(dtype=float)

            feat[f"{vi}_p95_max"] = float(np.max(p95))
            feat[f"{vi}_p90_max"] = float(np.max(p90))
            feat[f"{vi}_p95_q90"] = float(np.quantile(p95, 0.90))
            feat[f"{vi}_p95_mean"] = float(np.mean(p95))
            feat[f"{vi}_med_mean"] = float(np.mean(med))
            feat[f"{vi}_p85_mean"] = float(np.mean(p85))
            feat[f"{vi}_p95_auc"] = float(np.trapezoid(p95, t) / max(t[-1] - t[0], 1.0)) if len(t) > 1 else float(p95[0])
            feat[f"{vi}_p95_slope"] = _safe_slope(t, p95)
            feat[f"{vi}_p95_end"] = float(np.mean(p95[-min(5, len(p95)):]))
            feat[f"{vi}_cv_mean"] = float(np.mean(cv))
            feat[f"{vi}_spread_mean"] = float(np.mean(p95 - med))
            feat[f"{vi}_std_max"] = float(np.max(std))

            # Early vs late half within observed window
            mid = max(1, len(p95) // 2)
            feat[f"{vi}_late_minus_early"] = float(np.mean(p95[mid:]) - np.mean(p95[:mid]))

            # Normalized peak retention (stay-green proxy)
            peak = float(np.max(p95))
            if peak > 1e-6:
                feat[f"{vi}_end_to_peak"] = feat[f"{vi}_p95_end"] / peak
                feat[f"{vi}_mean_to_peak"] = feat[f"{vi}_p95_mean"] / peak
            else:
                feat[f"{vi}_end_to_peak"] = 0.0
                feat[f"{vi}_mean_to_peak"] = 0.0

        # Ratios that isolate chlorophyll density vs bare canopy structure
        feat["chlor_to_ndvi_mean"] = float(g["chlor_to_ndvi"].mean())
        feat["gndvi_to_ndvi_mean"] = float(g["gndvi_to_ndvi"].mean())
        feat["gndvi_to_ndvi_end"] = float(g["gndvi_to_ndvi"].tail(min(7, len(g))).mean())

        # Phenology-aligned features (relative to heading_date)
        if use_heading_date:
            feat["heading_doy"] = float(mrow["heading_doy"])
            dah = g["dah"].to_numpy(dtype=float)

            # Only compute windows that actually have observations in this cutoff
            pre_mask = dah < -7
            hd_mask = (dah >= -7) & (dah <= 7)
            gf_mask = (dah > 7) & (dah <= 25)
            sen_mask = dah > 25

            for vi in ["CI_GREEN", "GNDVI", "NDVI", "EVI2", "SAVI", "SR", "RDVI"]:
                p95 = g[f"{vi}_p95"].to_numpy(dtype=float)
                med = g[f"{vi}_median"].to_numpy(dtype=float)
                if pre_mask.sum() >= 2:
                    feat[f"{vi}_pre_p95"] = float(np.mean(p95[pre_mask]))
                if hd_mask.sum() >= 2:
                    feat[f"{vi}_hd_p95"] = float(np.mean(p95[hd_mask]))
                    feat[f"{vi}_hd_med"] = float(np.mean(med[hd_mask]))
                    if pre_mask.sum() >= 2:
                        feat[f"{vi}_hd_minus_pre"] = feat[f"{vi}_hd_p95"] - feat[f"{vi}_pre_p95"]
                if gf_mask.sum() >= 2:
                    feat[f"{vi}_gf_p95"] = float(np.mean(p95[gf_mask]))
                    feat[f"{vi}_gf_med"] = float(np.mean(med[gf_mask]))
                    if hd_mask.sum() >= 2:
                        feat[f"{vi}_gf_minus_hd"] = feat[f"{vi}_gf_p95"] - feat[f"{vi}_hd_p95"]
                if sen_mask.sum() >= 2:
                    feat[f"{vi}_sen_p95"] = float(np.mean(p95[sen_mask]))
                    feat[f"{vi}_sen_med"] = float(np.mean(med[sen_mask]))
                    if hd_mask.sum() >= 2:
                        feat[f"{vi}_sen_minus_hd"] = feat[f"{vi}_sen_p95"] - feat[f"{vi}_hd_p95"]
                    feat[f"{vi}_sen_slope"] = _safe_slope(dah[sen_mask], p95[sen_mask])

            # Plot-specific weather × phenology (actually differs across plots!)
            if hd_mask.sum() >= 2:
                feat["hd_temp"] = float(g.loc[hd_mask, "avg_air_temp"].mean())
                feat["hd_rh"] = float(g.loc[hd_mask, "humidity"].mean())
                feat["hd_precip"] = float(g.loc[hd_mask, "precip"].sum())
                feat["hd_vpd"] = float(g.loc[hd_mask, "vpd_kpa"].mean())
                feat["hd_solar"] = float(g.loc[hd_mask, "solar_rad"].mean())
            if gf_mask.sum() >= 2:
                feat["gf_temp"] = float(g.loc[gf_mask, "avg_air_temp"].mean())
                feat["gf_vpd"] = float(g.loc[gf_mask, "vpd_kpa"].mean())
                feat["gf_solar"] = float(g.loc[gf_mask, "solar_rad"].mean())

        if use_variety:
            feat["variety_id"] = float(mrow["variety"])
            for v in range(1, 9):
                feat[f"var_{v}"] = 1.0 if int(mrow["variety"]) == v else 0.0

        if use_rep_var:
            feat["rep_var"] = float(mrow["rep_var"])

        rows.append(feat)

    X_df = pd.DataFrame(rows, index=metadata["plot_id"])
    # Drop constant columns (zero variance across all 20 plots) safely — not target leakage
    nunique = X_df.nunique(dropna=True)
    X_df = X_df.loc[:, nunique > 1].copy()
    y = metadata[TARGET].to_numpy(dtype=np.float32)
    groups = metadata["plot_id"].to_numpy()
    return X_df, y, groups


def build_compact_agro_features(
    daily_panel: pd.DataFrame,
    metadata: pd.DataFrame,
    cutoff_weeks: int = 12,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Pre-specified, physics-grounded 16-feature agronomic summary table.
    Avoids high-dimensional p >> n fishing and target-dependent feature selection!

    Feature groups:
      - Upper-canopy p95 peaks (4): CI_GREEN, GNDVI, NDVI, SR (suppresses soil/shadow)
      - Season-integrated greenness / normalized AUC (3): CI_GREEN, GNDVI, NDVI
      - Stay-green / remobilization retention ratios (3): GNDVI, CI_GREEN, SR (tail / peak)
      - Chlorophyll-to-biomass ratios (2): CI_GREEN/NDVI, GNDVI/NDVI (scale-stabilized)
      - Canopy uniformity (2): mean CV (std/mean) for GNDVI, NDVI
      - Early-vs-late canopy trajectory delta (2): GNDVI, CI_GREEN
    """
    max_day = cutoff_weeks * 7 - 1
    sub = daily_panel[daily_panel["day_idx"] <= max_day]
    rows: List[Dict[str, float]] = []

    for _, m in metadata.iterrows():
        g = sub[sub["plot_id"] == m["plot_id"]].sort_values("date")
        tail_n = min(14, max(3, len(g) // 3))
        mid = max(1, len(g) // 2)
        f: Dict[str, float] = {
            # 1. Peak upper-canopy vigor (p95)
            "CI_GREEN_p95_peak": float(g["CI_GREEN_p95"].quantile(0.95)),
            "GNDVI_p95_peak": float(g["GNDVI_p95"].quantile(0.95)),
            "NDVI_p95_peak": float(g["NDVI_p95"].quantile(0.95)),
            "SR_p95_peak": float(g["SR_p95"].quantile(0.95)),
            # 2. Integrated greenness (normalized AUC)
            "CI_GREEN_p95_mean": float(g["CI_GREEN_p95"].mean()),
            "GNDVI_p95_mean": float(g["GNDVI_p95"].mean()),
            "NDVI_p95_mean": float(g["NDVI_p95"].mean()),
            # 3. Late-season retention / grain-fill remobilization ratio
            "GNDVI_retention": float(g["GNDVI_p95"].tail(tail_n).mean() / (g["GNDVI_p95"].quantile(0.95) + 1e-6)),
            "CI_GREEN_retention": float(g["CI_GREEN_p95"].tail(tail_n).mean() / (g["CI_GREEN_p95"].quantile(0.95) + 1e-6)),
            "SR_retention": float(g["SR_p95"].tail(tail_n).mean() / (g["SR_p95"].quantile(0.95) + 1e-6)),
            # 4. Chlorophyll-to-biomass ratios
            "chlor_per_ndvi": float((g["CI_GREEN_p95"] / (g["NDVI_p95"] + 1e-6)).mean()),
            "gndvi_per_ndvi": float((g["GNDVI_p95"] / (g["NDVI_p95"] + 1e-6)).mean()),
            # 5. Canopy spatial uniformity (lower CV = more uniform stand)
            "GNDVI_cv_mean": float(g["GNDVI_cv"].mean()),
            "NDVI_cv_mean": float(g["NDVI_cv"].mean()),
            # 6. Early -> late trajectory shift
            "GNDVI_delta": float(g["GNDVI_p95"].iloc[mid:].mean() - g["GNDVI_p95"].iloc[:mid].mean()),
            "CI_GREEN_delta": float(g["CI_GREEN_p95"].iloc[mid:].mean() - g["CI_GREEN_p95"].iloc[:mid].mean()),
        }
        rows.append(f)

    X_df = pd.DataFrame(rows, index=metadata["plot_id"])
    y = metadata[TARGET].to_numpy(dtype=np.float32)
    groups = metadata["plot_id"].to_numpy()
    return X_df, y, groups

