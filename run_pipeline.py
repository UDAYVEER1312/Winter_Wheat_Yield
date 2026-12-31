"""
End-to-end Winter Wheat AI Pipeline:
  1. Upgraded leak-free Yield Prediction benchmark (Weeks 2, 4, 6, 8, 12 + LOOCV + Leave-One-Sensor-Out)
  2. Saves ready-to-use fitted inference models (fixes broken final cell of original notebook)
  3. Wheat Disease Risk & Statistical Trend Analysis (5 diseases + canopy stress anomaly)
  4. Sample LLM / Agronomy Expert Farmer Advisory reports
  5. Six publication-quality figures for Term_Paper_AIPC403
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.model_selection import GroupKFold, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.disease_analysis import (
    DISEASE_LABELS,
    DISEASE_NAMES,
    compute_disease_trend_summary,
    compute_weather_disease_risk,
    detect_risk_episodes,
)
from src.features import (
    TARGET,
    build_compact_agro_features,
    build_daily_plot_panel,
    build_weekly_sequences,
    load_raw_data,
)
from src.llm_advisor import FarmerReading, generate_farmer_advice
from src.yield_models import (
    CompactAttentionGRU,
    CompactTemporalCNN,
    RANDOM_SEED,
    calc_metrics,
    fit_predict_orig_lstm,
    fit_predict_torch_ensemble,
)

DATA_PATH = ROOT / "data" / "Winter_wheat_data.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
MODEL_DIR = ROOT / "models"
for d in (OUT_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 140, "savefig.bbox": "tight", "font.size": 10})


def run_compact_benchmark(
    X_orig: np.ndarray,
    X_p95: np.ndarray,
    panel: pd.DataFrame,
    meta: pd.DataFrame,
    cutoff_weeks: int,
    cv_mode: str = "group5",
    run_neural: bool = True,
):
    X_c_df, y, groups = build_compact_agro_features(panel, meta, cutoff_weeks=cutoff_weeks)
    X_c = X_c_df.to_numpy(dtype=float)
    sensors = meta["sensor"].to_numpy()
    X_orig_cut = X_orig[:, :cutoff_weeks, :]
    X_p95_cut = X_p95[:, :cutoff_weeks, :]

    if cv_mode == "group5":
        splits = list(GroupKFold(n_splits=5).split(X_c, y, groups))
    elif cv_mode == "loocv":
        splits = list(LeaveOneOut().split(X_c, y))
    elif cv_mode == "sensor":
        splits = list(GroupKFold(n_splits=5).split(X_c, y, sensors))
    else:
        raise ValueError(cv_mode)

    builders = {
        "PLS-1 (compact)": lambda: Pipeline([("sc", StandardScaler()), ("r", PLSRegression(n_components=1))]),
        "Ridge-30 (compact)": lambda: Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=30.0))]),
        "BayesRidge (compact)": lambda: Pipeline([("sc", StandardScaler()), ("r", BayesianRidge())]),
        "SVR-Linear (compact)": lambda: Pipeline([("sc", StandardScaler()), ("r", SVR(kernel="linear", C=300.0, epsilon=100.0))]),
        "ExtraTrees (compact)": lambda: ExtraTreesRegressor(n_estimators=250, max_depth=3, min_samples_leaf=2, random_state=RANDOM_SEED),
    }

    oof: dict[str, np.ndarray] = {
        "Median baseline": np.full(len(y), np.nan),
        "Ridge (original)": np.full(len(y), np.nan),
    }
    if run_neural:
        oof["LSTM (original)"] = np.full(len(y), np.nan)
        oof["Attn-GRU (p95+derived)"] = np.full(len(y), np.nan)
        oof["1D-CNN (p95+derived)"] = np.full(len(y), np.nan)
    for k in builders:
        oof[k] = np.full(len(y), np.nan)

    for fold_idx, (tr, te) in enumerate(splits, start=1):
        oof["Median baseline"][te] = np.median(y[tr])

        # Original flattened Ridge (mean VIs + weather)
        rs = StandardScaler()
        Xtr_f = rs.fit_transform(X_orig_cut[tr].reshape(len(tr), -1))
        Xte_f = rs.transform(X_orig_cut[te].reshape(len(te), -1))
        oof["Ridge (original)"][te] = Ridge(alpha=10.0).fit(Xtr_f, y[tr]).predict(Xte_f)

        if run_neural:
            oof["LSTM (original)"][te] = fit_predict_orig_lstm(
                X_orig_cut[tr], y[tr], groups[tr], X_orig_cut[te], seed=RANDOM_SEED + fold_idx
            )
            oof["Attn-GRU (p95+derived)"][te] = fit_predict_torch_ensemble(
                lambda nf: CompactAttentionGRU(nf, hidden_size=8, dropout=0.35),
                X_p95_cut[tr], y[tr], X_p95_cut[te],
                seeds=(11, 29, 47), max_epochs=140, lr=0.01, weight_decay=3e-2, jitter_std=0.10,
            )
            oof["1D-CNN (p95+derived)"][te] = fit_predict_torch_ensemble(
                lambda nf: CompactTemporalCNN(nf, channels=8, dropout=0.35),
                X_p95_cut[tr], y[tr], X_p95_cut[te],
                seeds=(13, 31, 53), max_epochs=140, lr=0.01, weight_decay=3e-2, jitter_std=0.10,
            )

        for name, b in builders.items():
            m = b()
            m.fit(X_c[tr], y[tr])
            oof[name][te] = np.ravel(m.predict(X_c[te]))

    # Fixed equal-weight ensemble (no target-tuned weights!)
    oof["Agro Ensemble (PLS+Ridge+BR)"] = np.mean([
        oof["PLS-1 (compact)"],
        oof["Ridge-30 (compact)"],
        oof["BayesRidge (compact)"],
    ], axis=0)

    rows = []
    for name, preds in oof.items():
        if np.isnan(preds).any():
            continue
        rows.append({
            "cv_mode": cv_mode,
            "cutoff_weeks": cutoff_weeks,
            "model": name,
            **calc_metrics(y, preds),
        })
    return pd.DataFrame(rows).sort_values("RMSE_kg_ha").reset_index(drop=True), oof, X_c_df, y, groups


def plot_01_model_comparison(res12: pd.DataFrame) -> None:
    dfp = res12.sort_values("RMSE_kg_ha", ascending=True).copy()
    colors = []
    for m in dfp["model"]:
        if "PLS-1" in m or "Agro Ensemble" in m:
            colors.append("#1f7a4c")
        elif "original" in m:
            colors.append("#c0392b")
        elif "Median" in m:
            colors.append("#7f8c8d")
        elif "GRU" in m or "CNN" in m:
            colors.append("#8e44ad")
        else:
            colors.append("#2980b9")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    axes[0].barh(dfp["model"], dfp["RMSE_kg_ha"], color=colors)
    axes[0].set_title("RMSE (kg/ha) — Lower is Better")
    axes[0].set_xlabel("RMSE (kg/ha)")
    for i, v in enumerate(dfp["RMSE_kg_ha"]):
        axes[0].text(v + 12, i, f"{v:.0f}", va="center", fontsize=8.5)

    axes[1].barh(dfp["model"], dfp["MAE_kg_ha"], color=colors)
    axes[1].set_title("MAE (kg/ha) — Lower is Better")
    axes[1].set_xlabel("MAE (kg/ha)")
    for i, v in enumerate(dfp["MAE_kg_ha"]):
        axes[1].text(v + 10, i, f"{v:.0f}", va="center", fontsize=8.5)

    axes[2].barh(dfp["model"], dfp["R2"], color=colors)
    axes[2].axvline(0.0, color="#2c3e50", linestyle="--", linewidth=1)
    axes[2].set_title("Out-of-Fold R² — Higher is Better")
    axes[2].set_xlabel("R²")
    for i, v in enumerate(dfp["R2"]):
        offset = 0.015 if v >= 0 else -0.015
        ha = "left" if v >= 0 else "right"
        axes[2].text(v + offset, i, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5)

    axes[0].invert_yaxis()
    fig.suptitle(
        "Winter Wheat Yield Prediction: Original Baselines vs. Upgraded Models (5-Fold GroupKFold, Week 12)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_yield_model_comparison.png")
    plt.close(fig)


def plot_02_cutoff_progression(all_cutoffs: pd.DataFrame) -> None:
    show = [
        ("PLS-1 (compact)", "#1f7a4c", "o", "-"),
        ("Ridge-30 (compact)", "#2980b9", "s", "-"),
        ("Agro Ensemble (PLS+Ridge+BR)", "#16a085", "^", "--"),
        ("LSTM (original)", "#c0392b", "D", "--"),
        ("Ridge (original)", "#e67e22", "x", ":"),
        ("Median baseline", "#7f8c8d", "", "-."),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, col, mk, ls in show:
        sub = all_cutoffs[all_cutoffs["model"] == name].sort_values("cutoff_weeks")
        if sub.empty:
            continue
        axes[0].plot(sub["cutoff_weeks"], sub["MAE_kg_ha"], label=name, color=col, marker=mk, linestyle=ls, linewidth=2)
        axes[1].plot(sub["cutoff_weeks"], sub["R2"], label=name, color=col, marker=mk, linestyle=ls, linewidth=2)
    axes[0].set_title("MAE vs. Forecast Observation Window")
    axes[0].set_xlabel("Weeks of Data Used")
    axes[0].set_ylabel("Out-of-Fold MAE (kg/ha)")
    axes[0].set_xticks([2, 4, 6, 8, 12])
    axes[1].axhline(0, color="#2c3e50", linestyle=":", linewidth=1)
    axes[1].set_title("R² vs. Forecast Observation Window")
    axes[1].set_xlabel("Weeks of Data Used")
    axes[1].set_ylabel("Out-of-Fold R²")
    axes[1].set_xticks([2, 4, 6, 8, 12])
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    fig.suptitle("Early-Season Yield Forecasting Progression (5-Fold GroupKFold, Pure Canopy Features)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_cutoff_week_progression.png")
    plt.close(fig)


def plot_03_actual_vs_predicted(y: np.ndarray, oof_dict: dict, groups: np.ndarray, meta: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharex=True, sharey=True)
    lims = [min(y.min(), 6000) - 300, max(y.max(), 10500) + 300]
    for ax, (title, key, color) in zip(
        axes,
        [
            ("Original LSTM (Week 12, Mean VIs + Weather)", "LSTM (original)", "#c0392b"),
            ("Upgraded PLS-1 (Week 12, Compact 16 Agro Features)", "PLS-1 (compact)", "#1f7a4c"),
        ],
    ):
        pred = oof_dict[key]
        m = calc_metrics(y, pred)
        ax.plot(lims, lims, "k--", linewidth=1, label="Perfect 1:1")
        ax.fill_between(lims, [v - m["RMSE_kg_ha"] for v in lims], [v + m["RMSE_kg_ha"] for v in lims],
                        color=color, alpha=0.08, label=f"±RMSE ({m['RMSE_kg_ha']:.0f} kg/ha)")
        ax.scatter(y, pred, color=color, s=65, edgecolor="white", linewidth=0.8, zorder=3)
        for yi, pi, pid in zip(y, pred, groups):
            ax.annotate(pid.replace("_rep_", "r"), (yi, pi), fontsize=7.5, alpha=0.8, xytext=(4, 3), textcoords="offset points")
        ax.set_title(f"{title}\nMAE={m['MAE_kg_ha']:.0f} | RMSE={m['RMSE_kg_ha']:.0f} | R²={m['R2']:+.3f} | r={m['Pearson_r']:+.3f}", fontsize=9.8)
        ax.set_xlabel("Actual Yield (kg/ha)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Out-of-Fold Predicted Yield (kg/ha)")
    fig.suptitle("Out-of-Fold Predictions by Experimental Plot (n = 20 Independent Plots)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_actual_vs_predicted_oof.png")
    plt.close(fig)


def plot_04_features_and_canopy(X_c_df: pd.DataFrame, y: np.ndarray, panel: pd.DataFrame, meta: pd.DataFrame) -> None:
    corrs = pd.Series({c: float(np.corrcoef(X_c_df[c], y)[0, 1]) for c in X_c_df.columns}).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    bar_cols = ["#1f7a4c" if v >= 0 else "#c0392b" for v in corrs.values]
    axes[0].barh(corrs.index, corrs.values, color=bar_cols)
    axes[0].axvline(0, color="#2c3e50", linewidth=1)
    axes[0].set_title("Compact Agronomic Features vs. Yield (Pearson r)")
    axes[0].set_xlabel("Correlation with Final Yield (kg/ha)")
    for i, v in enumerate(corrs.values):
        axes[0].text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}",
                     va="center", ha=("left" if v >= 0 else "right"), fontsize=8)

    # Canopy CI_GREEN p95 curves colored by yield group
    q_low, q_hi = np.quantile(y, [0.33, 0.67])
    tier_map = {}
    for _, row in meta.iterrows():
        yv = row[TARGET]
        tier_map[row["plot_id"]] = "High Yield (>67th pct)" if yv >= q_hi else ("Low Yield (<33rd pct)" if yv <= q_low else "Mid Yield")
    palette = {"High Yield (>67th pct)": "#1f7a4c", "Mid Yield": "#f39c12", "Low Yield (<33rd pct)": "#c0392b"}

    p_copy = panel.copy()
    p_copy["yield_group"] = p_copy["plot_id"].map(tier_map)
    for grp, col in palette.items():
        g = p_copy[p_copy["yield_group"] == grp].groupby("date")["CI_GREEN_p95"].agg(["mean", "std"]).reset_index()
        axes[1].plot(g["date"], g["mean"], label=grp, color=col, linewidth=2.2)
        axes[1].fill_between(g["date"], g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=0.12)
    axes[1].axvspan(pd.Timestamp("2022-06-18"), pd.Timestamp("2022-06-24"), color="#3498db", alpha=0.15, label="Heading Window (Jun 18–24)")
    axes[1].set_title("Upper-Canopy Chlorophyll (CI_GREEN p95) by Yield Tier")
    axes[1].set_ylabel("CI_GREEN (p95)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8.2)
    fig.suptitle("Why Upper-Percentile Canopy Features & Phenology Drive Yield Signal", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_feature_correlations_and_canopy.png")
    plt.close(fig)


def plot_05_disease_trends(risk_df: pd.DataFrame, weather_daily: pd.DataFrame) -> None:
    dm = risk_df.groupby("date", as_index=False)[DISEASE_NAMES].mean().sort_values("date")
    palette = {
        "fusarium_head_blight": "#c0392b",
        "stripe_rust": "#d4ac0d",
        "leaf_rust": "#e67e22",
        "septoria_blotch": "#2980b9",
        "powdery_mildew": "#8e44ad",
    }
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    ax1.axvspan(pd.Timestamp("2022-06-18"), pd.Timestamp("2022-06-24"), color="#2ecc71", alpha=0.15, label="Heading / Flowering Window")
    ax1.axhline(50, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.6, label="High Risk Threshold (50)")
    ax1.axhline(30, color="#f39c12", linestyle=":", linewidth=0.9, alpha=0.6, label="Moderate Risk Threshold (30)")
    for d in DISEASE_NAMES:
        ax1.plot(dm["date"], dm[d], label=DISEASE_LABELS[d], color=palette[d], linewidth=2.1)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Disease Risk Index (0–100)")
    ax1.set_title("2022 Winter Wheat Epidemiological Disease Risk Trends (Trial Mean Across 20 Plots)", fontweight="bold")
    ax1.legend(ncol=3, loc="upper left", fontsize=8.3)

    # Weather driver panel
    ax2.bar(weather_daily["date"], weather_daily["precip_mm_est"], color="#3498db", alpha=0.55, label="Precip (mm est./day)")
    ax2.set_ylabel("Precip (mm/day)", color="#2980b9")
    ax2b = ax2.twinx()
    ax2b.plot(weather_daily["date"], weather_daily["avg_air_temp"], color="#e74c3c", linewidth=1.6, label="Air Temp (°C)")
    ax2b.plot(weather_daily["date"], weather_daily["humidity"] / 4.0, color="#16a085", linewidth=1.2, linestyle="--", label="RH / 4 (% scaled)")
    ax2b.set_ylabel("Temp (°C) / Scaled RH", color="#e74c3c")
    ax2.set_title("Underlying Daily Weather Drivers (Rain, Temperature & Humidity)", fontsize=10.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.tick_params(axis="x", rotation=25)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=3, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_disease_risk_trends.png")
    plt.close(fig)


def plot_06_plot_disease_heatmap(risk_df: pd.DataFrame, meta: pd.DataFrame) -> None:
    agg = risk_df.groupby("plot_id")[DISEASE_NAMES + ["canopy_stress_score", "composite_alert_score"]].mean()
    agg = agg.merge(meta[["plot_id", TARGET]], left_index=True, right_on="plot_id").sort_values(TARGET, ascending=False)
    labels = [f"{r['plot_id']} ({r[TARGET]:,.0f})" for _, r in agg.iterrows()]
    cols = DISEASE_NAMES + ["canopy_stress_score", "composite_alert_score"]
    mat = agg[cols].to_numpy()
    col_labels = ["FHB", "Stripe\nRust", "Leaf\nRust", "Septoria\nBlotch", "Powdery\nMildew", "Canopy\nStress", "Composite\nAlert"]

    fig, ax = plt.subplots(figsize=(10.2, 8.2))
    sns.heatmap(
        mat, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=80,
        xticklabels=col_labels, yticklabels=labels, linewidths=0.5, ax=ax,
        cbar_kws={"label": "Season-Mean Risk / Anomaly Score (0–100)"},
    )
    ax.set_title("Plot-by-Plot Disease Risk & Canopy Stress Anomaly (Sorted by Yield, kg/ha)", fontweight="bold", pad=12)
    ax.set_ylabel("Plot ID (Actual Yield kg/ha)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_plot_disease_heatmap.png")
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("WINTER WHEAT AI PIPELINE — YIELD + DISEASE TREND + LLM FARMER ADVISOR")
    print("=" * 72)

    df = load_raw_data(DATA_PATH)
    panel, weather_daily, meta = build_daily_plot_panel(df)
    X_orig, y, groups, cols_orig = build_weekly_sequences(panel, meta, vi_stat="mean", include_derived=False)
    X_p95, _, _, cols_p95 = build_weekly_sequences(panel, meta, vi_stat="p95", include_derived=True)
    meta.to_csv(OUT_DIR / "plot_metadata.csv", index=False)
    weather_daily.to_csv(OUT_DIR / "daily_weather_engineered.csv", index=False)
    panel.to_csv(OUT_DIR / "daily_plot_panel.csv", index=False)

    print(f"Loaded {len(df):,} rows -> {len(meta)} independent plots, {len(weather_daily)} daily steps.")

    # 1. Multi-cutoff evaluation (5-Fold GroupKFold matching original notebook)
    cutoff_tables = []
    oof_w12 = None
    X_c12 = None
    for cw in [2, 4, 6, 8, 12]:
        run_nn = (cw == 12)  # Full neural comparison at Week 12 (keeps runtime crisp)
        res_cw, oof_cw, X_cw_df, y_cw, groups_cw = run_compact_benchmark(
            X_orig, X_p95, panel, meta, cutoff_weeks=cw, cv_mode="group5", run_neural=run_nn
        )
        cutoff_tables.append(res_cw)
        if cw == 12:
            oof_w12 = oof_cw
            X_c12 = X_cw_df
        print(f"\n--- Cutoff Week {cw} (5-Fold GroupKFold) ---")
        print(res_cw[["model", "MAE_kg_ha", "RMSE_kg_ha", "R2", "Pearson_r"]].head(6).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    all_cutoffs_df = pd.concat(cutoff_tables, ignore_index=True)
    all_cutoffs_df.to_csv(OUT_DIR / "yield_benchmark_group5_all_cutoffs.csv", index=False)

    res12 = all_cutoffs_df[all_cutoffs_df["cutoff_weeks"] == 12].copy()
    res12.to_csv(OUT_DIR / "yield_benchmark_week12_group5.csv", index=False)

    # 2. LOOCV & Leave-One-Sensor-Out at Week 12 (tabular models)
    res_loo, oof_loo, _, _, _ = run_compact_benchmark(
        X_orig, X_p95, panel, meta, cutoff_weeks=12, cv_mode="loocv", run_neural=False
    )
    res_sen, oof_sen, _, _, _ = run_compact_benchmark(
        X_orig, X_p95, panel, meta, cutoff_weeks=12, cv_mode="sensor", run_neural=False
    )
    res_loo.to_csv(OUT_DIR / "yield_benchmark_week12_loocv.csv", index=False)
    res_sen.to_csv(OUT_DIR / "yield_benchmark_week12_sensor_cv.csv", index=False)

    print("\n--- Week 12 LOOCV (n=20 folds) ---")
    print(res_loo[["model", "MAE_kg_ha", "RMSE_kg_ha", "R2", "Pearson_r"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n--- Week 12 Leave-One-Sensor-Out CV (hardest spatial test) ---")
    print(res_sen[["model", "MAE_kg_ha", "RMSE_kg_ha", "R2", "Pearson_r"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Save out-of-fold predictions table (Week 12)
    oof_table = pd.DataFrame({
        "plot_id": groups,
        "variety": meta["variety"].to_numpy(),
        "rep_var": meta["rep_var"].to_numpy(),
        "sensor": meta["sensor"].to_numpy(),
        "actual_yield_kg_ha": y,
        **{k: v for k, v in oof_w12.items()},
    })
    oof_table.to_csv(OUT_DIR / "out_of_fold_predictions_week12.csv", index=False)

    # 3. Fit and persist final production inference bundle (all 20 plots, compact 16 features)
    #    For cutoff weeks 2,4,6,8,12 so live predictions work at ANY stage of the season!
    bundle_by_cutoff = {}
    for cw in [2, 4, 6, 8, 12]:
        X_df, y_f, _ = build_compact_agro_features(panel, meta, cutoff_weeks=cw)
        pls = Pipeline([("sc", StandardScaler()), ("r", PLSRegression(n_components=1))]).fit(X_df.to_numpy(float), y_f)
        ridge = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=30.0))]).fit(X_df.to_numpy(float), y_f)
        br = Pipeline([("sc", StandardScaler()), ("r", BayesianRidge())]).fit(X_df.to_numpy(float), y_f)
        cw_res = all_cutoffs_df[(all_cutoffs_df["cutoff_weeks"] == cw) & (all_cutoffs_df["model"] == "PLS-1 (compact)")].iloc[0]
        bundle_by_cutoff[cw] = {
            "feature_names": list(X_df.columns),
            "pls1": pls,
            "ridge30": ridge,
            "bayes_ridge": br,
            "oof_rmse_kg_ha": float(cw_res["RMSE_kg_ha"]),
            "oof_mae_kg_ha": float(cw_res["MAE_kg_ha"]),
            "oof_r2": float(cw_res["R2"]),
        }

    bundle = {
        "trial_mean_yield_kg_ha": float(np.mean(y)),
        "trial_std_yield_kg_ha": float(np.std(y)),
        "trial_min_yield_kg_ha": float(np.min(y)),
        "trial_max_yield_kg_ha": float(np.max(y)),
        "models_by_cutoff": bundle_by_cutoff,
        "recommended_model": "PLS-1 (compact)",
        "note": "Fitted on all 20 plots for inference only; reported accuracy comes strictly from out-of-fold CV.",
    }
    joblib.dump(bundle, MODEL_DIR / "yield_bundle.joblib")
    print(f"\nSaved fitted yield inference bundle to: {MODEL_DIR / 'yield_bundle.joblib'}")

    # 4. Disease Risk & Trend Analysis
    risk_df = compute_weather_disease_risk(panel)
    trend_summary = compute_disease_trend_summary(risk_df)
    risk_df.to_csv(OUT_DIR / "disease_risk_daily.csv", index=False)
    trend_summary.to_csv(OUT_DIR / "disease_trend_summary.csv", index=False)

    all_episodes = []
    for d in DISEASE_NAMES:
        all_episodes.extend(detect_risk_episodes(risk_df, d, threshold=40.0, min_days=2))
    episodes_df = pd.DataFrame(all_episodes)
    episodes_df.to_csv(OUT_DIR / "disease_risk_episodes.csv", index=False)

    print("\n--- Wheat Disease Risk & Trend Summary ---")
    print(trend_summary[["disease", "season_mean", "peak_risk", "peak_tier", "peak_date", "season_trend", "recent14d_trend", "forecast_7d_score"]].to_string(index=False))

    # 5. Generate Sample Farmer Advisory Reports (2 contrasting scenarios)
    sample_reports = []
    scenarios = [
        ("1_rep_1", "2022-05-25", "Early-Season Lagging Plot (Fertilizer Window Open)"),
        ("5_rep_3", "2022-06-20", "Heading-Window High Disease Pressure"),
        ("2_rep_2", "2022-07-08", "Grain-Fill Low-Yielding Plot"),
    ]
    for pid, dt_str, title in scenarios:
        dt = pd.Timestamp(dt_str)
        day_rows = risk_df[risk_df["date"] == dt]
        row = day_rows[day_rows["plot_id"] == pid].iloc[0]
        p_panel = panel[(panel["plot_id"] == pid) & (panel["date"] <= dt)].sort_values("date")
        ci_now = float(row["CI_GREEN_p95"])
        ci_prev = float(p_panel["CI_GREEN_p95"].iloc[max(0, len(p_panel) - 8)])
        ci_chg = ((ci_now - ci_prev) / max(ci_prev, 1e-6)) * 100.0
        cv_mean = float(day_rows["CI_GREEN_cv"].mean())
        cv_std = float(day_rows["CI_GREEN_cv"].std() or 1.0)
        cv_z = float((row["CI_GREEN_cv"] - cv_mean) / cv_std)
        prec5 = float(p_panel["precip"].tail(5).sum())

        # OOF prediction for honesty (never use in-sample fit for demo!)
        pred_oof = float(oof_w12["PLS-1 (compact)"][list(groups).index(pid)])
        trend_lookup = trend_summary.set_index("disease_key")["season_trend"].to_dict()
        d_risks = {
            dk: {
                "label": DISEASE_LABELS[dk],
                "score": float(row[dk]),
                "tier": "Critical" if row[dk] >= 70 else ("High" if row[dk] >= 50 else ("Moderate" if row[dk] >= 30 else "Low")),
                "trend": trend_lookup.get(dk, "Stable"),
            }
            for dk in DISEASE_NAMES
        }
        reading = FarmerReading(
            plot_id=pid,
            variety=int(row["variety"]),
            date=dt_str,
            days_after_heading=float(row["dah"]),
            predicted_yield_kg_ha=pred_oof,
            trial_mean_yield_kg_ha=float(np.mean(y)),
            yield_rmse_kg_ha=float(bundle_by_cutoff[12]["oof_rmse_kg_ha"]),
            ci_green_p95=ci_now,
            gndvi_p95=float(row["GNDVI_p95"]),
            ndvi_p95=float(row["NDVI_p95"]),
            evi2_p95=float(row["EVI2_p95"]),
            ci_green_pct=float((day_rows["CI_GREEN_p95"] <= ci_now).mean() * 100.0),
            gndvi_pct=float((day_rows["GNDVI_p95"] <= row["GNDVI_p95"]).mean() * 100.0),
            ndvi_pct=float((day_rows["NDVI_p95"] <= row["NDVI_p95"]).mean() * 100.0),
            canopy_cv_z=cv_z,
            vi_7d_change_pct=ci_chg,
            air_temp_c=float(row["avg_air_temp"]),
            humidity_pct=float(row["humidity"]),
            soil_temp_c=float(row["avg_soil_temp_8_in"]),
            precip=float(row["precip"]),
            solar_rad=float(row["solar_rad"]),
            vpd_kpa=float(row["vpd_kpa"]),
            recent_precip_5d=prec5,
            disease_risks=d_risks,
        )
        adv = generate_farmer_advice(reading)
        sample_reports.append(
            f"# Scenario: {title}\n*Backend: {adv['provider_used']} ({adv['model']})*\n\n{adv['advice_md']}\n"
        )

    (OUT_DIR / "sample_farmer_advice.md").write_text("\n---\n\n".join(sample_reports), encoding="utf-8")

    # 6. Generate 6 Publication-Ready Figures
    plot_01_model_comparison(res12)
    plot_02_cutoff_progression(all_cutoffs_df)
    plot_03_actual_vs_predicted(y, oof_w12, groups, meta)
    plot_04_features_and_canopy(X_c12, y, panel, meta)
    plot_05_disease_trends(risk_df, weather_daily)
    plot_06_plot_disease_heatmap(risk_df, meta)
    print(f"\nGenerated 6 figures in: {FIG_DIR}")
    print(f"Saved all outputs in:   {OUT_DIR}")


if __name__ == "__main__":
    main()
