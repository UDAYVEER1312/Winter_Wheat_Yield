import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, r"C:\Users\HP\.gemini\antigravity\scratch\winter_wheat_ai")

from src.features import (
    load_raw_data,
    build_daily_plot_panel,
    build_weekly_sequences,
    build_agronomic_features,
)
from src.yield_models import evaluate_all_models

DATA_PATH = r"C:\Users\HP\.gemini\antigravity\scratch\winter_wheat_ai\data\Winter_wheat_data.csv"

df = load_raw_data(DATA_PATH)
panel, weather, meta = build_daily_plot_panel(df)
X_orig, y, groups, cols_orig = build_weekly_sequences(panel, meta, vi_stat="mean", include_derived=False)
X_p95, _, _, cols_p95 = build_weekly_sequences(panel, meta, vi_stat="p95", include_derived=True)
sensors = meta["sensor"].to_numpy()

print("=== 1. PURE VI+WEATHER+HEADING (no variety, no rep) -- 12 weeks, Group5 ===")
X_agro, y, groups = build_agronomic_features(panel, meta, cutoff_weeks=12, use_heading_date=True, use_variety=False, use_rep_var=False)
print("Agro feature count:", X_agro.shape[1])
res, _ = evaluate_all_models(X_orig, X_p95, X_agro.to_numpy(float), y, groups, sensors, cutoff_weeks=12, cv_mode="group5", k_select=8, run_neural=True)
print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n=== 2. PURE VI+WEATHER+HEADING -- 12 weeks, LOOCV (tabular) ===")
res_l, _ = evaluate_all_models(X_orig, X_p95, X_agro.to_numpy(float), y, groups, sensors, cutoff_weeks=12, cv_mode="loocv", k_select=8, run_neural=False)
print(res_l.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n=== 3. PURE VI+WEATHER+HEADING -- 12 weeks, Leave-One-Sensor-Out ===")
res_s, _ = evaluate_all_models(X_orig, X_p95, X_agro.to_numpy(float), y, groups, sensors, cutoff_weeks=12, cv_mode="sensor", k_select=8, run_neural=False)
print(res_s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n=== 4. ABLATION (Group5, 12 weeks, tabular only) ===")
for label, uh, uv, ur in [
    ("VI only (no heading)", False, False, False),
    ("VI + Heading phenology", True, False, False),
    ("VI + Heading + Variety", True, True, False),
    ("VI + Heading + Variety + RepBlock", True, True, True),
]:
    Xa, _, _ = build_agronomic_features(panel, meta, cutoff_weeks=12, use_heading_date=uh, use_variety=uv, use_rep_var=ur)
    r, _ = evaluate_all_models(X_orig, X_p95, Xa.to_numpy(float), y, groups, sensors, cutoff_weeks=12, cv_mode="group5", k_select=8, run_neural=False)
    best = r.iloc[0]
    mname = best["model"]
    print(f"  {label:35s} | Best: {mname:22s} R2={best['R2']:+.3f} RMSE={best['RMSE_kg_ha']:.1f} MAE={best['MAE_kg_ha']:.1f} r={best['Pearson_r']:+.3f}")

print("\n=== 5. CUTOFF WEEKS (Pure VI+Heading, Group5, tabular) ===")
for cw in [2, 4, 6, 8, 12]:
    Xa, _, _ = build_agronomic_features(panel, meta, cutoff_weeks=cw, use_heading_date=(cw >= 6), use_variety=False, use_rep_var=False)
    r, _ = evaluate_all_models(X_orig, X_p95, Xa.to_numpy(float), y, groups, sensors, cutoff_weeks=cw, cv_mode="group5", k_select=8, run_neural=False)
    med = r[r["model"] == "Median baseline"].iloc[0]
    orig_r = r[r["model"] == "Ridge (original)"].iloc[0]
    best = r.iloc[0]
    print(f"  Wk {cw:2d} | Best: {best['model']:22s} R2={best['R2']:+.3f} MAE={best['MAE_kg_ha']:.1f} | OrigRidge R2={orig_r['R2']:+.3f} MAE={orig_r['MAE_kg_ha']:.1f} | Med R2={med['R2']:+.3f} MAE={med['MAE_kg_ha']:.1f}")
