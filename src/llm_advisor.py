"""
Fixed Google Gemini LLM Farmer Advisory Engine for Winter Wheat.

Reads `GEMINI_API_KEY` and optional `GEMINI_MODEL` (default: `gemini-2.5-flash`)
from the project root `.env` file via `python-dotenv`.

Generates genuine, stage-aware agronomic recommendations (fertilizer timing/form,
irrigation/moisture stress, fungicide timing, scouting priorities, and mistakes
to avoid) directly from a farmer's live sensor readings, predicted yield, and
disease risk trend scores.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
PLACEHOLDER_KEYS = {"", "YOUR_GEMINI_API_KEY_HERE", "your_gemini_api_key_here"}
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

# Load `.env` on import (does not override already-exported environment vars)
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=False)


@dataclass
class FarmerReading:
    plot_id: str
    variety: Optional[int]
    date: str
    days_after_heading: float
    predicted_yield_kg_ha: float
    trial_mean_yield_kg_ha: float
    yield_rmse_kg_ha: float
    # Vegetation indices (current reading + baseline percentile 0..100 for sensor calibration!)
    ci_green_p95: float
    gndvi_p95: float
    ndvi_p95: float
    evi2_p95: float
    ci_green_pct: float        # 0..100 percentile vs calibration baseline at same stage
    gndvi_pct: float           # 0..100
    ndvi_pct: float            # 0..100
    canopy_cv_z: float         # patchiness z-score (>1.0 suggests uneven/focal stress)
    vi_7d_change_pct: float    # 7-day % change in CI_GREEN_p95
    # Weather readings
    air_temp_c: float
    humidity_pct: float
    soil_temp_c: float
    precip: float
    solar_rad: float
    vpd_kpa: float
    # Disease risk snapshot (key -> {label, score, tier, trend?})
    disease_risks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    recent_precip_5d: Optional[float] = None
    optional_notes: str = ""


def _infer_stage_info(dah: float) -> Dict[str, str]:
    """Map days after heading (dah) to approximate Zadoks winter wheat growth stage."""
    if dah <= -28:
        return {
            "stage": "Stem Elongation / Jointing (Zadoks GS30-32)",
            "focus": "Yield-potential building: tillers, spikelets, nitrogen & root growth",
            "n_window": "Open — prime window for main top-dress nitrogen",
        }
    if dah <= -14:
        return {
            "stage": "Flag Leaf Emergence / Booting (Zadoks GS37-49)",
            "focus": "Protecting the flag leaf (drives ~40-45% of final grain yield)",
            "n_window": "Late spring window — only light foliar/split N if canopy is pale",
        }
    if dah <= -1:
        return {
            "stage": "Early Heading (Zadoks GS51-59)",
            "focus": "Head emergence, disease protection, avoiding water/heat stress",
            "n_window": "Mostly closed for soil N (late granular N boosts protein more than yield)",
        }
    if dah <= 10:
        return {
            "stage": "Flowering / Anthesis (Zadoks GS60-69)",
            "focus": "Pollination & CRITICAL Fusarium Head Blight (FHB) protection window",
            "n_window": "Closed for yield-building soil N; avoid burning anthers with harsh sprays",
        }
    if dah <= 25:
        return {
            "stage": "Grain Filling / Milk–Soft Dough (Zadoks GS71-85)",
            "focus": "Stay-green duration, grain weight, heat/drought buffering & rust/septoria control",
            "n_window": "Closed — preserve green leaf area & avoid lodging or leaf scorch",
        }
    return {
        "stage": "Hard Dough / Physiological Maturity (Zadoks GS87-92)",
        "focus": "Dry-down, harvest timing, mycotoxin risk check & planning next season",
        "n_window": "Closed — do NOT apply fertilizer or fungicide (pre-harvest intervals apply)",
    }


def infer_growth_stage(days_after_heading: float) -> str:
    """Return a concise growth stage label for UI display."""
    return _infer_stage_info(days_after_heading)["stage"]


def get_gemini_config() -> Dict[str, Any]:
    """Reload `.env` safely and return current Gemini key status & configured model."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    model = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    configured = bool(key) and key not in PLACEHOLDER_KEYS
    return {"api_key": key if configured else "", "model": model, "configured": configured}


def build_farmer_prompt(reading: FarmerReading) -> str:
    """Build a crisp, grounded, anti-hallucination prompt for Google Gemini."""
    stage = _infer_stage_info(reading.days_after_heading)
    diff_kg = reading.predicted_yield_kg_ha - reading.trial_mean_yield_kg_ha
    diff_pct = (diff_kg / max(reading.trial_mean_yield_kg_ha, 1.0)) * 100.0
    bu_ac = reading.predicted_yield_kg_ha / 67.25

    disease_lines = []
    for k, info in reading.disease_risks.items():
        trend = info.get("trend", "Live Snapshot")
        disease_lines.append(
            f"- {info.get('label', k)}: {info.get('score', 0):.1f}/100 "
            f"({info.get('tier', 'Unknown')}, trend: {trend})"
        )
    disease_block = "\n".join(disease_lines) if disease_lines else "No disease scores provided."

    extra_p = f"{reading.recent_precip_5d:.2f} in (5-day total)" if reading.recent_precip_5d is not None else "N/A"
    variety_txt = f"Variety {reading.variety}" if reading.variety is not None else "Not specified"

    return f"""You are a trusted, practical senior winter-wheat agronomist speaking directly to a farmer reading a live field monitoring dashboard.
IMPORTANT SENSOR CALIBRATION NOTE: This model is calibrated on proximal fixed RGB/multispectral cameras (`AG4-AG11`), NOT Sentinel-2 satellite imagery. Healthy canopy peak NDVI is ~0.33-0.39 (CI_GREEN ~2.2-2.9, GNDVI ~0.52-0.59). NEVER tell the farmer the crop is dead just because raw NDVI is ~0.33! Always judge crop vigor using the calibration percentiles and 7-day trend below.

CURRENT LIVE FIELD READING
- Field / Plot: {reading.plot_id} (Variety: {variety_txt}) | Date: {reading.date}
- Days After Heading (DAH): {reading.days_after_heading:+.0f} days
- Estimated Growth Stage: {stage['stage']}
- Predicted Final Yield: {reading.predicted_yield_kg_ha:,.0f} kg/ha ({bu_ac:.1f} bu/ac, {reading.predicted_yield_kg_ha/1000:.2f} t/ha)
  Uncertainty band: ±{reading.yield_rmse_kg_ha:,.0f} kg/ha | vs. calibration average ({reading.trial_mean_yield_kg_ha:,.0f} kg/ha): {diff_kg:+,.0f} kg/ha ({diff_pct:+.1f}%)
- Canopy Readings (upper-canopy p95):
  * CI_GREEN = {reading.ci_green_p95:.2f} ({reading.ci_green_pct:.0f}th percentile vs stage baseline; 7-day trend: {reading.vi_7d_change_pct:+.1f}%)
  * GNDVI    = {reading.gndvi_p95:.3f} ({reading.gndvi_pct:.0f}th percentile vs stage baseline)
  * NDVI     = {reading.ndvi_p95:.3f} ({reading.ndvi_pct:.0f}th percentile vs stage baseline)
  * EVI2     = {reading.evi2_p95:.3f}
  * Canopy patchiness (CV z-score vs normal): {reading.canopy_cv_z:+.2f} (values > +1.0 indicate uneven spots/possible focal stress)
- Weather Snapshot:
  * Air Temp: {reading.air_temp_c:.1f} °C | Soil Temp (8 in): {reading.soil_temp_c:.1f} °C
  * Relative Humidity: {reading.humidity_pct:.1f}% | VPD: {reading.vpd_kpa:.2f} kPa
  * Daily Precip: {reading.precip:.2f} in ({reading.precip*25.4:.1f} mm est.) | 5-day Precip: {extra_p}
  * Solar Radiation: {reading.solar_rad:.1f} MJ/m²/day
- Epidemiological Disease Risk Trends (weather + stage proxy; NOT lab-confirmed infections):
{disease_block}
- Farmer Notes: {reading.optional_notes or 'None'}

TASK: Write clear, genuine, field-ready advice the farmer can act on right away to maximize yield and protect crop health.
Include these exact sections:
1. **Field Health Snapshot** (2-3 plain-language sentences tying predicted yield + percentile + weather together)
2. **Immediate Actions (Next 48-72 Hours)** (bulleted, concrete — include exact fertilizer/nutrient, water/irrigation, or fungicide timing appropriate ONLY for {stage['stage']})
3. **Fertilizer & Nutrition Plan** (be specific about type—e.g. Urea/UAN/CAN/foliar urea/potash/sulfur/micronutrients—ONLY when stage-appropriate; explicitly warn if the N window is closed! Recommend confirming exact rates with a soil/tissue test.)
4. **Disease Watch & Prevention** (prioritize the top 1-2 highest-risk or rising diseases, specific scouting symptoms to look for on flag leaf/head, and triazole vs strobilurin fungicide notes where appropriate — e.g. NEVER recommend strobilurins for FHB at flowering because they can raise DON mycotoxin!)
5. **What NOT To Do Right Now** (2-3 costly mistakes to avoid given this exact stage & weather)

Keep the tone practical, respectful, concise (~300-450 words), and grounded strictly in the numbers above. Do not invent soil pH/N-P-K lab values that weren't provided — recommend a quick test where rates depend on soil levels."""


def generate_rule_based_advice(reading: FarmerReading) -> str:
    """Emergency offline fallback when GEMINI_API_KEY is missing or API call fails."""
    stage = _infer_stage_info(reading.days_after_heading)
    dah = reading.days_after_heading
    diff_kg = reading.predicted_yield_kg_ha - reading.trial_mean_yield_kg_ha
    diff_pct = (diff_kg / max(reading.trial_mean_yield_kg_ha, 1.0)) * 100.0
    bu_ac = reading.predicted_yield_kg_ha / 67.25

    sorted_d = sorted(
        reading.disease_risks.items(),
        key=lambda kv: float(kv[1].get("score", 0.0)),
        reverse=True,
    )
    _, top_d = sorted_d[0] if sorted_d else ("none", {"label": "None", "score": 0.0, "tier": "Low"})
    top_score = float(top_d.get("score", 0.0))
    sec_d = sorted_d[1][1] if len(sorted_d) > 1 else None

    vigor_word = (
        "strong and above baseline" if reading.ci_green_pct >= 65
        else "near the expected stage baseline" if reading.ci_green_pct >= 35
        else "lagging behind expected stage baseline"
    )
    snapshot = (
        f"Your field (**{reading.plot_id}**) is at **{stage['stage']}** (`DAH {dah:+.0f}`). "
        f"Projected yield is **{reading.predicted_yield_kg_ha:,.0f} kg/ha** (**{bu_ac:.1f} bu/ac**, "
        f"±{reading.yield_rmse_kg_ha:,.0f} kg/ha), which is **{diff_kg:+,.0f} kg/ha ({diff_pct:+.1f}%)** "
        f"vs. the calibration average ({reading.trial_mean_yield_kg_ha:,.0f} kg/ha). "
        f"Upper-canopy chlorophyll (`CI_GREEN = {reading.ci_green_p95:.2f}`, **{reading.ci_green_pct:.0f}th percentile**; "
        f"7-day trend `{reading.vi_7d_change_pct:+.1f}%`) is **{vigor_word}**."
    )

    immediate: List[str] = []
    if reading.canopy_cv_z >= 1.0:
        immediate.append(
            f"**Walk uneven patches first (`CV z = {reading.canopy_cv_z:+.2f}`):** Check for early rust pustules, "
            "waterlogging, root compaction, or nitrogen skips before broadcasting inputs uniformly."
        )
    if top_score >= 50.0:
        immediate.append(
            f"**High disease alert ({top_d['label']}: {top_score:.0f}/100):** Scout 5–10 spots inside the field "
            "within 48 hours before deciding on a targeted fungicide pass."
        )
    elif top_score >= 30.0:
        immediate.append(
            f"**Moderate disease watch ({top_d['label']}: {top_score:.0f}/100):** Walk the field within 3–4 days, "
            "especially after dewy mornings or rain."
        )
    if reading.vpd_kpa >= 1.6 and reading.precip < 0.05:
        immediate.append(
            f"**Elevated moisture demand (`VPD = {reading.vpd_kpa:.2f} kPa`, `{reading.air_temp_c:.1f}°C`):** "
            "Check top 15–20 cm soil moisture; schedule irrigation if dry to avoid floret/grain stress."
        )
    elif reading.precip >= 0.30:
        immediate.append(
            f"**Wet foliage/soil (`{reading.precip*25.4:.1f} mm` est.):** Avoid heavy wheel traffic and wait "
            "for leaves to dry before spraying."
        )
    if not immediate:
        immediate.append(
            f"**Steady weather (`{reading.air_temp_c:.1f}°C`, RH `{reading.humidity_pct:.0f}%`, VPD `{reading.vpd_kpa:.2f} kPa`):** "
            "Maintain weekly scouting and watch the 7-day `CI_GREEN` trend."
        )

    if dah <= -28:
        fert = (
            "- **Top-dress Nitrogen (Urea / UAN / CAN):** "
            + ("Canopy lags baseline — consider a calibrated split N top-dress (confirm rate via soil/SPAD test; "
               "add 10–15 kg S/ha if sulfur is low)."
               if reading.ci_green_pct < 45 else
               "Canopy vigor is strong — stick to your planned split without over-applying N (prevents lodging).")
        )
    elif dah <= -14:
        fert = (
            "- **Flag-leaf / Booting N:** "
            + ("Light corrective foliar urea (10–15 kg N/ha) or small CAN split may protect flag-leaf chlorophyll "
               "if confirmed by tissue test."
               if reading.ci_green_pct < 40 else
               "Hold heavy granular N; flag leaf vigor is already healthy and excess N raises disease/lodging risk.")
        )
    elif dah <= 10:
        fert = "- **Yield-building soil N window is CLOSED:** Avoid heavy urea/UAN during heading or flowering."
    elif dah <= 25:
        fert = "- **No granular fertilizer (Grain Fill):** Focus on protecting stay-green leaf area via water and disease management."
    else:
        fert = "- **Stop all fertilizer applications:** Crop is near maturity; schedule a post-harvest soil test for next season."

    disease_txt = f"- **#1 Watch — {top_d['label']} ({top_score:.0f}/100, {top_d['tier']}):** Verify symptoms in-field before spraying."
    if sec_d and float(sec_d.get("score", 0)) >= 30.0:
        disease_txt += f"\n- **#2 Secondary — {sec_d['label']} ({float(sec_d['score']):.0f}/100, {sec_d['tier']}):** Check during the same scouting walk."

    donts = [
        "- **Do NOT use strobilurin (QoI) fungicides at flowering for FHB** — they can raise DON mycotoxin risk." if dah >= -2
        else "- **Do NOT spray blindly while disease risk is Low (<30/100).**",
        "- **Do NOT misread raw NDVI (~0.33) as crop failure** — rely on stage percentiles and 7-day trends.",
    ]

    return (
        f"### 1. Field Health Snapshot\n{snapshot}\n\n"
        f"### 2. Immediate Actions (Next 48–72 Hours)\n" + "\n".join(f"- {a}" for a in immediate) + "\n\n"
        f"### 3. Fertilizer & Nutrition Plan\n{fert}\n\n"
        f"### 4. Disease Watch & Prevention\n{disease_txt}\n\n"
        f"### 5. What NOT To Do Right Now\n" + "\n".join(donts)
    )


def generate_farmer_advice(reading: FarmerReading) -> Dict[str, str]:
    """
    Generate farmer advice using Google Gemini configured via `.env`
    (`GEMINI_API_KEY` and optional `GEMINI_MODEL`).
    """
    prompt = build_farmer_prompt(reading)
    cfg = get_gemini_config()

    if not cfg["configured"]:
        return {
            "provider_used": "Offline Fallback (Key Missing)",
            "model": "rule-based-fallback",
            "status": "missing_key",
            "advice_md": generate_rule_based_advice(reading),
            "prompt": prompt,
            "note": (
                f"Add your real key to `{ENV_PATH}` (`GEMINI_API_KEY=...`) to enable live "
                f"Google Gemini (`{cfg['model']}`) recommendations. Showing offline fallback below."
            ),
        }

    try:
        from google import genai

        client = genai.Client(api_key=cfg["api_key"])
        resp = client.models.generate_content(model=cfg["model"], contents=prompt)
        text = (resp.text or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return {
            "provider_used": "Google Gemini LLM",
            "model": cfg["model"],
            "status": "ok",
            "advice_md": text,
            "prompt": prompt,
            "note": f"Generated live via Google Gemini (`{cfg['model']}`) using `.env`.",
        }
    except Exception as exc:
        return {
            "provider_used": "Offline Fallback (Gemini Error)",
            "model": cfg["model"],
            "status": "error",
            "advice_md": generate_rule_based_advice(reading),
            "prompt": prompt,
            "note": f"Gemini API call failed ({exc}). Showing offline agronomy fallback below.",
        }
