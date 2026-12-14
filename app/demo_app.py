"""Interactive Dual-Mode 'What-If' Policy Simulator for OECD PISA Indonesia (2022 & 2022+2025).

Visual direction: Minimalist Architectural (Obsidian #0E1015, Gallery White #FFFFFF, Crimson #B81D24),
matching Final_Presentation_ML_PISA_Indonesia_Artistic_EN.pptx.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LEVEL2_CUTOFF = 420.07

DATASETS = {
    "2022": {
        "label": "PISA 2022 (13,439 students, 56 features)",
        "stats": "LightGBM BayesOpt  |  RMSE 49.22  |  R² 0.375  |  ROC-AUC 0.819",
        "data": ROOT / "data" / "processed" / "pisa_idn_2022.parquet",
        "schema": ROOT / "data" / "processed" / "feature_schema.json",
        "reg": ROOT / "outputs" / "models" / "best_tabular_reg.joblib",
        "cls": ROOT / "outputs" / "models" / "best_tabular_cls.joblib",
    },
    "2022_2025": {
        "label": "Combined 2022 + 2025 (27,607 students, 40 features)",
        "stats": "LightGBM BayesOpt  |  RMSE 50.02  |  R² 0.328  |  ROC-AUC 0.799",
        "data": ROOT / "data" / "processed" / "pisa_idn_2022_2025.parquet",
        "schema": ROOT / "data" / "processed" / "feature_schema_multi_cycle.json",
        "reg": ROOT / "outputs" / "multi_cycle" / "best_multi_cycle_reg.joblib",
        "cls": ROOT / "outputs" / "multi_cycle" / "best_multi_cycle_cls.joblib",
    },
}

st.set_page_config(
    page_title="PISA Indonesia Policy Simulator",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
:root {
  --bg: #FFFFFF;
  --mist: #F4F5F7;
  --obsidian: #0E1015;
  --obsidian-soft: #181C24;
  --ink: #111318;
  --slate: #374151;
  --muted: #6B7280;
  --muted-dark: #9CA3AF;
  --rule: #E5E7EB;
  --rule-dark: #2A303C;
  --crimson: #B81D24;
  --crimson-bright: #E03A42;
  --serif: Georgia, "Times New Roman", serif;
  --sans: "Segoe UI", system-ui, -apple-system, sans-serif;
  --mono: Consolas, "Courier New", monospace;
}

html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
}

#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

.block-container {
  max-width: 1220px;
  padding-top: 2.0rem;
  padding-bottom: 2.2rem;
}

.sim-header {
  border-bottom: 2px solid var(--ink);
  padding-bottom: 0.9rem;
  margin-bottom: 1.4rem;
}

.sim-title {
  font-family: var(--serif);
  font-size: 2.25rem;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.1;
  margin: 0 0 0.35rem 0;
}

.sim-sub {
  font-family: var(--sans);
  font-size: 0.98rem;
  color: var(--muted);
  margin: 0;
}

.model-meta {
  font-family: var(--mono);
  font-size: 0.82rem;
  color: var(--muted);
  margin-top: -0.35rem;
  margin-bottom: 1.1rem;
}

.sec-head {
  font-family: var(--serif);
  font-size: 1.2rem;
  font-weight: 700;
  color: var(--ink);
  margin: 0.4rem 0 0.85rem 0;
}

/* Preset buttons: sharp architectural borders, no default rounding bloat */
div.stButton > button {
  background: var(--bg);
  color: var(--ink);
  border: 1px solid var(--ink);
  border-radius: 2px;
  font-family: var(--sans);
  font-size: 0.84rem;
  font-weight: 600;
  padding: 0.42rem 0.7rem;
  width: 100%;
  transition: background-color 140ms ease, color 140ms ease, border-color 140ms ease;
}
div.stButton > button:hover {
  background: var(--obsidian);
  color: #FFFFFF;
  border-color: var(--obsidian);
}
div.stButton > button:focus-visible {
  outline: 2px solid var(--crimson);
  outline-offset: 2px;
}

/* Dramatic Obsidian Result Stage (clean border, zero left-stripe accent) */
.result-stage {
  background: var(--obsidian);
  border: 1px solid #2A303C;
  color: #FFFFFF;
  padding: 2.0rem 2.1rem 1.9rem 2.1rem;
  margin-top: 0.25rem;
}

.stage-label {
  font-family: var(--sans);
  font-size: 0.88rem;
  color: var(--muted-dark);
  margin-bottom: 0.25rem;
}

.big-score {
  font-family: var(--serif);
  font-size: 4.1rem;
  font-weight: 700;
  color: #FFFFFF;
  line-height: 1.0;
  margin: 0;
}

.big-delta {
  font-family: var(--mono);
  font-size: 0.96rem;
  font-weight: 700;
  margin-top: 0.45rem;
  margin-bottom: 1.5rem;
}

.delta-up { color: #FFFFFF; }
.delta-down { color: var(--crimson-bright); }
.delta-flat { color: var(--muted-dark); }

.risk-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  border-top: 1px solid var(--rule-dark);
  border-bottom: 1px solid var(--rule-dark);
  padding: 1.05rem 0;
  margin-bottom: 1.4rem;
}

.risk-val {
  font-family: var(--serif);
  font-size: 2.15rem;
  font-weight: 700;
  color: var(--crimson-bright);
  line-height: 1.0;
}

.risk-delta {
  font-family: var(--mono);
  font-size: 0.88rem;
  color: var(--muted-dark);
  margin-top: 0.25rem;
}

/* Minimalist Level 2 progress bar */
.gauge-wrap {
  margin-bottom: 1.45rem;
}
.gauge-head {
  display: flex;
  justify-content: space-between;
  font-family: var(--mono);
  font-size: 0.8rem;
  color: var(--muted-dark);
  margin-bottom: 0.45rem;
}
.gauge-track {
  position: relative;
  height: 10px;
  background: #232833;
  width: 100%;
}
.gauge-fill {
  height: 100%;
  background: var(--crimson-bright);
}
.gauge-cut {
  position: absolute;
  top: -5px;
  bottom: -5px;
  width: 2px;
  background: #FFFFFF;
}

.status-strip {
  background: var(--obsidian-soft);
  border: 1px solid var(--rule-dark);
  padding: 0.85rem 1.0rem;
  font-size: 0.92rem;
  line-height: 1.45;
  color: #F3F4F6;
  margin-bottom: 1.35rem;
}
.status-strip.pass {
  border-color: rgba(255, 255, 255, 0.35);
}

.ledger {
  font-family: var(--mono);
  font-size: 0.8rem;
  color: var(--muted-dark);
  line-height: 1.65;
}
.ledger strong { color: #FFFFFF; }
</style>
"""


def available_modes() -> list[str]:
    return [
        key for key, cfg in DATASETS.items()
        if all(cfg[p].exists() for p in ("data", "schema", "reg", "cls"))
    ]


@st.cache_resource
def load_assets(mode: str):
    cfg = DATASETS[mode]
    df = pd.read_parquet(cfg["data"])
    schema = json.loads(cfg["schema"].read_text(encoding="utf-8"))
    reg_model = joblib.load(cfg["reg"])
    cls_model = joblib.load(cfg["cls"])
    return df, schema, reg_model, cls_model


def build_baseline_row(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    row = {}
    for c in schema["numeric_features"] + schema["ordinal_features"]:
        row[c] = float(df[c].median())
    for c in schema["nominal_features"]:
        mode_vals = df[c].dropna().mode()
        row[c] = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Missing"
    return pd.DataFrame([row])


def _clamped_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


def _init_mode_state(mode: str, base_row: pd.DataFrame) -> None:
    defaults = {
        f"{mode}_ESCS": float(base_row["ESCS"].iloc[0]),
        f"{mode}_ICTRES": float(base_row["ICTRES"].iloc[0]),
        f"{mode}_ST322Q01JA": _clamped_int(base_row["ST322Q01JA"].iloc[0], 1, 5),
        f"{mode}_ST322Q06JA": _clamped_int(base_row["ST322Q06JA"].iloc[0], 1, 5),
        f"{mode}_TEACHSUP": float(base_row["TEACHSUP"].iloc[0]),
        f"{mode}_EDUSHORT": float(base_row["EDUSHORT"].iloc[0]),
        f"{mode}_ST255Q01JA": _clamped_int(base_row["ST255Q01JA"].iloc[0], 1, 6),
    }
    if mode == "2022":
        defaults[f"{mode}_ST273Q06JA"] = _clamped_int(base_row["ST273Q06JA"].iloc[0], 1, 4)
        defaults[f"{mode}_DISCLIM"] = float(base_row["DISCLIM"].iloc[0])
    else:
        defaults[f"{mode}_cycle"] = 2025

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(mode: str, base_row: pd.DataFrame, preset: str) -> None:
    st.session_state[f"{mode}_ESCS"] = float(base_row["ESCS"].iloc[0])
    st.session_state[f"{mode}_ICTRES"] = float(base_row["ICTRES"].iloc[0])
    st.session_state[f"{mode}_ST322Q01JA"] = _clamped_int(base_row["ST322Q01JA"].iloc[0], 1, 5)
    st.session_state[f"{mode}_ST322Q06JA"] = _clamped_int(base_row["ST322Q06JA"].iloc[0], 1, 5)
    st.session_state[f"{mode}_TEACHSUP"] = float(base_row["TEACHSUP"].iloc[0])
    st.session_state[f"{mode}_EDUSHORT"] = float(base_row["EDUSHORT"].iloc[0])
    st.session_state[f"{mode}_ST255Q01JA"] = _clamped_int(base_row["ST255Q01JA"].iloc[0], 1, 6)
    if mode == "2022":
        st.session_state[f"{mode}_ST273Q06JA"] = _clamped_int(base_row["ST273Q06JA"].iloc[0], 1, 4)
        st.session_state[f"{mode}_DISCLIM"] = float(base_row["DISCLIM"].iloc[0])
    else:
        st.session_state[f"{mode}_cycle"] = 2025

    if preset == "hardware":
        st.session_state[f"{mode}_ICTRES"] = 1.5
    elif preset == "distracted":
        st.session_state[f"{mode}_ST322Q01JA"] = 1
        st.session_state[f"{mode}_ST322Q06JA"] = 5
    elif preset == "focus":
        st.session_state[f"{mode}_ST322Q01JA"] = 5
        st.session_state[f"{mode}_ST322Q06JA"] = 1


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    modes = available_modes()
    if not modes:
        st.error("Trained model artifacts were not found. Run the training pipeline first.")
        return

    st.markdown(
        """
        <div class="sim-header">
          <div class="sim-title">Indonesia's Education Modernization Paradox</div>
          <p class="sim-sub">Interactive "What-If" Policy Simulator powered by LightGBM (BayesOpt) on OECD PISA microdata.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Dataset & Model",
        options=modes,
        format_func=lambda k: DATASETS[k]["label"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown(f'<div class="model-meta">{DATASETS[mode]["stats"]}</div>', unsafe_allow_html=True)

    df, schema, reg_model, cls_model = load_assets(mode)
    base_row = build_baseline_row(df, schema)
    _init_mode_state(mode, base_row)

    base_score = float(reg_model.predict(base_row)[0])
    base_risk = float(cls_model.predict_proba(base_row)[0, 1]) * 100.0

    col_ctrl, col_out = st.columns([1.15, 1.0], gap="large")

    with col_ctrl:
        st.markdown('<div class="sec-head">Policy & Classroom Levers</div>', unsafe_allow_html=True)

        p1, p2, p3, p4 = st.columns(4, gap="small")
        if p1.button("Median Baseline", key=f"{mode}_btn_med"):
            _apply_preset(mode, base_row, "median")
        if p2.button("Scenario A: ICT", key=f"{mode}_btn_hw"):
            _apply_preset(mode, base_row, "hardware")
        if p3.button("Distracted (1,5)", key=f"{mode}_btn_dis"):
            _apply_preset(mode, base_row, "distracted")
        if p4.button("Scenario B: Focus", key=f"{mode}_btn_foc"):
            _apply_preset(mode, base_row, "focus")

        sim_row = base_row.copy()

        if mode == "2022_2025":
            sim_row["cycle"] = float(
                st.radio("PISA Cycle Year", options=[2022, 2025], horizontal=True, key=f"{mode}_cycle")
            )

        sim_row["ST322Q01JA"] = float(
            st.select_slider(
                "Turn Off Social-Media Notifications in Class (ST322Q01JA: 1=Never, 5=Always) [SHAP #1]",
                options=[1, 2, 3, 4, 5],
                key=f"{mode}_ST322Q01JA",
            )
        )
        sim_row["ST322Q06JA"] = float(
            st.select_slider(
                "Pressure to Stay Online / Answer Messages in Class (ST322Q06JA: 1=Never, 5=Always)",
                options=[1, 2, 3, 4, 5],
                key=f"{mode}_ST322Q06JA",
            )
        )
        sim_row["ICTRES"] = st.slider(
            "Home Digital & ICT Resources (ICTRES)",
            min_value=-3.0, max_value=2.0, step=0.1,
            key=f"{mode}_ICTRES",
        )
        sim_row["ESCS"] = st.slider(
            "Family Socioeconomic Status (ESCS)",
            min_value=-3.5, max_value=1.5, step=0.1,
            key=f"{mode}_ESCS",
        )
        sim_row["EDUSHORT"] = st.slider(
            "School Instructional Material Shortage (EDUSHORT, lower is better)",
            min_value=-2.0, max_value=2.5, step=0.1,
            key=f"{mode}_EDUSHORT",
        )
        sim_row["TEACHSUP"] = st.slider(
            "Teacher Support Index (TEACHSUP)",
            min_value=-2.5, max_value=2.0, step=0.1,
            key=f"{mode}_TEACHSUP",
        )
        sim_row["ST255Q01JA"] = float(
            st.select_slider(
                "Books at Home (ST255Q01JA: 1=0-10 books, 6=>500 books)",
                options=[1, 2, 3, 4, 5, 6],
                key=f"{mode}_ST255Q01JA",
            )
        )

        if mode == "2022":
            sim_row["ST273Q06JA"] = float(
                st.select_slider(
                    "Own Device Distraction in Math Class (ST273Q06JA: 1=Every lesson, 4=Never)",
                    options=[1, 2, 3, 4],
                    key=f"{mode}_ST273Q06JA",
                )
            )
            sim_row["DISCLIM"] = st.slider(
                "Classroom Disciplinary Climate (DISCLIM)",
                min_value=-2.5, max_value=2.0, step=0.1,
                key=f"{mode}_DISCLIM",
            )

    pred_score = float(reg_model.predict(sim_row)[0])
    pred_risk = float(cls_model.predict_proba(sim_row)[0, 1]) * 100.0
    delta_score = pred_score - base_score
    delta_risk = pred_risk - base_risk
    gap_to_l2 = LEVEL2_CUTOFF - pred_score

    delta_cls = "delta-up" if delta_score > 0.05 else ("delta-down" if delta_score < -0.05 else "delta-flat")
    # Map 250..500 score range onto 0..100% gauge width; Level 2 (420.07) sits at 68.0%
    score_pct = max(0.0, min(100.0, (pred_score - 250.0) / 250.0 * 100.0))
    cut_pct = (LEVEL2_CUTOFF - 250.0) / 250.0 * 100.0

    if gap_to_l2 > 0:
        status_cls = ""
        status_msg = f"<strong>{gap_to_l2:.1f} points below</strong> the OECD Level 2 baseline proficiency cutoff (420.07)."
    else:
        status_cls = "pass"
        status_msg = f"<strong>+{abs(gap_to_l2):.1f} points above</strong> the OECD Level 2 baseline proficiency cutoff (420.07)."

    with col_out:
        st.markdown(
            f"""
            <div class="result-stage">
              <div class="stage-label">Predicted PISA Math Score</div>
              <div class="big-score">{pred_score:.1f}</div>
              <div class="big-delta {delta_cls}">{delta_score:+.1f} pts vs. Indonesian median ({base_score:.1f})</div>

              <div class="risk-row">
                <div>
                  <div class="stage-label">At-Risk Probability (&lt; Level 2)</div>
                  <div class="risk-delta">{delta_risk:+.1f}% vs. median ({base_risk:.1f}%)</div>
                </div>
                <div class="risk-val">{pred_risk:.1f}%</div>
              </div>

              <div class="gauge-wrap">
                <div class="gauge-head">
                  <span>250</span>
                  <span>OECD Level 2 (420.07)</span>
                  <span>500</span>
                </div>
                <div class="gauge-track">
                  <div class="gauge-fill" style="width:{score_pct:.1f}%"></div>
                  <div class="gauge-cut" style="left:{cut_pct:.1f}%"></div>
                </div>
              </div>

              <div class="status-strip {status_cls}">{status_msg}</div>

              <div class="ledger">
                <strong>Model:</strong> {DATASETS[mode]["label"]}<br>
                <strong>Background features:</strong> held at Indonesian empirical median / mode<br>
                <strong>Reference:</strong> Level 2 proficiency cutoff = 420.07 PISA Math points
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
