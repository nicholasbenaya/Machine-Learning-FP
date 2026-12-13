"""Member 4: Interactive 'What-If Policy Simulator' for PISA 2022 Indonesia (Streamlit)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "pisa_idn_2022.parquet"
SCHEMA_PATH = ROOT / "data" / "processed" / "feature_schema.json"
REG_MODEL_PATH = ROOT / "outputs" / "models" / "best_tabular_reg.joblib"
CLS_MODEL_PATH = ROOT / "outputs" / "models" / "best_tabular_cls.joblib"

st.set_page_config(page_title="Simulator Kebijakan PISA Indonesia", layout="wide")


@st.cache_resource
def load_assets():
    df = pd.read_parquet(DATA_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    reg_model = joblib.load(REG_MODEL_PATH)
    cls_model = joblib.load(CLS_MODEL_PATH)
    return df, schema, reg_model, cls_model


def build_baseline_row(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    row = {}
    for c in schema["numeric_features"] + schema["ordinal_features"]:
        row[c] = float(df[c].median())
    for c in schema["nominal_features"]:
        mode_vals = df[c].dropna().mode()
        row[c] = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Missing"
    return pd.DataFrame([row])


def main():
    df, schema, reg_model, cls_model = load_assets()
    base_row = build_baseline_row(df, schema)
    base_score = float(reg_model.predict(base_row)[0])
    base_risk = float(cls_model.predict_proba(base_row)[0, 1]) * 100.0

    st.title("Simulator Kebijakan 'What-If': Paradoks Modernisasi PISA Indonesia")
    st.caption("Model terbaik hasil perbandingan CPMK 1-4 pada 13.439 siswa & 410 sekolah (OECD PISA 2022 Indonesia).")

    col_ctrl, col_out = st.columns([1.15, 1.0], gap="large")

    with col_ctrl:
        st.subheader("Ubah Faktor Modernisasi, Kelas & Sekolah")
        sim_row = base_row.copy()

        sim_row["ESCS"] = st.slider(
            "Status Sosial-Ekonomi Keluarga (ESCS)",
            min_value=-3.5, max_value=1.5, value=float(base_row["ESCS"].iloc[0]), step=0.1,
        )
        sim_row["ICTRES"] = st.slider(
            "Sumber Daya TIK Rumah (ICTRES)",
            min_value=-3.0, max_value=2.0, value=float(base_row["ICTRES"].iloc[0]), step=0.1,
        )
        sim_row["ST273Q06JA"] = float(st.select_slider(
            "Distraksi Gawai Sendiri di Kelas (1=Setiap pelajaran, 4=Tidak pernah)",
            options=[1, 2, 3, 4], value=int(round(base_row["ST273Q06JA"].iloc[0])),
        ))
        sim_row["TEACHSUP"] = st.slider(
            "Dukungan Guru Matematika (TEACHSUP)",
            min_value=-2.5, max_value=2.0, value=float(base_row["TEACHSUP"].iloc[0]), step=0.1,
        )
        sim_row["DISCLIM"] = st.slider(
            "Iklim Disiplin Kelas (DISCLIM)",
            min_value=-2.5, max_value=2.0, value=float(base_row["DISCLIM"].iloc[0]), step=0.1,
        )
        sim_row["EDUSHORT"] = st.slider(
            "Kekurangan Fasilitas / Bahan Ajar Sekolah (EDUSHORT, rendah = baik)",
            min_value=-2.0, max_value=2.5, value=float(base_row["EDUSHORT"].iloc[0]), step=0.1,
        )
        sim_row["ST255Q01JA"] = float(st.select_slider(
            "Jumlah Buku di Rumah (1=0-10 buku, 6=>500 buku)",
            options=[1, 2, 3, 4, 5, 6], value=int(round(base_row["ST255Q01JA"].iloc[0])),
        ))

    pred_score = float(reg_model.predict(sim_row)[0])
    pred_risk = float(cls_model.predict_proba(sim_row)[0, 1]) * 100.0
    delta_score = pred_score - base_score
    delta_risk = pred_risk - base_risk

    with col_out:
        st.subheader("Hasil Simulasi Prediksi")
        m1, m2 = st.columns(2)
        m1.metric("Prediksi Skor Matematika", f"{pred_score:.1f}", f"{delta_score:+.1f} poin vs. median")
        m2.metric("Risiko di Bawah Level 2 (420)", f"{pred_risk:.1f}%", f"{delta_risk:+.1f}% vs. median", delta_color="inverse")

        st.markdown("---")
        st.write(f"**Patokan Siswa Median Indonesia:** Skor `{base_score:.1f}` | Risiko `< Level 2`: `{base_risk:.1f}%`")
        st.write("**Ambang Minimum Level 2 OECD (Matematika):** `420.07` poin")
        gap_to_l2 = 420.07 - pred_score
        if gap_to_l2 > 0:
            st.info(f"Masih berjarak {gap_to_l2:.1f} poin di bawah batas minimum Level 2 OECD.")
        else:
            st.success(f"Melewati batas minimum Level 2 OECD sebesar {abs(gap_to_l2):.1f} poin.")


if __name__ == "__main__":
    main()
