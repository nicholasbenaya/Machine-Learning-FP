"""Member 4: Interactive 'What-If Policy Simulator' for PISA Indonesia (2022 & 2022+2025)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "2022": {
        "label": "PISA 2022 (13.439 siswa, 56 fitur)",
        "caption": "LightGBM BayesOpt pada 13.439 siswa & 410 sekolah (CV RMSE 49.22 | R² 0.375 | ROC-AUC 0.819).",
        "data": ROOT / "data" / "processed" / "pisa_idn_2022.parquet",
        "schema": ROOT / "data" / "processed" / "feature_schema.json",
        "reg": ROOT / "outputs" / "models" / "best_tabular_reg.joblib",
        "cls": ROOT / "outputs" / "models" / "best_tabular_cls.joblib",
    },
    "2022_2025": {
        "label": "Gabungan PISA 2022 + 2025 (27.607 siswa, 40 fitur)",
        "caption": "LightGBM BayesOpt pada 27.607 siswa & 829 sekolah (CV RMSE 50.02 | R² 0.328 | ROC-AUC 0.799).",
        "data": ROOT / "data" / "processed" / "pisa_idn_2022_2025.parquet",
        "schema": ROOT / "data" / "processed" / "feature_schema_multi_cycle.json",
        "reg": ROOT / "outputs" / "multi_cycle" / "best_multi_cycle_reg.joblib",
        "cls": ROOT / "outputs" / "multi_cycle" / "best_multi_cycle_cls.joblib",
    },
}

st.set_page_config(page_title="Simulator Kebijakan PISA Indonesia", layout="wide")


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


def main():
    modes = available_modes()
    if not modes:
        st.error("Model belum tersedia. Jalankan pipeline training terlebih dahulu.")
        return

    st.title("Simulator Kebijakan 'What-If': Paradoks Modernisasi PISA Indonesia")
    mode = st.radio(
        "Pilih Dataset & Model:",
        options=modes,
        format_func=lambda k: DATASETS[k]["label"],
        horizontal=True,
    )
    st.caption(DATASETS[mode]["caption"])

    df, schema, reg_model, cls_model = load_assets(mode)
    base_row = build_baseline_row(df, schema)
    base_score = float(reg_model.predict(base_row)[0])
    base_risk = float(cls_model.predict_proba(base_row)[0, 1]) * 100.0

    col_ctrl, col_out = st.columns([1.15, 1.0], gap="large")

    with col_ctrl:
        st.subheader("Ubah Faktor Modernisasi, Kelas & Sekolah")
        sim_row = base_row.copy()

        if mode == "2022_2025":
            sim_row["cycle"] = float(st.radio(
                "Siklus PISA",
                options=[2022, 2025],
                index=1,
                horizontal=True,
                key=f"{mode}_cycle",
            ))

        sim_row["ESCS"] = st.slider(
            "Status Sosial-Ekonomi Keluarga (ESCS)",
            min_value=-3.5, max_value=1.5, value=float(base_row["ESCS"].iloc[0]), step=0.1,
            key=f"{mode}_ESCS",
        )
        sim_row["ICTRES"] = st.slider(
            "Sumber Daya TIK Rumah (ICTRES)",
            min_value=-3.0, max_value=2.0, value=float(base_row["ICTRES"].iloc[0]), step=0.1,
            key=f"{mode}_ICTRES",
        )

        sim_row["ST322Q01JA"] = float(st.select_slider(
            "Matikan Notifikasi Medsos saat Pelajaran (1=Tidak pernah, 5=Selalu) [SHAP #1]",
            options=[1, 2, 3, 4, 5], value=_clamped_int(base_row["ST322Q01JA"].iloc[0], 1, 5),
            key=f"{mode}_ST322Q01JA",
        ))
        sim_row["ST322Q06JA"] = float(st.select_slider(
            "Tekanan Online / Balas Pesan saat Pelajaran (1=Tidak pernah, 5=Selalu)",
            options=[1, 2, 3, 4, 5], value=_clamped_int(base_row["ST322Q06JA"].iloc[0], 1, 5),
            key=f"{mode}_ST322Q06JA",
        ))

        if mode == "2022":
            sim_row["ST273Q06JA"] = float(st.select_slider(
                "Distraksi Gawai Sendiri di Kelas (1=Setiap pelajaran, 4=Tidak pernah)",
                options=[1, 2, 3, 4], value=_clamped_int(base_row["ST273Q06JA"].iloc[0], 1, 4),
                key=f"{mode}_ST273Q06JA",
            ))
            sim_row["DISCLIM"] = st.slider(
                "Iklim Disiplin Kelas (DISCLIM)",
                min_value=-2.5, max_value=2.0, value=float(base_row["DISCLIM"].iloc[0]), step=0.1,
                key=f"{mode}_DISCLIM",
            )

        sim_row["TEACHSUP"] = st.slider(
            "Dukungan Guru (TEACHSUP)",
            min_value=-2.5, max_value=2.0, value=float(base_row["TEACHSUP"].iloc[0]), step=0.1,
            key=f"{mode}_TEACHSUP",
        )
        sim_row["EDUSHORT"] = st.slider(
            "Kekurangan Fasilitas / Bahan Ajar Sekolah (EDUSHORT, rendah = baik)",
            min_value=-2.0, max_value=2.5, value=float(base_row["EDUSHORT"].iloc[0]), step=0.1,
            key=f"{mode}_EDUSHORT",
        )
        sim_row["ST255Q01JA"] = float(st.select_slider(
            "Jumlah Buku di Rumah (1=0-10 buku, 6=>500 buku)",
            options=[1, 2, 3, 4, 5, 6], value=_clamped_int(base_row["ST255Q01JA"].iloc[0], 1, 6),
            key=f"{mode}_ST255Q01JA",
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
        st.write(f"**Patokan Siswa Median ({DATASETS[mode]['label']}):** Skor `{base_score:.1f}` | Risiko `< Level 2`: `{base_risk:.1f}%`")
        st.write("**Ambang Minimum Level 2 OECD (Matematika):** `420.07` poin")
        gap_to_l2 = 420.07 - pred_score
        if gap_to_l2 > 0:
            st.info(f"Masih berjarak {gap_to_l2:.1f} poin di bawah batas minimum Level 2 OECD.")
        else:
            st.success(f"Melewati batas minimum Level 2 OECD sebesar {abs(gap_to_l2):.1f} poin.")


if __name__ == "__main__":
    main()
