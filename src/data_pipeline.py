"""Member 1: OECD PISA 2022 Indonesia Data Engineering & Preprocessing Pipeline.

Reads curated student & school columns from raw OECD SPSS (.sav) archives,
filters Indonesia (CNT == 'IDN'), merges on CNTSCHID, validates missingness,
creates deterministic 5-fold GroupKFold splits by school_id, and exports
reusable Parquet files + feature schema for Members 2, 3, and 4.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

STU_SAV = RAW_DIR / "CY08MSP_STU_QQQ.SAV"
SCH_SAV = RAW_DIR / "CY08MSP_SCH_QQQ.SAV"

# OECD PISA 2022 baseline Level 2 proficiency cutoffs
LEVEL2_CUTOFFS = {
    "math": 420.07,
    "read": 407.47,
    "scie": 409.54,
}

ID_AND_WEIGHT_COLS = ["CNT", "CNTSCHID", "CNTSTUID", "W_FSTUWT"]

PV_COLS = (
    [f"PV{i}MATH" for i in range(1, 11)]
    + [f"PV{i}READ" for i in range(1, 11)]
    + [f"PV{i}SCIE" for i in range(1, 11)]
)

# Curated student-level features across all 4 proposal domains
STU_NUMERIC_WLE = [
    "AGE",
    "GRADE",
    # Socioeconomic & home
    "ESCS",
    "HISEI",
    "HOMEPOS",
    "FAMSUP",
    # Modernization & ICT
    "ICTRES",
    "ICTAVHOM",
    "ICTAVSCH",
    "ICTHOME",
    "ICTSCH",
    "ICTSUBJ",
    "ICTENQ",
    "ICTFEED",
    "ICTOUT",
    "ICTWKDY",
    "ICTWKEND",
    "ICTEFFIC",
    # Pedagogy, classroom & mindset
    "TEACHSUP",
    "DISCLIM",
    "BELONG",
    "BULLIED",
    "FEELSAFE",
    "ANXMAT",
    "MATHEFF",
    "MATHEF21",
    "MATHPERS",
    "GROSAGR",
]

STU_ORDINAL = [
    "HISCED",
    "ST255Q01JA",  # Books at home
    "ST253Q01JA",  # Number of digital devices with screens at home
    "ST296Q01JA",  # Math homework time
    "ST296Q04JA",  # Total homework time
    "ST322Q01JA",  # Turn off notifications during class
    "ST322Q04JA",  # Keep digital device open in class for notes/search
    "ST322Q06JA",  # Pressured to be online/answer messages in class
    "ST322Q07JA",  # Nervous/anxious without digital device near me
    "ST273Q06JA",  # Distracted by own digital devices in math lessons
    "ST273Q07JA",  # Distracted by peers' digital devices in math lessons
    "SKIPPING",
    "TARDYSD",
]

STU_NOMINAL = [
    "ST004D01T",   # Gender
    "REPEAT",      # Grade repetition
    "MISSSC",      # Missed school > 3 months
    "ST250Q01JA",  # Own room
    "ST250Q02JA",  # Computer/tablet for schoolwork
    "ST250Q03JA",  # Educational software/apps
    "ST250Q04JA",  # Own smartphone with internet
    "ST250Q05JA",  # Home Wi-Fi / internet
]

# Curated school-level features from CY08MSP_SCH_QQQ.SAV
SCH_NUMERIC_WLE = [
    "SCHSIZE",
    "STRATIO",
    "CLSIZE",
    "PROATCE",
    "EDUSHORT",
    "STAFFSHORT",
    "RATCMP1",
    "RATCMP2",
    "RATTAB",
    "DIGPREP",
    "DIGDVPOL",
    "STUBEHA",
    "TEACHBEHA",
]

SCH_ORDINAL = [
    "SC001Q01TA",  # Community size (rural village -> large city)
    "SC017Q09JA",  # Instruction hindered by lack of digital resources
    "SC017Q10JA",  # Instruction hindered by inadequate digital resources
]

SCH_NOMINAL = [
    "SCHLTYPE",    # Public vs private school type
    "SC190Q01JA",  # Written policy on digital devices
    "SC190Q02JA",  # Cell phones not allowed on school premises
    "SC190Q06JA",  # Teachers establish rules on digital device use in class
]


def _existing_cols(sav_path: Path, requested: list[str]) -> list[str]:
    _, meta = pyreadstat.read_sav(str(sav_path), metadataonly=True)
    available = set(meta.column_names)
    return [c for c in requested if c in available]


def load_indonesia_pisa2022() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read curated PISA 2022 Student & School SAV files, filter IDN, and merge."""
    if not STU_SAV.exists() or not SCH_SAV.exists():
        raise FileNotFoundError(
            f"Raw OECD PISA 2022 .SAV files not found in {RAW_DIR}. "
            "Download STU_QQQ_SPSS.zip and SCH_QQQ_SPSS.zip from webfs.oecd.org/pisa2022/."
        )

    stu_req = list(dict.fromkeys(
        ID_AND_WEIGHT_COLS + PV_COLS + STU_NUMERIC_WLE + STU_ORDINAL + STU_NOMINAL
    ))
    sch_req = list(dict.fromkeys(
        ["CNT", "CNTSCHID"] + SCH_NUMERIC_WLE + SCH_ORDINAL + SCH_NOMINAL
    ))

    stu_usecols = _existing_cols(STU_SAV, stu_req)
    sch_usecols = _existing_cols(SCH_SAV, sch_req)

    print(f"Reading {STU_SAV.name} ({len(stu_usecols)} curated columns)...")
    stu_df, _ = pyreadstat.read_sav(str(STU_SAV), usecols=stu_usecols, apply_value_formats=False)
    stu_idn = stu_df.loc[stu_df["CNT"] == "IDN"].copy()
    del stu_df

    print(f"Reading {SCH_SAV.name} ({len(sch_usecols)} curated columns)...")
    sch_df, _ = pyreadstat.read_sav(str(SCH_SAV), usecols=sch_usecols, apply_value_formats=False)
    sch_idn = sch_df.loc[sch_df["CNT"] == "IDN"].drop(columns=["CNT"]).copy()
    del sch_df

    # Normalize ID types before merge
    stu_idn["CNTSCHID"] = stu_idn["CNTSCHID"].astype("int64")
    stu_idn["CNTSTUID"] = stu_idn["CNTSTUID"].astype("int64")
    sch_idn["CNTSCHID"] = sch_idn["CNTSCHID"].astype("int64")

    merged = stu_idn.merge(sch_idn, on="CNTSCHID", how="left", validate="many_to_one")
    merged = merged.sort_values("CNTSTUID").reset_index(drop=True)

    # Drop optional questionnaire columns that Indonesia did not administer (>95% missing)
    candidate_features = [
        c for c in (
            STU_NUMERIC_WLE + STU_ORDINAL + STU_NOMINAL
            + SCH_NUMERIC_WLE + SCH_ORDINAL + SCH_NOMINAL
        )
        if c in merged.columns
    ]
    missing_rates = merged[candidate_features].isna().mean()
    dropped_high_missing = sorted(missing_rates[missing_rates > 0.95].index.tolist())
    kept_features = [c for c in candidate_features if c not in dropped_high_missing]

    if dropped_high_missing:
        print(f"Dropping {len(dropped_high_missing)} unadministered (>95% missing) columns: {dropped_high_missing}")
        merged = merged.drop(columns=dropped_high_missing)

    # Cast nominal categoricals cleanly to string (preserving NaN for explicit 'Missing' imputation)
    nominal_kept = [c for c in (STU_NOMINAL + SCH_NOMINAL) if c in kept_features]
    for col in nominal_kept:
        merged[col] = merged[col].map(lambda v: np.nan if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v))

    # Convenience primary targets + OECD Level 2 binary risk targets (1 = Below Level 2 / At-Risk)
    merged["target_math"] = merged["PV1MATH"]
    merged["target_read"] = merged["PV1READ"]
    merged["target_scie"] = merged["PV1SCIE"]

    merged["below_l2_math"] = (merged["PV1MATH"] < LEVEL2_CUTOFFS["math"]).astype("int8")
    merged["below_l2_read"] = (merged["PV1READ"] < LEVEL2_CUTOFFS["read"]).astype("int8")
    merged["below_l2_scie"] = (merged["PV1SCIE"] < LEVEL2_CUTOFFS["scie"]).astype("int8")

    # Readable urban/rural slice helper for Member 4's slice-based error analysis
    # SC001Q01TA: 1=Village(<3k), 2=Small town(3k-15k), 3=Town(15k-100k), 4=City(100k-1M), 5=Large city(>1M)
    if "SC001Q01TA" in merged.columns:
        merged["slice_urban_rural"] = np.where(
            merged["SC001Q01TA"].isna(),
            "Unknown",
            np.where(merged["SC001Q01TA"] >= 4, "Urban", "Rural_Town"),
        )

    numeric_kept = [c for c in (STU_NUMERIC_WLE + SCH_NUMERIC_WLE) if c in kept_features]
    ordinal_kept = [c for c in (STU_ORDINAL + SCH_ORDINAL) if c in kept_features]

    schema = {
        "cycle": 2022,
        "country": "IDN",
        "n_students": int(len(merged)),
        "n_schools": int(merged["CNTSCHID"].nunique()),
        "id_column": "CNTSTUID",
        "group_column": "CNTSCHID",
        "weight_column": "W_FSTUWT",
        "numeric_features": numeric_kept,
        "ordinal_features": ordinal_kept,
        "nominal_features": nominal_kept,
        "all_features": numeric_kept + ordinal_kept + nominal_kept,
        "dropped_high_missing": dropped_high_missing,
        "targets_regression": ["target_math", "target_read", "target_scie"],
        "targets_classification": ["below_l2_math", "below_l2_read", "below_l2_scie"],
        "plausible_values": {
            "math": [f"PV{i}MATH" for i in range(1, 11)],
            "read": [f"PV{i}READ" for i in range(1, 11)],
            "scie": [f"PV{i}SCIE" for i in range(1, 11)],
        },
        "level2_cutoffs": LEVEL2_CUTOFFS,
        "missing_rates_pct": {
            c: round(float(merged[c].isna().mean() * 100.0), 2)
            for c in (numeric_kept + ordinal_kept + nominal_kept)
        },
    }
    return merged, schema


def create_group_splits(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Create leak-free GroupKFold split assignments grouped by CNTSCHID."""
    gkf = GroupKFold(n_splits=n_splits)
    folds = np.full(len(df), -1, dtype="int8")
    for fold_idx, (_, val_idx) in enumerate(gkf.split(df, groups=df["CNTSCHID"])):
        folds[val_idx] = fold_idx

    splits = pd.DataFrame({
        "CNTSTUID": df["CNTSTUID"].to_numpy(),
        "CNTSCHID": df["CNTSCHID"].to_numpy(),
        "fold": folds,
    })
    return splits


def build_preprocessor(schema: dict[str, Any], scale_numeric: bool = True) -> ColumnTransformer:
    """Return an unfitted leak-free ColumnTransformer (fit ONLY on training folds)."""
    num_ord_cols = schema["numeric_features"] + schema["ordinal_features"]
    nom_cols = schema["nominal_features"]

    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    nom_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num_ord", Pipeline(num_steps), num_ord_cols),
            ("nom", nom_pipe, nom_cols),
        ],
        remainder="drop",
    )


def verify_pipeline(df: pd.DataFrame, splits: pd.DataFrame, schema: dict[str, Any]) -> None:
    """Self-check data integrity, zero school leakage, and preprocessor transform."""
    assert len(df) == 13439, f"Expected 13,439 IDN students, got {len(df)}"
    assert df["CNTSCHID"].nunique() == 410, f"Expected 410 IDN schools, got {df['CNTSCHID'].nunique()}"
    assert df["CNTSTUID"].is_unique, "Duplicate CNTSTUID detected"
    assert (splits["fold"] >= 0).all(), "Unassigned fold rows detected"

    # Strict zero school leakage across folds
    fold_schools = [
        set(splits.loc[splits["fold"] == f, "CNTSCHID"])
        for f in range(5)
    ]
    for i in range(5):
        for j in range(i + 1, 5):
            overlap = fold_schools[i] & fold_schools[j]
            assert not overlap, f"School leakage between fold {i} and {j}: {len(overlap)} schools"

    # Fit preprocessor on fold != 0, transform fold == 0, verify zero NaN/Inf
    features = schema["all_features"]
    tr_mask = splits["fold"].to_numpy() != 0
    va_mask = ~tr_mask
    prep = build_preprocessor(schema, scale_numeric=True)
    X_tr = prep.fit_transform(df.loc[tr_mask, features])
    X_va = prep.transform(df.loc[va_mask, features])
    assert np.isfinite(X_tr).all() and np.isfinite(X_va).all(), "Non-finite values after preprocessing"

    # Weighted mean sanity check against official OECD PISA 2022 IDN scores (~366 Math, ~359 Read, ~383 Sci)
    w = df["W_FSTUWT"].to_numpy()
    w_math = np.average(df["target_math"], weights=w)
    w_read = np.average(df["target_read"], weights=w)
    w_scie = np.average(df["target_scie"], weights=w)
    w_l2_math = np.average(df["below_l2_math"], weights=w) * 100.0
    print(
        f"VERIFIED OK | rows={len(df)}, schools={df['CNTSCHID'].nunique()}, "
        f"features={len(features)} -> transformed_dim={X_tr.shape[1]}"
    )
    print(
        f"Weighted PV1 means | Math={w_math:.1f} (Below L2={w_l2_math:.1f}%), "
        f"Read={w_read:.1f}, Scie={w_scie:.1f}"
    )


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df, schema = load_indonesia_pisa2022()
    splits = create_group_splits(df, n_splits=5)
    verify_pipeline(df, splits, schema)

    df_out = PROCESSED_DIR / "pisa_idn_2022.parquet"
    splits_out = PROCESSED_DIR / "splits.parquet"
    schema_out = PROCESSED_DIR / "feature_schema.json"

    df.to_parquet(df_out, index=False)
    splits.to_parquet(splits_out, index=False)
    schema_out.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"Saved: {df_out} ({df_out.stat().st_size / 1024:.1f} KB)")
    print(f"Saved: {splits_out} ({splits_out.stat().st_size / 1024:.1f} KB)")
    print(f"Saved: {schema_out}")


if __name__ == "__main__":
    main()
