"""Multi-Cycle OECD PISA (2022 + 2025) Indonesia Harmonization Pipeline.

Combines PISA 2022 (CY08MSP) and PISA 2025 (CY09MSP) Student + School SPSS
microdata for Indonesia (CNT == 'IDN'), aligns shared core features across
cycles, creates leak-free 5-fold GroupKFold splits grouped by composite
school_uid (cycle + CNTSCHID), and exports combined Parquet + schema files.

Usage:
  1. Place PISA 2025 raw SPSS files (or .zip archives) in data/raw/:
       - CY09MSP_STU_QQQ.SAV (or .zip containing it)
       - CY09MSP_SCH_QQQ.SAV (or .zip containing it)
  2. Run: python src/data_pipeline_multi_cycle.py
  3. Dry check without 2025 files: python src/data_pipeline_multi_cycle.py --check-only
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.model_selection import GroupKFold

from data_pipeline import (
    ID_AND_WEIGHT_COLS,
    LEVEL2_CUTOFFS,
    PROCESSED_DIR,
    PV_COLS,
    RAW_DIR,
    SCH_NOMINAL,
    SCH_NUMERIC_WLE,
    SCH_ORDINAL,
    STU_NOMINAL,
    STU_NUMERIC_WLE,
    STU_ORDINAL,
    build_preprocessor,
)

CYCLES = {
    2022: ("CY08MSP_STU_QQQ", "CY08MSP_SCH_QQQ"),
    2025: ("CY09MSP_STU_QQQ", "CY09MSP_SCH_QQQ"),
}


def _find_or_extract_sav(prefix: str) -> Path | None:
    """Locate .sav/.SAV file matching prefix in data/raw/, extracting from .zip if needed."""
    for p in RAW_DIR.glob("*"):
        if p.is_file() and p.suffix.lower() == ".sav" and prefix.lower() in p.stem.lower():
            return p

    for zp in RAW_DIR.glob("*.zip"):
        with zipfile.ZipFile(zp, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith(".sav") and prefix.lower() in Path(member).stem.lower():
                    print(f"Extracting {member} from {zp.name}...")
                    extracted = Path(zf.extract(member, RAW_DIR))
                    return extracted
    return None


def _load_cycle(cycle: int, stu_sav: Path, sch_sav: Path) -> pd.DataFrame:
    _, stu_meta = pyreadstat.read_sav(str(stu_sav), metadataonly=True)
    _, sch_meta = pyreadstat.read_sav(str(sch_sav), metadataonly=True)
    stu_avail = set(stu_meta.column_names)
    sch_avail = set(sch_meta.column_names)

    stu_req = list(dict.fromkeys(
        ID_AND_WEIGHT_COLS + PV_COLS + STU_NUMERIC_WLE + STU_ORDINAL + STU_NOMINAL
    ))
    sch_req = list(dict.fromkeys(
        ["CNT", "CNTSCHID"] + SCH_NUMERIC_WLE + SCH_ORDINAL + SCH_NOMINAL
    ))

    stu_cols = [c for c in stu_req if c in stu_avail]
    sch_cols = [c for c in sch_req if c in sch_avail]

    print(f"[PISA {cycle}] Reading {stu_sav.name} ({len(stu_cols)} cols) & {sch_sav.name} ({len(sch_cols)} cols)...")
    stu_df, _ = pyreadstat.read_sav(str(stu_sav), usecols=stu_cols, apply_value_formats=False)
    stu_idn = stu_df.loc[stu_df["CNT"] == "IDN"].copy()
    del stu_df

    sch_df, _ = pyreadstat.read_sav(str(sch_sav), usecols=sch_cols, apply_value_formats=False)
    sch_idn = sch_df.loc[sch_df["CNT"] == "IDN"].drop(columns=["CNT"]).copy()
    del sch_df

    stu_idn["CNTSCHID"] = stu_idn["CNTSCHID"].astype("int64")
    stu_idn["CNTSTUID"] = stu_idn["CNTSTUID"].astype("int64")
    sch_idn["CNTSCHID"] = sch_idn["CNTSCHID"].astype("int64")

    merged = stu_idn.merge(sch_idn, on="CNTSCHID", how="left", validate="many_to_one")
    merged["cycle"] = int(cycle)
    merged["school_uid"] = merged["cycle"].astype(str) + "_" + merged["CNTSCHID"].astype(str)
    merged["student_uid"] = merged["cycle"].astype(str) + "_" + merged["CNTSTUID"].astype(str)
    return merged


def run_multi_cycle(check_only: bool = False) -> None:
    found: dict[int, tuple[Path, Path]] = {}
    missing_cycles: list[int] = []

    for cycle, (stu_pref, sch_pref) in CYCLES.items():
        stu_p = _find_or_extract_sav(stu_pref)
        sch_p = _find_or_extract_sav(sch_pref)
        if stu_p and sch_p:
            found[cycle] = (stu_p, sch_p)
            print(f"[OK] PISA {cycle}: {stu_p.name} + {sch_p.name}")
        else:
            missing_cycles.append(cycle)
            print(f"[MISSING] PISA {cycle}: expected {stu_pref}.SAV and {sch_pref}.SAV in {RAW_DIR}")

    if check_only:
        print(f"Check complete | available_cycles={sorted(found.keys())}, missing_cycles={missing_cycles}")
        return

    if 2025 not in found:
        raise FileNotFoundError(
            "PISA 2025 raw SPSS files (CY09MSP_STU_QQQ.SAV & CY09MSP_SCH_QQQ.SAV) are not in data/raw/. "
            "Download them from https://www.oecd.org/en/data/datasets/pisa-2025-database.html and re-run."
        )

    dfs = [_load_cycle(cyc, *paths) for cyc, paths in sorted(found.items())]

    # Harmonize on exact intersection of columns present in ALL loaded cycles
    shared_cols = set(dfs[0].columns)
    for d in dfs[1:]:
        shared_cols &= set(d.columns)

    ordered_shared = [c for c in dfs[0].columns if c in shared_cols]
    combined = pd.concat([d[ordered_shared] for d in dfs], ignore_index=True)
    combined = combined.sort_values(["cycle", "CNTSTUID"]).reset_index(drop=True)

    candidate_features = [
        c for c in (
            ["cycle"]
            + STU_NUMERIC_WLE + STU_ORDINAL + STU_NOMINAL
            + SCH_NUMERIC_WLE + SCH_ORDINAL + SCH_NOMINAL
        )
        if c in combined.columns
    ]
    missing_rates = combined[candidate_features].isna().mean()
    dropped = sorted(missing_rates[missing_rates > 0.95].index.tolist())
    kept = [c for c in candidate_features if c not in dropped]
    if dropped:
        combined = combined.drop(columns=dropped)

    nominal_kept = [c for c in (STU_NOMINAL + SCH_NOMINAL) if c in kept]
    for col in nominal_kept:
        combined[col] = combined[col].map(
            lambda v: np.nan if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v)
        )

    combined["target_math"] = combined["PV1MATH"]
    combined["target_read"] = combined["PV1READ"]
    combined["target_scie"] = combined["PV1SCIE"]
    combined["below_l2_math"] = (combined["PV1MATH"] < LEVEL2_CUTOFFS["math"]).astype("int8")
    combined["below_l2_read"] = (combined["PV1READ"] < LEVEL2_CUTOFFS["read"]).astype("int8")
    combined["below_l2_scie"] = (combined["PV1SCIE"] < LEVEL2_CUTOFFS["scie"]).astype("int8")

    # Deterministic 5-fold GroupKFold by composite school_uid (zero school leakage across cycles)
    gkf = GroupKFold(n_splits=5)
    folds = np.full(len(combined), -1, dtype="int8")
    for f, (_, va_idx) in enumerate(gkf.split(combined, groups=combined["school_uid"])):
        folds[va_idx] = f

    splits = pd.DataFrame({
        "student_uid": combined["student_uid"].to_numpy(),
        "school_uid": combined["school_uid"].to_numpy(),
        "cycle": combined["cycle"].to_numpy(),
        "fold": folds,
    })

    numeric_kept = [c for c in (["cycle"] + STU_NUMERIC_WLE + SCH_NUMERIC_WLE) if c in kept]
    ordinal_kept = [c for c in (STU_ORDINAL + SCH_ORDINAL) if c in kept]

    schema: dict[str, Any] = {
        "cycles": sorted(found.keys()),
        "country": "IDN",
        "n_students": int(len(combined)),
        "n_schools": int(combined["school_uid"].nunique()),
        "id_column": "student_uid",
        "group_column": "school_uid",
        "weight_column": "W_FSTUWT",
        "numeric_features": numeric_kept,
        "ordinal_features": ordinal_kept,
        "nominal_features": nominal_kept,
        "all_features": numeric_kept + ordinal_kept + nominal_kept,
        "dropped_high_missing": dropped,
        "level2_cutoffs": LEVEL2_CUTOFFS,
    }

    # Verify zero school leakage & finite transform
    for i in range(5):
        for j in range(i + 1, 5):
            assert not (
                set(splits.loc[splits["fold"] == i, "school_uid"])
                & set(splits.loc[splits["fold"] == j, "school_uid"])
            ), "School leakage detected across multi-cycle folds"

    prep = build_preprocessor(schema, scale_numeric=True)
    tr = folds != 0
    X_tr = prep.fit_transform(combined.loc[tr, schema["all_features"]])
    X_va = prep.transform(combined.loc[~tr, schema["all_features"]])
    assert np.isfinite(X_tr).all() and np.isfinite(X_va).all()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(PROCESSED_DIR / "pisa_idn_2022_2025.parquet", index=False)
    splits.to_parquet(PROCESSED_DIR / "splits_multi_cycle.parquet", index=False)
    (PROCESSED_DIR / "feature_schema_multi_cycle.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )
    print(
        f"MULTI-CYCLE READY | cycles={schema['cycles']}, students={schema['n_students']}, "
        f"schools={schema['n_schools']}, features={len(schema['all_features'])}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Check available raw cycle files only.")
    args = parser.parse_args()
    run_multi_cycle(check_only=args.check_only)
