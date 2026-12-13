"""Pemodelan tabular PISA 2022 Indonesia (Anggota 2).

Melatih dan tuning Baseline (Weighted Mean/Majority, Ridge, Logistic Regression),
Random Forest, LightGBM, dan XGBoost pada 5-fold GroupKFold per sekolah,
lalu mengecek stabilitas PV1-PV10 dan mengekspor prediksi OOF serta model terbaik.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_pipeline import build_preprocessor

PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
PREDS_DIR = OUT_DIR / "preds"
MODELS_DIR = OUT_DIR / "models"
FIG_DIR = ROOT / "docs" / "figures"

OOF_COLUMNS = [
    "CNTSTUID",
    "fold",
    "y_true_reg",
    "y_pred_reg",
    "y_true_cls",
    "y_prob_cls",
    "W_FSTUWT",
]
RANDOM_STATE = 42


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load processed PISA 2022 Indonesia dataset, 5-fold splits, and schema."""
    df = pd.read_parquet(PROCESSED_DIR / "pisa_idn_2022.parquet")
    splits = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    schema = json.loads((PROCESSED_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    assert (df["CNTSTUID"].to_numpy() == splits["CNTSTUID"].to_numpy()).all(), "Split alignment mismatch"
    return df, splits, schema


def eval_reg(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=w))),
        "mae": float(mean_absolute_error(y_true, y_pred, sample_weight=w)),
        "r2": float(r2_score(y_true, y_pred, sample_weight=w)),
    }


def eval_cls(y_true: np.ndarray, y_prob: np.ndarray, w: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_hat = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob, sample_weight=w)),
        "roc_auc": float(roc_auc_score(y_true, y_prob, sample_weight=w)),
        "macro_f1": float(f1_score(y_true, y_hat, average="macro", sample_weight=w)),
    }


def prepare_fold_matrices(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    schema: dict[str, Any],
    scale_numeric: bool,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute leak-free per-fold (tr_idx, va_idx, X_tr, X_va) arrays once."""
    features = schema["all_features"]
    folds = splits["fold"].to_numpy()
    cache = []
    for fold in range(5):
        va_mask = folds == fold
        tr_mask = ~va_mask
        prep = build_preprocessor(schema, scale_numeric=scale_numeric)
        X_tr = prep.fit_transform(df.loc[tr_mask, features])
        X_va = prep.transform(df.loc[va_mask, features])
        cache.append((np.flatnonzero(tr_mask), np.flatnonzero(va_mask), X_tr, X_va))
    return cache


def _norm_weights(w: np.ndarray) -> np.ndarray:
    """Normalize survey weights to mean 1.0 so regularization scales stay standard."""
    return w / np.mean(w)


def _balanced_sample_weight(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Combine survey weights with balanced inverse class frequency."""
    w_norm = _norm_weights(w)
    w_pos = float(w_norm[y == 1].sum())
    w_neg = float(w_norm[y == 0].sum())
    total = w_pos + w_neg
    out = w_norm.copy()
    out[y == 1] *= total / (2.0 * w_pos)
    out[y == 0] *= total / (2.0 * w_neg)
    return out


def cv_regression(
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    w: np.ndarray,
    make_model: Callable[[], Any],
) -> tuple[np.ndarray, dict[str, float]]:
    oof = np.zeros(len(y), dtype=np.float64)
    train_rmses = []
    for tr_idx, va_idx, X_tr, X_va in fold_cache:
        model = make_model()
        model.fit(X_tr, y[tr_idx], sample_weight=_norm_weights(w[tr_idx]))
        oof[va_idx] = model.predict(X_va)
        tr_pred = model.predict(X_tr)
        train_rmses.append(eval_reg(y[tr_idx], tr_pred, w[tr_idx])["rmse"])
    metrics = eval_reg(y, oof, w)
    metrics["train_rmse"] = float(np.mean(train_rmses))
    metrics["rmse_gap"] = float(metrics["rmse"] - metrics["train_rmse"])
    return oof, metrics


def cv_classification(
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    w: np.ndarray,
    make_model: Callable[[], Any],
    balance_classes: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    oof = np.zeros(len(y), dtype=np.float64)
    train_pr_aucs = []
    for tr_idx, va_idx, X_tr, X_va in fold_cache:
        model = make_model()
        sw = _balanced_sample_weight(y[tr_idx], w[tr_idx]) if balance_classes else _norm_weights(w[tr_idx])
        model.fit(X_tr, y[tr_idx], sample_weight=sw)
        oof[va_idx] = model.predict_proba(X_va)[:, 1]
        tr_prob = model.predict_proba(X_tr)[:, 1]
        train_pr_aucs.append(eval_cls(y[tr_idx], tr_prob, w[tr_idx])["pr_auc"])
    metrics = eval_cls(y, oof, w)
    metrics["train_pr_auc"] = float(np.mean(train_pr_aucs))
    metrics["pr_auc_gap"] = float(metrics["train_pr_auc"] - metrics["pr_auc"])
    return oof, metrics


def cv_dummy_baseline(
    splits: pd.DataFrame,
    y_reg: np.ndarray,
    y_cls: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, float]]:
    """Weighted Mean (reg) and Weighted Prevalence/Majority (cls) baseline."""
    folds = splits["fold"].to_numpy()
    oof_reg = np.zeros(len(y_reg), dtype=np.float64)
    oof_cls = np.zeros(len(y_cls), dtype=np.float64)
    tr_rmses, tr_prs = [], []
    for fold in range(5):
        va = folds == fold
        tr = ~va
        mean_reg = float(np.average(y_reg[tr], weights=w[tr]))
        prev_cls = float(np.average(y_cls[tr], weights=w[tr]))
        oof_reg[va] = mean_reg
        oof_cls[va] = prev_cls
        tr_rmses.append(eval_reg(y_reg[tr], np.full(tr.sum(), mean_reg), w[tr])["rmse"])
        tr_prs.append(eval_cls(y_cls[tr], np.full(tr.sum(), prev_cls), w[tr])["pr_auc"])

    m_reg = eval_reg(y_reg, oof_reg, w)
    m_reg["train_rmse"] = float(np.mean(tr_rmses))
    m_reg["rmse_gap"] = float(m_reg["rmse"] - m_reg["train_rmse"])

    m_cls = eval_cls(y_cls, oof_cls, w)
    m_cls["train_pr_auc"] = float(np.mean(tr_prs))
    m_cls["pr_auc_gap"] = float(m_cls["train_pr_auc"] - m_cls["pr_auc"])
    return oof_reg, oof_cls, m_reg, m_cls


def tune_model_family(
    candidates: list[dict[str, Any]],
    eval_fn: Callable[[dict[str, Any]], tuple[np.ndarray, dict[str, float]]],
    key_metric: str,
    higher_is_better: bool,
) -> tuple[dict[str, Any], np.ndarray, dict[str, float]]:
    best_cfg: dict[str, Any] | None = None
    best_oof: np.ndarray | None = None
    best_metrics: dict[str, float] | None = None
    for cfg in candidates:
        oof, metrics = eval_fn(cfg)
        if best_metrics is None:
            better = True
        elif higher_is_better:
            better = metrics[key_metric] > best_metrics[key_metric]
        else:
            better = metrics[key_metric] < best_metrics[key_metric]
        if better:
            best_cfg, best_oof, best_metrics = cfg, oof, metrics
    assert best_cfg is not None and best_oof is not None and best_metrics is not None
    return best_cfg, best_oof, best_metrics


def get_search_grids() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Grid hiperparameter ringkas untuk tuning 5-fold GroupKFold."""
    return {
        "ridge": {
            "reg": [{"alpha": a} for a in [100.0, 500.0, 1000.0, 2000.0]],
            "cls": [{"C": c} for c in [0.001, 0.003, 0.01, 0.05]],
        },
        "rf": {
            "reg": [
                {"n_estimators": 180, "max_depth": 8, "min_samples_leaf": 20, "max_features": 0.5},
                {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 20, "max_features": 0.5},
                {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 30, "max_features": "sqrt"},
            ],
            "cls": [
                {"n_estimators": 180, "max_depth": 8, "min_samples_leaf": 20, "max_features": 0.5},
                {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 25, "max_features": 0.5},
                {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 30, "max_features": "sqrt"},
            ],
        },
        "lgbm": {
            "reg": [
                {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 12, "max_depth": 4, "min_child_samples": 80, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 5, "min_child_samples": 80, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 300, "learning_rate": 0.025, "num_leaves": 10, "max_depth": 4, "min_child_samples": 100, "subsample": 0.75, "colsample_bytree": 0.5, "reg_lambda": 25.0},
            ],
            "cls": [
                {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 12, "max_depth": 4, "min_child_samples": 80, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 5, "min_child_samples": 80, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 300, "learning_rate": 0.025, "num_leaves": 10, "max_depth": 4, "min_child_samples": 100, "subsample": 0.75, "colsample_bytree": 0.5, "reg_lambda": 25.0},
            ],
        },
        "xgb": {
            "reg": [
                {"n_estimators": 250, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 250, "learning_rate": 0.04, "max_depth": 4, "min_child_weight": 60, "subsample": 0.8, "colsample_bytree": 0.5, "reg_lambda": 25.0},
            ],
            "cls": [
                {"n_estimators": 250, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 20.0},
                {"n_estimators": 250, "learning_rate": 0.04, "max_depth": 4, "min_child_weight": 60, "subsample": 0.8, "colsample_bytree": 0.5, "reg_lambda": 25.0},
            ],
        },
    }


def make_estimator(family: str, task: str, params: dict[str, Any]) -> Any:
    if family == "ridge" and task == "reg":
        return Ridge(**params)
    if family == "ridge" and task == "cls":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **params)
    if family == "rf" and task == "reg":
        return RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if family == "rf" and task == "cls":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if family == "lgbm" and task == "reg":
        return LGBMRegressor(subsample_freq=1, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params)
    if family == "lgbm" and task == "cls":
        return LGBMClassifier(subsample_freq=1, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1, **params)
    if family == "xgb" and task == "reg":
        return XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, **params)
    if family == "xgb" and task == "cls":
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1, **params)
    raise ValueError(f"Unknown model family/task: {family}/{task}")


def save_oof(
    name: str,
    df: pd.DataFrame,
    splits: pd.DataFrame,
    oof_reg: np.ndarray,
    oof_cls: np.ndarray,
) -> Path:
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({
        "CNTSTUID": df["CNTSTUID"].to_numpy(),
        "fold": splits["fold"].to_numpy(),
        "y_true_reg": df["target_math"].to_numpy(),
        "y_pred_reg": oof_reg,
        "y_true_cls": df["below_l2_math"].to_numpy(),
        "y_prob_cls": np.clip(oof_cls, 0.0, 1.0),
        "W_FSTUWT": df["W_FSTUWT"].to_numpy(),
    })[OOF_COLUMNS]
    path = PREDS_DIR / f"oof_{name}.csv"
    out_df.to_csv(path, index=False)
    return path


def check_pv_stability(
    df: pd.DataFrame,
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    schema: dict[str, Any],
    best_reg_family: str,
    best_reg_params: dict[str, Any],
    best_cls_family: str,
    best_cls_params: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate best regression & classification models across PV1MATH..PV10MATH."""
    w = df[schema["weight_column"]].to_numpy()
    cutoff = schema["level2_cutoffs"]["math"]
    rows = []
    for pv_col in schema["plausible_values"]["math"]:
        y_reg = df[pv_col].to_numpy()
        y_cls = (y_reg < cutoff).astype("int8")
        _, m_reg = cv_regression(fold_cache, y_reg, w, lambda: make_estimator(best_reg_family, "reg", best_reg_params))
        _, m_cls = cv_classification(fold_cache, y_cls, w, lambda: make_estimator(best_cls_family, "cls", best_cls_params))
        rows.append({
            "pv": pv_col,
            "rmse": m_reg["rmse"],
            "mae": m_reg["mae"],
            "r2": m_reg["r2"],
            "pr_auc": m_cls["pr_auc"],
            "roc_auc": m_cls["roc_auc"],
            "macro_f1": m_cls["macro_f1"],
        })
    return pd.DataFrame(rows)


def check_cross_domain(
    df: pd.DataFrame,
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    schema: dict[str, Any],
    best_reg_family: str,
    best_reg_params: dict[str, Any],
    best_cls_family: str,
    best_cls_params: dict[str, Any],
) -> pd.DataFrame:
    """Check best tuned configs across Math, Reading, and Science targets."""
    w = df[schema["weight_column"]].to_numpy()
    rows = []
    for domain, reg_col, cls_col in [
        ("Math", "target_math", "below_l2_math"),
        ("Reading", "target_read", "below_l2_read"),
        ("Science", "target_scie", "below_l2_scie"),
    ]:
        y_reg = df[reg_col].to_numpy()
        y_cls = df[cls_col].to_numpy()
        _, m_reg = cv_regression(fold_cache, y_reg, w, lambda: make_estimator(best_reg_family, "reg", best_reg_params))
        _, m_cls = cv_classification(fold_cache, y_cls, w, lambda: make_estimator(best_cls_family, "cls", best_cls_params))
        rows.append({
            "domain": domain,
            "rmse": m_reg["rmse"],
            "mae": m_reg["mae"],
            "r2": m_reg["r2"],
            "pr_auc": m_cls["pr_auc"],
            "roc_auc": m_cls["roc_auc"],
            "macro_f1": m_cls["macro_f1"],
        })
    return pd.DataFrame(rows)


def fit_and_save_best_pipelines(
    df: pd.DataFrame,
    schema: dict[str, Any],
    best_reg_family: str,
    best_reg_params: dict[str, Any],
    best_cls_family: str,
    best_cls_params: dict[str, Any],
) -> tuple[Pipeline, Pipeline]:
    """Fit full-data sklearn Pipelines (prep + model) for Member 4 TreeSHAP & Demo."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X_full = df[schema["all_features"]]
    w = df[schema["weight_column"]].to_numpy()
    y_reg = df["target_math"].to_numpy()
    y_cls = df["below_l2_math"].to_numpy()

    reg_pipe = Pipeline([
        ("prep", build_preprocessor(schema, scale_numeric=(best_reg_family == "ridge"))),
        ("model", make_estimator(best_reg_family, "reg", best_reg_params)),
    ])
    reg_pipe.fit(X_full, y_reg, model__sample_weight=_norm_weights(w))

    cls_pipe = Pipeline([
        ("prep", build_preprocessor(schema, scale_numeric=(best_cls_family == "ridge"))),
        ("model", make_estimator(best_cls_family, "cls", best_cls_params)),
    ])
    cls_pipe.fit(X_full, y_cls, model__sample_weight=_balanced_sample_weight(y_cls, w))

    joblib.dump(reg_pipe, MODELS_DIR / "best_tabular_reg.joblib", compress=3)
    joblib.dump(cls_pipe, MODELS_DIR / "best_tabular_cls.joblib", compress=3)
    return reg_pipe, cls_pipe


def plot_results(metrics_df: pd.DataFrame, pv_df: pd.DataFrame) -> Path:
    """Save clean 2-panel model comparison & PV1-PV10 stability chart."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Segoe UI"
    navy, blue, slate, grid = "#13293D", "#1B6CA8", "#4A6680", "#E2E8F0"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    labels = metrics_df["label"].tolist()
    rmses = metrics_df["rmse"].to_numpy()
    colors = [slate, slate, blue, navy, navy][: len(labels)]
    ax1.set_facecolor("#FFFFFF")
    ax1.yaxis.grid(True, color=grid, linewidth=0.7, zorder=0)
    ax1.set_axisbelow(True)
    bars = ax1.bar(labels, rmses, color=colors, width=0.55, zorder=3)
    for b, v in zip(bars, rmses):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=navy)
    ax1.set_ylim(0, max(rmses) * 1.16)
    ax1.set_title("5-Fold GroupKFold Weighted RMSE (Lebih Rendah Lebih Baik)", fontsize=9.8, fontweight="bold", color=navy, pad=8)
    ax1.set_ylabel("Weighted RMSE (Skor Matematika)", fontsize=8.6, color="#1F2933")
    for s in ["top", "right", "left"]:
        ax1.spines[s].set_visible(False)
    ax1.tick_params(axis="y", length=0, labelsize=8.2)
    ax1.tick_params(axis="x", labelsize=8.2)

    ax2.set_facecolor("#FFFFFF")
    ax2.yaxis.grid(True, color=grid, linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)
    x = np.arange(len(pv_df))
    ax2.plot(x, pv_df["rmse"], marker="o", color=navy, linewidth=1.8, markersize=5, label="Weighted RMSE")
    ax2.axhline(pv_df["rmse"].mean(), color=blue, linestyle="--", linewidth=1.2, label=f"Mean = {pv_df['rmse'].mean():.2f} ± {pv_df['rmse'].std():.2f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"PV{i}" for i in range(1, 11)], fontsize=8.2)
    ax2.set_ylim(pv_df["rmse"].min() - 3.0, pv_df["rmse"].max() + 3.0)
    ax2.set_title("Stabilitas Model Terbaik pada Plausible Values (PV1-PV10)", fontsize=9.8, fontweight="bold", color=navy, pad=8)
    ax2.set_ylabel("Weighted RMSE", fontsize=8.6, color="#1F2933")
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")
    for s in ["top", "right", "left"]:
        ax2.spines[s].set_visible(False)
    ax2.tick_params(axis="y", length=0, labelsize=8.2)

    fig.suptitle("Hasil Pemodelan Tabular Anggota 2 (PISA 2022 Indonesia)", fontsize=11.2, fontweight="bold", color=navy, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "member2_tabular_results.png"
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def verify_outputs(df: pd.DataFrame, schema: dict[str, Any], metrics_df: pd.DataFrame) -> None:
    """Self-check every exported OOF CSV, saved Pipeline, and README stage-gate."""
    for name in ["baseline", "ridge", "rf", "lgbm", "xgb"]:
        p = PREDS_DIR / f"oof_{name}.csv"
        assert p.exists(), f"Missing {p}"
        sub = pd.read_csv(p)
        assert list(sub.columns) == OOF_COLUMNS, f"Wrong columns in {p.name}: {list(sub.columns)}"
        assert len(sub) == len(df), f"Row mismatch in {p.name}"
        assert (sub["CNTSTUID"].to_numpy() == df["CNTSTUID"].to_numpy()).all(), f"ID mismatch in {p.name}"
        assert np.isfinite(sub[["y_true_reg", "y_pred_reg", "y_true_cls", "y_prob_cls", "W_FSTUWT"]].to_numpy()).all()
        assert ((sub["y_prob_cls"] >= 0.0) & (sub["y_prob_cls"] <= 1.0)).all()

    # Stage-gate: GBDT must beat baseline and linear model on weighted RMSE and PR-AUC
    by_model = metrics_df.set_index("model")
    best_gbdt_rmse = min(by_model.loc["lgbm", "rmse"], by_model.loc["xgb", "rmse"])
    best_gbdt_pr = max(by_model.loc["lgbm", "pr_auc"], by_model.loc["xgb", "pr_auc"])
    assert best_gbdt_rmse < by_model.loc["baseline", "rmse"], "GBDT failed to beat dummy baseline RMSE"
    assert best_gbdt_rmse < by_model.loc["ridge", "rmse"], "GBDT failed to beat Ridge RMSE"
    assert best_gbdt_pr > by_model.loc["baseline", "pr_auc"], "GBDT failed to beat dummy baseline PR-AUC"
    assert best_gbdt_pr > by_model.loc["ridge", "pr_auc"], "GBDT failed to beat LogReg PR-AUC"

    # Saved pipelines must reload cleanly and support TreeSHAP access (.named_steps['prep'] & ['model'])
    sample = df[schema["all_features"]].head(10)
    reg_pipe = joblib.load(MODELS_DIR / "best_tabular_reg.joblib")
    cls_pipe = joblib.load(MODELS_DIR / "best_tabular_cls.joblib")
    assert "prep" in reg_pipe.named_steps and "model" in reg_pipe.named_steps
    assert "prep" in cls_pipe.named_steps and "model" in cls_pipe.named_steps
    assert np.isfinite(reg_pipe.predict(sample)).all()
    probs = cls_pipe.predict_proba(sample)[:, 1]
    assert np.isfinite(probs).all() and ((probs >= 0.0) & (probs <= 1.0)).all()


def run_all() -> dict[str, Any]:
    """Execute full Member 2 training, tuning, PV1-PV10 check, and export."""
    df, splits, schema = load_data()
    y_reg = df["target_math"].to_numpy()
    y_cls = df["below_l2_math"].to_numpy()
    w = df[schema["weight_column"]].to_numpy()

    scaled_cache = prepare_fold_matrices(df, splits, schema, scale_numeric=True)
    tree_cache = prepare_fold_matrices(df, splits, schema, scale_numeric=False)

    records: list[dict[str, Any]] = []
    best_params: dict[str, dict[str, Any]] = {}

    # 1. Dummy Baseline (Weighted Mean / Majority)
    oof_b_reg, oof_b_cls, m_b_reg, m_b_cls = cv_dummy_baseline(splits, y_reg, y_cls, w)
    save_oof("baseline", df, splits, oof_b_reg, oof_b_cls)
    records.append({"model": "baseline", "label": "Baseline\n(Mean/Maj)", **m_b_reg, **m_b_cls})

    # 2. Linear, RF, LightGBM, XGBoost
    grids = get_search_grids()
    specs = [
        ("ridge", "Ridge /\nLogReg", scaled_cache),
        ("rf", "Random\nForest", tree_cache),
        ("lgbm", "LightGBM", tree_cache),
        ("xgb", "XGBoost", tree_cache),
    ]
    for family, label, cache in specs:
        cfg_reg, oof_reg, m_reg = tune_model_family(
            grids[family]["reg"],
            lambda c, fam=family, ca=cache: cv_regression(ca, y_reg, w, lambda: make_estimator(fam, "reg", c)),
            key_metric="rmse",
            higher_is_better=False,
        )
        cfg_cls, oof_cls, m_cls = tune_model_family(
            grids[family]["cls"],
            lambda c, fam=family, ca=cache: cv_classification(ca, y_cls, w, lambda: make_estimator(fam, "cls", c)),
            key_metric="pr_auc",
            higher_is_better=True,
        )
        save_oof(family, df, splits, oof_reg, oof_cls)
        best_params[family] = {"reg": cfg_reg, "cls": cfg_cls}
        records.append({"model": family, "label": label, **m_reg, **m_cls})

    metrics_df = pd.DataFrame(records)

    # Select best GBDT model for regression (lowest RMSE) and classification (highest PR-AUC)
    gbdt_df = metrics_df[metrics_df["model"].isin(["lgbm", "xgb"])]
    best_reg_family = str(gbdt_df.sort_values("rmse").iloc[0]["model"])
    best_cls_family = str(gbdt_df.sort_values("pr_auc", ascending=False).iloc[0]["model"])

    fit_and_save_best_pipelines(
        df,
        schema,
        best_reg_family,
        best_params[best_reg_family]["reg"],
        best_cls_family,
        best_params[best_cls_family]["cls"],
    )

    pv_df = check_pv_stability(
        df,
        tree_cache,
        schema,
        best_reg_family,
        best_params[best_reg_family]["reg"],
        best_cls_family,
        best_params[best_cls_family]["cls"],
    )
    domain_df = check_cross_domain(
        df,
        tree_cache,
        schema,
        best_reg_family,
        best_params[best_reg_family]["reg"],
        best_cls_family,
        best_params[best_cls_family]["cls"],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.drop(columns=["label"]).to_csv(OUT_DIR / "tabular_metrics.csv", index=False)
    pv_df.to_csv(OUT_DIR / "pv_stability.csv", index=False)
    domain_df.to_csv(OUT_DIR / "cross_domain_metrics.csv", index=False)
    (OUT_DIR / "best_tabular_params.json").write_text(
        json.dumps(
            {
                "best_reg_model": best_reg_family,
                "best_cls_model": best_cls_family,
                "tuned_params": best_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig_path = plot_results(metrics_df, pv_df)
    verify_outputs(df, schema, metrics_df)

    return {
        "metrics": metrics_df,
        "pv_stability": pv_df,
        "cross_domain": domain_df,
        "best_reg_model": best_reg_family,
        "best_cls_model": best_cls_family,
        "best_params": best_params,
        "figure": fig_path,
    }


def main() -> None:
    res = run_all()
    print("\n5-Fold GroupKFold Tabular Metrics (Math):")
    cols = ["model", "rmse", "train_rmse", "mae", "r2", "pr_auc", "train_pr_auc", "roc_auc", "macro_f1"]
    print(res["metrics"][cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nModel terbaik -> reg: {res['best_reg_model']}, cls: {res['best_cls_model']}")
    print("\nStabilitas PV1-PV10 (Math):")
    print(res["pv_stability"].describe().loc[["mean", "std", "min", "max"]].to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nCek lintas domain (PV1):")
    print(res["cross_domain"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nSelesai: semua file OOF, model joblib, dan grafik sudah disimpan.")


if __name__ == "__main__":
    main()
