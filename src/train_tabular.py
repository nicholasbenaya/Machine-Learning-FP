"""Member 2: CPMK-1, CPMK-2 (Bayesian Optimization), and CPMK-3 Tabular Benchmark.

Trains and evaluates all candidate tabular models on identical 5-fold GroupKFold
splits (CNTSCHID) for Regression (PV1MATH) and Classification (Below Level 2),
saving standardized out-of-fold predictions, best fitted models, Optuna tuning
records, and Plausible Value (PV1-PV10) stability checks.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_squared_error, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_pipeline import build_preprocessor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "pisa_idn_2022.parquet"
SPLITS_PATH = ROOT / "data" / "processed" / "splits.parquet"
SCHEMA_PATH = ROOT / "data" / "processed" / "feature_schema.json"

OUT_PREDS = ROOT / "outputs" / "preds"
OUT_MODELS = ROOT / "outputs" / "models"


def weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=w)))


def run_cv_regression(
    df: pd.DataFrame,
    folds: np.ndarray,
    schema: dict[str, Any],
    model_fn,
    scale_numeric: bool,
    pass_weight: bool = True,
    target_col: str = "target_math",
) -> tuple[np.ndarray, float]:
    features = schema["all_features"]
    y = df[target_col].to_numpy(dtype=float)
    w = df[schema["weight_column"]].to_numpy(dtype=float)
    oof = np.zeros(len(df), dtype=float)

    t0 = time.perf_counter()
    for f in range(5):
        tr = folds != f
        va = folds == f
        prep = build_preprocessor(schema, scale_numeric=scale_numeric)
        X_tr = prep.fit_transform(df.loc[tr, features])
        X_va = prep.transform(df.loc[va, features])

        model = model_fn()
        if pass_weight:
            model.fit(X_tr, y[tr], sample_weight=w[tr])
        else:
            model.fit(X_tr, y[tr])
        oof[va] = model.predict(X_va)
    elapsed = time.perf_counter() - t0
    return oof, elapsed


def run_cv_classification(
    df: pd.DataFrame,
    folds: np.ndarray,
    schema: dict[str, Any],
    model_fn,
    scale_numeric: bool,
    pass_weight: bool = True,
    target_col: str = "below_l2_math",
) -> tuple[np.ndarray, float]:
    features = schema["all_features"]
    y = df[target_col].to_numpy(dtype=int)
    w = df[schema["weight_column"]].to_numpy(dtype=float)
    oof_prob = np.zeros(len(df), dtype=float)

    t0 = time.perf_counter()
    for f in range(5):
        tr = folds != f
        va = folds == f
        prep = build_preprocessor(schema, scale_numeric=scale_numeric)
        X_tr = prep.fit_transform(df.loc[tr, features])
        X_va = prep.transform(df.loc[va, features])

        model = model_fn()
        if pass_weight:
            model.fit(X_tr, y[tr], sample_weight=w[tr])
        else:
            model.fit(X_tr, y[tr])
        probs = model.predict_proba(X_va)
        oof_prob[va] = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
    elapsed = time.perf_counter() - t0
    return oof_prob, elapsed


def precompute_fold_matrices(
    df: pd.DataFrame, folds: np.ndarray, schema: dict[str, Any], scale_numeric: bool = False
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute leak-free fold matrices strictly for fast Optuna Bayesian Optimization."""
    features = schema["all_features"]
    mats = []
    for f in range(5):
        tr = folds != f
        va = folds == f
        prep = build_preprocessor(schema, scale_numeric=scale_numeric)
        X_tr = prep.fit_transform(df.loc[tr, features])
        X_va = prep.transform(df.loc[va, features])
        mats.append((X_tr, X_va, tr, va))
    return mats


def tune_lgbm_reg(mats, y: np.ndarray, w: np.ndarray, n_trials: int = 12) -> dict[str, Any]:
    inner_mats = mats[:3]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 55),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        rmses = []
        for X_tr, X_va, tr, va in inner_mats:
            m = lgb.LGBMRegressor(**params)
            m.fit(X_tr, y[tr], sample_weight=w[tr])
            rmses.append(weighted_rmse(y[va], m.predict(X_va), w[va]))
        return float(np.mean(rmses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best.update({"random_state": 42, "n_jobs": -1, "verbose": -1})
    return best


def tune_xgb_reg(mats, y: np.ndarray, w: np.ndarray, n_trials: int = 10) -> dict[str, Any]:
    inner_mats = mats[:3]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 320),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 50.0),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist",
        }
        rmses = []
        for X_tr, X_va, tr, va in inner_mats:
            m = xgb.XGBRegressor(**params)
            m.fit(X_tr, y[tr], sample_weight=w[tr])
            rmses.append(weighted_rmse(y[va], m.predict(X_va), w[va]))
        return float(np.mean(rmses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best.update({"random_state": 42, "n_jobs": -1, "tree_method": "hist"})
    return best


def tune_lgbm_cls(mats, y: np.ndarray, w: np.ndarray, n_trials: int = 12) -> dict[str, Any]:
    inner_mats = mats[:3]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 55),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        aucs = []
        for X_tr, X_va, tr, va in inner_mats:
            m = lgb.LGBMClassifier(**params)
            m.fit(X_tr, y[tr], sample_weight=w[tr])
            aucs.append(float(roc_auc_score(y[va], m.predict_proba(X_va)[:, 1], sample_weight=w[va])))
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best.update({"class_weight": "balanced", "random_state": 42, "n_jobs": -1, "verbose": -1})
    return best


def save_oof(path: Path, df: pd.DataFrame, folds: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    out = pd.DataFrame({
        "CNTSTUID": df["CNTSTUID"].to_numpy(),
        "CNTSCHID": df["CNTSCHID"].to_numpy(),
        "fold": folds,
        "y_true": y_true,
        "y_pred": y_pred,
        "W_FSTUWT": df["W_FSTUWT"].to_numpy(),
    })
    out.to_csv(path, index=False)


def main() -> None:
    OUT_PREDS.mkdir(parents=True, exist_ok=True)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    splits = pd.read_parquet(SPLITS_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    assert (df["CNTSTUID"].to_numpy() == splits["CNTSTUID"].to_numpy()).all()
    folds = splits["fold"].to_numpy()
    y_reg = df["target_math"].to_numpy(dtype=float)
    y_cls = df["below_l2_math"].to_numpy(dtype=int)
    w = df["W_FSTUWT"].to_numpy(dtype=float)

    print("Precomputing leak-free fold matrices for Optuna Bayesian Optimization (CPMK-2)...")
    mats_unscaled = precompute_fold_matrices(df, folds, schema, scale_numeric=False)

    t0 = time.perf_counter()
    best_lgbm_reg_params = tune_lgbm_reg(mats_unscaled, y_reg, w, n_trials=12)
    lgbm_reg_tune_sec = time.perf_counter() - t0
    print(f"Optuna LGBM Reg done ({lgbm_reg_tune_sec:.1f}s)")

    t0 = time.perf_counter()
    best_xgb_reg_params = tune_xgb_reg(mats_unscaled, y_reg, w, n_trials=10)
    xgb_reg_tune_sec = time.perf_counter() - t0
    print(f"Optuna XGB Reg done ({xgb_reg_tune_sec:.1f}s)")

    t0 = time.perf_counter()
    best_lgbm_cls_params = tune_lgbm_cls(mats_unscaled, y_cls, w, n_trials=12)
    lgbm_cls_tune_sec = time.perf_counter() - t0
    print(f"Optuna LGBM Cls done ({lgbm_cls_tune_sec:.1f}s)")

    # ------------------ REGRESSION MODELS ------------------
    reg_specs = {
        "dummy_mean": (lambda: DummyRegressor(strategy="mean"), False, True, "Baseline"),
        "ridge": (lambda: Ridge(alpha=50.0, random_state=42), True, True, "CPMK-1 (Linear)"),
        "decision_tree": (lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=30, random_state=42), False, True, "CPMK-3 (Decision Tree)"),
        "random_forest": (lambda: RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=42), False, True, "CPMK-3 (Random Forest)"),
        "lightgbm_default": (lambda: lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1), False, True, "CPMK-3 (GBDT)"),
        "lightgbm_bayesopt": (lambda: lgb.LGBMRegressor(**best_lgbm_reg_params), False, True, "CPMK-2+3 (BayesOpt GBDT)"),
        "xgboost_default": (lambda: xgb.XGBRegressor(random_state=42, n_jobs=-1, tree_method="hist"), False, True, "CPMK-3 (GBDT)"),
        "xgboost_bayesopt": (lambda: xgb.XGBRegressor(**best_xgb_reg_params), False, True, "CPMK-2+3 (BayesOpt GBDT)"),
    }

    meta: dict[str, Any] = {"regression": {}, "classification": {}, "optuna": {}}
    meta["optuna"] = {
        "lgbm_reg_params": best_lgbm_reg_params,
        "lgbm_reg_tune_sec": round(lgbm_reg_tune_sec, 2),
        "xgb_reg_params": best_xgb_reg_params,
        "xgb_reg_tune_sec": round(xgb_reg_tune_sec, 2),
        "lgbm_cls_params": best_lgbm_cls_params,
        "lgbm_cls_tune_sec": round(lgbm_cls_tune_sec, 2),
    }

    best_reg_name = None
    best_reg_rmse = float("inf")

    print("\n=== REGRESSION 5-FOLD GROUPKFOLD (target_math) ===")
    for name, (fn, scale_num, use_w, cpmk_tag) in reg_specs.items():
        oof, sec = run_cv_regression(df, folds, schema, fn, scale_num, use_w)
        rmse = weighted_rmse(y_reg, oof, w)
        save_oof(OUT_PREDS / f"oof_reg_{name}.csv", df, folds, y_reg, oof)
        meta["regression"][name] = {"cpmk": cpmk_tag, "train_sec": round(sec, 2), "weighted_rmse": round(rmse, 3)}
        print(f"  {name:20s} | {cpmk_tag:25s} | RMSE={rmse:.2f} | {sec:.1f}s")
        if name != "dummy_mean" and rmse < best_reg_rmse:
            best_reg_rmse = rmse
            best_reg_name = name

    # ------------------ CLASSIFICATION MODELS ------------------
    pos_ratio = float((y_cls == 0).sum() / max((y_cls == 1).sum(), 1))
    cls_specs = {
        "dummy_majority": (lambda: DummyClassifier(strategy="most_frequent"), False, True, "Baseline"),
        "gaussian_nb": (lambda: GaussianNB(), True, True, "CPMK-1 (Bayes Rule)"),
        "logistic_regression": (lambda: LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42), True, True, "CPMK-1 (Linear)"),
        "decision_tree": (lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=42), False, True, "CPMK-3 (Decision Tree)"),
        "random_forest": (lambda: RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=42), False, True, "CPMK-3 (Random Forest)"),
        "lightgbm_default": (lambda: lgb.LGBMClassifier(class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1), False, True, "CPMK-3 (GBDT)"),
        "lightgbm_bayesopt": (lambda: lgb.LGBMClassifier(**best_lgbm_cls_params), False, True, "CPMK-2+3 (BayesOpt GBDT)"),
        "xgboost_default": (lambda: xgb.XGBClassifier(scale_pos_weight=pos_ratio, random_state=42, n_jobs=-1, tree_method="hist"), False, True, "CPMK-3 (GBDT)"),
    }

    best_cls_name = None
    best_cls_auc = -1.0

    print("\n=== CLASSIFICATION 5-FOLD GROUPKFOLD (below_l2_math) ===")
    for name, (fn, scale_num, use_w, cpmk_tag) in cls_specs.items():
        oof_p, sec = run_cv_classification(df, folds, schema, fn, scale_num, use_w)
        auc = float(roc_auc_score(y_cls, oof_p, sample_weight=w))
        prauc = float(average_precision_score(y_cls, oof_p, sample_weight=w))
        save_oof(OUT_PREDS / f"oof_cls_{name}.csv", df, folds, y_cls, oof_p)
        meta["classification"][name] = {
            "cpmk": cpmk_tag,
            "train_sec": round(sec, 2),
            "roc_auc": round(auc, 4),
            "pr_auc": round(prauc, 4),
        }
        print(f"  {name:20s} | {cpmk_tag:25s} | ROC-AUC={auc:.4f} | PR-AUC={prauc:.4f} | {sec:.1f}s")
        if name != "dummy_majority" and auc > best_cls_auc:
            best_cls_auc = auc
            best_cls_name = name

    # Fit & save empirically best full pipelines for SHAP & Streamlit demo
    assert best_reg_name is not None and best_cls_name is not None
    meta["best_tabular_reg"] = best_reg_name
    meta["best_tabular_cls"] = best_cls_name

    features = schema["all_features"]
    reg_fn, reg_scale, _, _ = reg_specs[best_reg_name]
    full_reg_pipe = Pipeline([
        ("prep", build_preprocessor(schema, scale_numeric=reg_scale)),
        ("model", reg_fn()),
    ])
    full_reg_pipe.fit(df[features], y_reg, model__sample_weight=w)
    joblib.dump(full_reg_pipe, OUT_MODELS / "best_tabular_reg.joblib")

    cls_fn, cls_scale, _, _ = cls_specs[best_cls_name]
    full_cls_pipe = Pipeline([
        ("prep", build_preprocessor(schema, scale_numeric=cls_scale)),
        ("model", cls_fn()),
    ])
    full_cls_pipe.fit(df[features], y_cls, model__sample_weight=w)
    joblib.dump(full_cls_pipe, OUT_MODELS / "best_tabular_cls.joblib")

    # Plausible Value (PV1MATH-PV10MATH) stability check on best tabular regression model
    print(f"\nRunning PV1-PV10 stability check on empirically best regressor ({best_reg_name})...")
    pv_rows = []
    for pv_col in schema["plausible_values"]["math"]:
        oof_pv, _ = run_cv_regression(df, folds, schema, reg_fn, reg_scale, True, target_col=pv_col)
        y_pv = df[pv_col].to_numpy(dtype=float)
        pv_rmse = weighted_rmse(y_pv, oof_pv, w)
        ss_res = np.sum(w * (y_pv - oof_pv) ** 2)
        ss_tot = np.sum(w * (y_pv - np.average(y_pv, weights=w)) ** 2)
        pv_r2 = float(1.0 - ss_res / ss_tot)
        pv_rows.append({"pv": pv_col, "weighted_rmse": round(pv_rmse, 3), "weighted_r2": round(pv_r2, 4)})
    pv_df = pd.DataFrame(pv_rows)
    pv_df.to_csv(ROOT / "outputs" / "pv_stability.csv", index=False)
    print(
        f"PV1-PV10 stability ({best_reg_name}): "
        f"RMSE mean={pv_df['weighted_rmse'].mean():.2f} +/- {pv_df['weighted_rmse'].std():.2f}, "
        f"R2 mean={pv_df['weighted_r2'].mean():.4f} +/- {pv_df['weighted_r2'].std():.4f}"
    )

    (ROOT / "outputs" / "tabular_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved best tabular models: {best_reg_name} (reg), {best_cls_name} (cls)")


if __name__ == "__main__":
    main()
