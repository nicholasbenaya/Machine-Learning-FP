"""Full CPMK 1-4 Comparative Benchmark on Combined PISA 2022 + 2025 Indonesia (n=27,607, 829 schools)."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_pipeline import build_preprocessor
from train_pytorch_mcmc_gp import TabularResidualMLP

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
plt.rcParams["font.family"] = "Segoe UI"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "pisa_idn_2022_2025.parquet"
SPLITS_PATH = ROOT / "data" / "processed" / "splits_multi_cycle.parquet"
SCHEMA_PATH = ROOT / "data" / "processed" / "feature_schema_multi_cycle.json"

OUT_DIR = ROOT / "outputs" / "multi_cycle"
FIG_DIR = ROOT / "docs" / "figures" / "multi_cycle"

NAVY = "#13293D"
BLUE = "#1B6CA8"
SLATE = "#4A6680"
MUTED = "#52606D"
GRID = "#E2E8F0"


def w_rmse(yt, yp, w):
    return float(np.sqrt(mean_squared_error(yt, yp, sample_weight=w)))


def w_r2(yt, yp, w):
    return float(r2_score(yt, yp, sample_weight=w))


def run_cv_reg(df, folds, schema, model_fn, scale_num, target_col="target_math"):
    features = schema["all_features"]
    y = df[target_col].to_numpy(dtype=float)
    w = df["W_FSTUWT"].to_numpy(dtype=float)
    oof = np.zeros(len(df))
    t0 = time.perf_counter()
    for f in range(5):
        tr, va = folds != f, folds == f
        prep = build_preprocessor(schema, scale_numeric=scale_num)
        X_tr = prep.fit_transform(df.loc[tr, features])
        X_va = prep.transform(df.loc[va, features])
        m = model_fn()
        m.fit(X_tr, y[tr], sample_weight=w[tr])
        oof[va] = m.predict(X_va)
    return oof, time.perf_counter() - t0


def run_cv_cls(df, folds, schema, model_fn, scale_num, target_col="below_l2_math"):
    features = schema["all_features"]
    y = df[target_col].to_numpy(dtype=int)
    w = df["W_FSTUWT"].to_numpy(dtype=float)
    oof = np.zeros(len(df))
    t0 = time.perf_counter()
    for f in range(5):
        tr, va = folds != f, folds == f
        prep = build_preprocessor(schema, scale_numeric=scale_num)
        X_tr = prep.fit_transform(df.loc[tr, features])
        X_va = prep.transform(df.loc[va, features])
        m = model_fn()
        m.fit(X_tr, y[tr], sample_weight=w[tr])
        p = m.predict_proba(X_va)
        oof[va] = p[:, 1] if p.shape[1] > 1 else p[:, 0]
    return oof, time.perf_counter() - t0


def run_pytorch_multi(df, folds, schema):
    torch.manual_seed(42)
    np.random.seed(42)
    features = schema["all_features"]
    y_reg = df["target_math"].to_numpy(dtype=np.float32)
    y_cls = df["below_l2_math"].to_numpy(dtype=np.float32)
    w_raw = df["W_FSTUWT"].to_numpy(dtype=np.float32)
    w_norm = w_raw / w_raw.mean()
    y_mean, y_std = float(y_reg.mean()), float(y_reg.std())

    oof_reg = np.zeros(len(df))
    t0 = time.perf_counter()
    for f in range(5):
        tr, va = folds != f, folds == f
        prep = build_preprocessor(schema, scale_numeric=True)
        X_tr = torch.tensor(prep.fit_transform(df.loc[tr, features]), dtype=torch.float32)
        X_va = torch.tensor(prep.transform(df.loc[va, features]), dtype=torch.float32)
        yt_tr = torch.tensor((y_reg[tr] - y_mean) / y_std, dtype=torch.float32)
        yt_va = torch.tensor((y_reg[va] - y_mean) / y_std, dtype=torch.float32)
        wt_tr = torch.tensor(w_norm[tr], dtype=torch.float32)
        wt_va = torch.tensor(w_norm[va], dtype=torch.float32)
        model = TabularResidualMLP(X_tr.shape[1], hidden=128, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        huber = nn.HuberLoss(reduction="none", delta=1.5)
        best_v, best_p, bad = float("inf"), None, 0
        for _ in range(30):
            model.train()
            perm = torch.randperm(len(X_tr))
            for i in range(0, len(X_tr), 512):
                idx = perm[i : i + 512]
                opt.zero_grad()
                loss = (huber(model(X_tr[idx]), yt_tr[idx]) * wt_tr[idx]).mean()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vp = model(X_va)
                vl = float((huber(vp, yt_va) * wt_va).mean().item())
            if vl < best_v - 1e-4:
                best_v, best_p, bad = vl, (vp.numpy() * y_std) + y_mean, 0
            else:
                bad += 1
                if bad >= 6:
                    break
        oof_reg[va] = best_p
    reg_sec = time.perf_counter() - t0

    oof_cls = np.zeros(len(df))
    pos_w = torch.tensor([float((y_cls == 0).sum() / max((y_cls == 1).sum(), 1))], dtype=torch.float32)
    t0 = time.perf_counter()
    for f in range(5):
        tr, va = folds != f, folds == f
        prep = build_preprocessor(schema, scale_numeric=True)
        X_tr = torch.tensor(prep.fit_transform(df.loc[tr, features]), dtype=torch.float32)
        X_va = torch.tensor(prep.transform(df.loc[va, features]), dtype=torch.float32)
        yt_tr = torch.tensor(y_cls[tr], dtype=torch.float32)
        yt_va = torch.tensor(y_cls[va], dtype=torch.float32)
        wt_tr = torch.tensor(w_norm[tr], dtype=torch.float32)
        wt_va = torch.tensor(w_norm[va], dtype=torch.float32)
        model = TabularResidualMLP(X_tr.shape[1], hidden=128, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_w)
        best_v, best_p, bad = float("inf"), None, 0
        for _ in range(25):
            model.train()
            perm = torch.randperm(len(X_tr))
            for i in range(0, len(X_tr), 512):
                idx = perm[i : i + 512]
                opt.zero_grad()
                loss = (bce(model(X_tr[idx]), yt_tr[idx]) * wt_tr[idx]).mean()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vl_logits = model(X_va)
                vl = float((bce(vl_logits, yt_va) * wt_va).mean().item())
            if vl < best_v - 1e-4:
                best_v, best_p, bad = vl, torch.sigmoid(vl_logits).numpy(), 0
            else:
                bad += 1
                if bad >= 6:
                    break
        oof_cls[va] = best_p
    cls_sec = time.perf_counter() - t0
    return oof_reg, reg_sec, oof_cls, cls_sec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    splits = pd.read_parquet(SPLITS_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    folds = splits["fold"].to_numpy()
    features = schema["all_features"]
    y_reg = df["target_math"].to_numpy(dtype=float)
    y_cls = df["below_l2_math"].to_numpy(dtype=int)
    w = df["W_FSTUWT"].to_numpy(dtype=float)

    print(f"Loaded combined 2022+2025 dataset: n={len(df)}, schools={df['school_uid'].nunique()}, features={len(features)}")
    for cyc, g in df.groupby("cycle"):
        gw = g["W_FSTUWT"].to_numpy()
        print(
            f"  Cycle {cyc}: n={len(g)}, schools={g['CNTSCHID'].nunique()} | "
            f"Math={np.average(g['target_math'], weights=gw):.1f} (<L2={np.average(g['below_l2_math'], weights=gw)*100:.1f}%), "
            f"Read={np.average(g['target_read'], weights=gw):.1f}, Scie={np.average(g['target_scie'], weights=gw):.1f}"
        )

    # Precompute 3 inner folds for fast Optuna Bayesian Optimization (CPMK-2)
    inner_mats = []
    for f in range(3):
        tr, va = folds != f, folds == f
        prep = build_preprocessor(schema, scale_numeric=False)
        inner_mats.append((prep.fit_transform(df.loc[tr, features]), prep.transform(df.loc[va, features]), tr, va))

    def tune_lgbm(task: str, n_trials: int = 10):
        def obj(trial: optuna.Trial) -> float:
            p = {
                "n_estimators": trial.suggest_int("n_estimators", 120, 350),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 55),
                "min_child_samples": trial.suggest_int("min_child_samples", 25, 120),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "random_state": 42, "n_jobs": -1, "verbose": -1,
            }
            scores = []
            for X_tr, X_va, tr, va in inner_mats:
                if task == "reg":
                    m = lgb.LGBMRegressor(**p)
                    m.fit(X_tr, y_reg[tr], sample_weight=w[tr])
                    scores.append(w_rmse(y_reg[va], m.predict(X_va), w[va]))
                else:
                    m = lgb.LGBMClassifier(class_weight="balanced", **p)
                    m.fit(X_tr, y_cls[tr], sample_weight=w[tr])
                    scores.append(float(roc_auc_score(y_cls[va], m.predict_proba(X_va)[:, 1], sample_weight=w[va])))
            return float(np.mean(scores))

        st = optuna.create_study(direction="minimize" if task == "reg" else "maximize", sampler=optuna.samplers.TPESampler(seed=42))
        st.optimize(obj, n_trials=n_trials, show_progress_bar=False)
        best = dict(st.best_params)
        best.update({"random_state": 42, "n_jobs": -1, "verbose": -1})
        if task == "cls":
            best["class_weight"] = "balanced"
        return best

    print("Running Optuna Bayesian Optimization (CPMK-2) on 27,607 combined rows...")
    best_lgbm_reg = tune_lgbm("reg", n_trials=10)
    best_lgbm_cls = tune_lgbm("cls", n_trials=10)

    reg_specs = [
        ("dummy_mean", "Baseline (Weighted Mean)", lambda: DummyRegressor(strategy="mean"), False),
        ("ridge", "CPMK-1: Ridge Regression", lambda: Ridge(alpha=50.0, random_state=42), True),
        ("decision_tree", "CPMK-3: Decision Tree", lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=40, random_state=42), False),
        ("random_forest", "CPMK-3: Random Forest", lambda: RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=12, n_jobs=-1, random_state=42), False),
        ("lightgbm_default", "CPMK-3: LightGBM (Default)", lambda: lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1), False),
        ("lightgbm_bayesopt", "CPMK-2+3: LightGBM (BayesOpt)", lambda: lgb.LGBMRegressor(**best_lgbm_reg), False),
        ("xgboost_default", "CPMK-3: XGBoost (Default)", lambda: xgb.XGBRegressor(random_state=42, n_jobs=-1, tree_method="hist"), False),
    ]

    reg_rows = []
    oof_store_reg = {}
    for name, lbl, fn, sc in reg_specs:
        oof, sec = run_cv_reg(df, folds, schema, fn, sc)
        oof_store_reg[name] = oof
        reg_rows.append({
            "model": name, "cpmk_label": lbl,
            "weighted_rmse": round(w_rmse(y_reg, oof, w), 2),
            "weighted_mae": round(float(mean_absolute_error(y_reg, oof, sample_weight=w)), 2),
            "weighted_r2": round(w_r2(y_reg, oof, w), 4),
            "train_sec": round(sec, 2),
        })

    pos_ratio = float((y_cls == 0).sum() / max((y_cls == 1).sum(), 1))
    cls_specs = [
        ("dummy_majority", "Baseline (Majority Class)", lambda: DummyClassifier(strategy="most_frequent"), False),
        ("gaussian_nb", "CPMK-1: Gaussian Naive Bayes", lambda: GaussianNB(), True),
        ("logistic_regression", "CPMK-1: Logistic Regression", lambda: LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42), True),
        ("decision_tree", "CPMK-3: Decision Tree", lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=40, class_weight="balanced", random_state=42), False),
        ("random_forest", "CPMK-3: Random Forest", lambda: RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=12, class_weight="balanced", n_jobs=-1, random_state=42), False),
        ("lightgbm_default", "CPMK-3: LightGBM (Default)", lambda: lgb.LGBMClassifier(class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1), False),
        ("lightgbm_bayesopt", "CPMK-2+3: LightGBM (BayesOpt)", lambda: lgb.LGBMClassifier(**best_lgbm_cls), False),
        ("xgboost_default", "CPMK-3: XGBoost (Default)", lambda: xgb.XGBClassifier(scale_pos_weight=pos_ratio, random_state=42, n_jobs=-1, tree_method="hist"), False),
    ]

    cls_rows = []
    oof_store_cls = {}
    for name, lbl, fn, sc in cls_specs:
        oof, sec = run_cv_cls(df, folds, schema, fn, sc)
        oof_store_cls[name] = oof
        best_f1 = float(f1_score(y_cls, np.ones_like(y_cls), average="macro", sample_weight=w)) if name == "dummy_majority" else max(
            float(f1_score(y_cls, (oof >= t).astype(int), average="macro", sample_weight=w)) for t in np.linspace(0.3, 0.8, 21)
        )
        cls_rows.append({
            "model": name, "cpmk_label": lbl,
            "roc_auc": round(float(roc_auc_score(y_cls, oof, sample_weight=w)), 4),
            "pr_auc": round(float(average_precision_score(y_cls, oof, sample_weight=w)), 4),
            "macro_f1": round(best_f1, 4),
            "train_sec": round(sec, 2),
        })

    # PyTorch Residual MLP (CPMK-4)
    print("Training PyTorch Tabular Residual MLP (CPMK-4) on 27,607 rows...")
    pt_reg, pt_reg_sec, pt_cls, pt_cls_sec = run_pytorch_multi(df, folds, schema)
    oof_store_reg["pytorch_mlp"] = pt_reg
    oof_store_cls["pytorch_mlp"] = pt_cls
    reg_rows.append({
        "model": "pytorch_mlp", "cpmk_label": "CPMK-4: PyTorch Residual MLP",
        "weighted_rmse": round(w_rmse(y_reg, pt_reg, w), 2),
        "weighted_mae": round(float(mean_absolute_error(y_reg, pt_reg, sample_weight=w)), 2),
        "weighted_r2": round(w_r2(y_reg, pt_reg, w), 4),
        "train_sec": round(pt_reg_sec, 2),
    })
    pt_f1 = max(float(f1_score(y_cls, (pt_cls >= t).astype(int), average="macro", sample_weight=w)) for t in np.linspace(0.3, 0.8, 21))
    cls_rows.append({
        "model": "pytorch_mlp", "cpmk_label": "CPMK-4: PyTorch Residual MLP",
        "roc_auc": round(float(roc_auc_score(y_cls, pt_cls, sample_weight=w)), 4),
        "pr_auc": round(float(average_precision_score(y_cls, pt_cls, sample_weight=w)), 4),
        "macro_f1": round(pt_f1, 4),
        "train_sec": round(pt_cls_sec, 2),
    })

    reg_df = pd.DataFrame(reg_rows).sort_values("weighted_rmse").reset_index(drop=True)
    cls_df = pd.DataFrame(cls_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    reg_df.to_csv(OUT_DIR / "eval_regression_2022_2025.csv", index=False)
    cls_df.to_csv(OUT_DIR / "eval_classification_2022_2025.csv", index=False)

    print("\n=== COMBINED 2022+2025 REGRESSION RANKING ===")
    print(reg_df[["cpmk_label", "weighted_rmse", "weighted_r2", "train_sec"]].to_string(index=False))
    print("\n=== COMBINED 2022+2025 CLASSIFICATION RANKING ===")
    print(cls_df[["cpmk_label", "roc_auc", "pr_auc", "macro_f1", "train_sec"]].to_string(index=False))

    # Cross-domain (Math, Reading, Science) with LightGBM BayesOpt
    cd_rows = []
    for dom, r_col, c_col in [
        ("Math", "target_math", "below_l2_math"),
        ("Reading", "target_read", "below_l2_read"),
        ("Science", "target_scie", "below_l2_scie"),
    ]:
        oof_r, _ = run_cv_reg(df, folds, schema, lambda: lgb.LGBMRegressor(**best_lgbm_reg), False, target_col=r_col)
        oof_c, _ = run_cv_cls(df, folds, schema, lambda: lgb.LGBMClassifier(**best_lgbm_cls), False, target_col=c_col)
        yt_r, yt_c = df[r_col].to_numpy(float), df[c_col].to_numpy(int)
        cd_rows.append({
            "domain": dom,
            "weighted_rmse": round(w_rmse(yt_r, oof_r, w), 2),
            "weighted_r2": round(w_r2(yt_r, oof_r, w), 4),
            "roc_auc": round(float(roc_auc_score(yt_c, oof_c, sample_weight=w)), 4),
            "pr_auc": round(float(average_precision_score(yt_c, oof_c, sample_weight=w)), 4),
        })
    cd_df = pd.DataFrame(cd_rows)
    cd_df.to_csv(OUT_DIR / "cross_domain_2022_2025.csv", index=False)
    print("\n=== CROSS-DOMAIN (2022+2025) ===")
    print(cd_df.to_string(index=False))

    # Cycle slice check (2022 vs 2025 error on winning model)
    best_reg_name = str(reg_df.loc[reg_df["model"] != "dummy_mean", "model"].iloc[0])
    oof_best = oof_store_reg[best_reg_name]
    cyc_rows = []
    for cyc in [2022, 2025]:
        m = df["cycle"].to_numpy() == cyc
        cyc_rows.append({
            "cycle": cyc, "n_students": int(m.sum()),
            "weighted_rmse": round(w_rmse(y_reg[m], oof_best[m], w[m]), 2),
            "weighted_r2": round(w_r2(y_reg[m], oof_best[m], w[m]), 4),
        })
    pd.DataFrame(cyc_rows).to_csv(OUT_DIR / "cycle_slice_metrics.csv", index=False)

    # Gaussian Process on 829 combined schools (CPMK-2)
    sch_cols = [c for c in ["cycle", "ESCS", "ICTRES", "TEACHSUP", "EDUSHORT", "STAFFSHORT", "DIGPREP", "CLSIZE", "SC001Q01TA"] if c in df.columns]
    agg = df.groupby("school_uid", as_index=False)[sch_cols + ["target_math"]].mean()
    X_s = agg[sch_cols].fillna(agg[sch_cols].median()).to_numpy(float)
    y_s = agg["target_math"].to_numpy(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    gp_m, gp_s = np.zeros(len(agg)), np.zeros(len(agg))
    t0 = time.perf_counter()
    for tr, va in kf.split(X_s):
        sc = StandardScaler()
        gp = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=2.0) + WhiteKernel(noise_level=0.5),
            normalize_y=True, n_restarts_optimizer=1, random_state=42
        )
        gp.fit(sc.fit_transform(X_s[tr]), y_s[tr])
        gp_m[va], gp_s[va] = gp.predict(sc.transform(X_s[va]), return_std=True)
    gp_res = {
        "n_schools": int(len(agg)),
        "rmse": round(float(np.sqrt(mean_squared_error(y_s, gp_m))), 2),
        "r2": round(float(r2_score(y_s, gp_m)), 4),
        "coverage_95_pct": round(float(np.mean(np.abs(y_s - gp_m) <= 1.96 * gp_s) * 100.0), 1),
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "gp_829_schools.json").write_text(json.dumps(gp_res, indent=2), encoding="utf-8")
    print(f"\nGaussian Process (829 schools) | RMSE={gp_res['rmse']}, R2={gp_res['r2']}, 95% Cov={gp_res['coverage_95_pct']}% ({gp_res['train_sec']}s)")

    # MCMC Gibbs Sampler on 27,607 students (CPMK-4)
    mcmc_map = [
        ("cycle", "Efek Siklus (2025 vs 2022)"),
        ("ESCS", "Status Ekonomi-Sosial (ESCS)"),
        ("ICTRES", "Sumber Daya TIK Rumah (ICTRES)"),
        ("ST322Q01JA", "Matikan Notifikasi Medsos di Kelas"),
        ("ST322Q06JA", "Tekanan Online/Balas Pesan di Kelas"),
        ("TEACHSUP", "Dukungan Guru (TEACHSUP)"),
        ("EDUSHORT", "Kekurangan Fasilitas Sekolah (EDUSHORT)"),
        ("STAFFSHORT", "Kekurangan Guru (STAFFSHORT)"),
    ]
    mcols = [c for c, _ in mcmc_map if c in df.columns]
    mlbls = [l for c, l in mcmc_map if c in df.columns]
    sub = df[mcols + ["target_math"]].copy()
    for c in mcols:
        sub[c] = sub[c].fillna(sub[c].median())
    X_m = np.column_stack([np.ones(len(sub)), StandardScaler().fit_transform(sub[mcols].to_numpy(float))])
    y_m = sub["target_math"].to_numpy(float)
    n, p = X_m.shape
    rng = np.random.default_rng(42)
    tau0_inv = np.eye(p) / (50.0 ** 2)
    tau0_inv[0, 0] = 1.0 / (500.0 ** 2)
    XtX, Xty = X_m.T @ X_m, X_m.T @ y_m
    draws, sigma2 = np.zeros((3000, p)), float(np.var(y_m))
    for it in range(3800):
        cov = np.linalg.inv(XtX / sigma2 + tau0_inv)
        beta = rng.multivariate_normal(cov @ (Xty / sigma2), cov)
        r = y_m - X_m @ beta
        sigma2 = 1.0 / rng.gamma(2.0 + 0.5 * n, 1.0 / (2.0 + 0.5 * float(r @ r)))
        if it >= 800:
            draws[it - 800] = beta
    mcmc_df = pd.DataFrame([
        {
            "feature": c, "label": l,
            "posterior_mean": round(float(draws[:, i].mean()), 2),
            "ci_low_95": round(float(np.percentile(draws[:, i], 2.5)), 2),
            "ci_high_95": round(float(np.percentile(draws[:, i], 97.5)), 2),
        }
        for i, (c, l) in enumerate(zip(mcols, mlbls), start=1)
    ]).sort_values("posterior_mean")
    mcmc_df.to_csv(OUT_DIR / "mcmc_posterior_2022_2025.csv", index=False)

    # Fit full best LightGBM BayesOpt models + TreeSHAP
    full_reg = Pipeline([("prep", build_preprocessor(schema, scale_numeric=False)), ("model", lgb.LGBMRegressor(**best_lgbm_reg))])
    full_reg.fit(df[features], y_reg, model__sample_weight=w)
    joblib.dump(full_reg, OUT_DIR / "best_multi_cycle_reg.joblib")

    full_cls = Pipeline([("prep", build_preprocessor(schema, scale_numeric=False)), ("model", lgb.LGBMClassifier(**best_lgbm_cls))])
    full_cls.fit(df[features], y_cls, model__sample_weight=w)
    joblib.dump(full_cls, OUT_DIR / "best_multi_cycle_cls.joblib")

    sample_df = df.sample(n=2500, random_state=42)
    X_sh = full_reg.named_steps["prep"].transform(sample_df[features])
    fnames = [n.replace("num_ord__", "").replace("nom__", "") for n in full_reg.named_steps["prep"].get_feature_names_out()]
    sv = shap.TreeExplainer(full_reg.named_steps["model"]).shap_values(X_sh)
    imp = pd.DataFrame({"feature": fnames, "mean_abs_shap": np.round(np.abs(sv).mean(axis=0), 3)}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(OUT_DIR / "shap_importance_2022_2025.csv", index=False)
    print("\nTop 6 TreeSHAP (2022+2025):", imp.head(6).to_dict(orient="records"))

    # --- Plot 1: Model Comparison (2022+2025) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    r_p = reg_df.sort_values("weighted_rmse", ascending=False)
    y1 = np.arange(len(r_p))
    ax1.barh(y1, r_p["weighted_rmse"], color=[BLUE if m == best_reg_name else (NAVY if "dummy" not in m else "#94A3B8") for m in r_p["model"]], height=0.62, zorder=3)
    ax1.xaxis.grid(True, color=GRID, linewidth=0.7); ax1.set_axisbelow(True)
    for yi, v in zip(y1, r_p["weighted_rmse"]):
        ax1.text(v + 0.6, yi, f"{v:.2f}", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax1.set_yticks(y1); ax1.set_yticklabels(r_p["cpmk_label"], fontsize=8.3)
    ax1.set_xlim(0, r_p["weighted_rmse"].max() * 1.15); ax1.set_xlabel("Weighted RMSE (Lebih Rendah = Lebih Baik)", fontsize=8.6)
    ax1.set_title("Regresi Skor Matematika (2022 + 2025)", fontsize=10.0, fontweight="bold", color=NAVY)
    for s in ["top", "right"]: ax1.spines[s].set_visible(False)

    best_cls_name = str(cls_df.loc[cls_df["model"] != "dummy_majority", "model"].iloc[0])
    c_p = cls_df.sort_values("roc_auc", ascending=True)
    y2 = np.arange(len(c_p))
    ax2.barh(y2, c_p["roc_auc"], color=[BLUE if m == best_cls_name else (NAVY if "dummy" not in m else "#94A3B8") for m in c_p["model"]], height=0.62, zorder=3)
    ax2.xaxis.grid(True, color=GRID, linewidth=0.7); ax2.set_axisbelow(True)
    for yi, v in zip(y2, c_p["roc_auc"]):
        ax2.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.set_yticks(y2); ax2.set_yticklabels(c_p["cpmk_label"], fontsize=8.3)
    ax2.set_xlim(0.4, min(1.0, c_p["roc_auc"].max() * 1.12)); ax2.set_xlabel("Weighted ROC-AUC (Lebih Tinggi = Lebih Baik)", fontsize=8.6)
    ax2.set_title("Klasifikasi Risiko < Level 2 (2022 + 2025)", fontsize=10.0, fontweight="bold", color=NAVY)
    for s in ["top", "right"]: ax2.spines[s].set_visible(False)
    fig.suptitle("Perbandingan Model Lintas CPMK 1-4 pada Data Gabungan PISA 2022 + 2025 (n=27.607 Siswa, 829 Sekolah)", fontsize=10.8, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "model_comparison_2022_2025.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Plot 2: SHAP + MCMC side-by-side ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    t10 = imp.head(10).iloc[::-1]
    y_s1 = np.arange(len(t10))
    ax1.barh(y_s1, t10["mean_abs_shap"], color=[BLUE if i >= 7 else NAVY for i in range(len(t10))], height=0.62, zorder=3)
    ax1.xaxis.grid(True, color=GRID, linewidth=0.7); ax1.set_axisbelow(True)
    for yi, v in zip(y_s1, t10["mean_abs_shap"]):
        ax1.text(v + 0.2, yi, f"{v:.2f}", va="center", fontsize=8.2, fontweight="bold", color=NAVY)
    ax1.set_yticks(y_s1); ax1.set_yticklabels(t10["feature"], fontsize=8.5)
    ax1.set_xlim(0, t10["mean_abs_shap"].max() * 1.18); ax1.set_xlabel("Rata-rata |SHAP| (Poin PISA)", fontsize=8.6)
    ax1.set_title("TreeSHAP Top 10 Fitur (2022 + 2025)", fontsize=9.8, fontweight="bold", color=NAVY)
    for s in ["top", "right"]: ax1.spines[s].set_visible(False)

    y_m2 = np.arange(len(mcmc_df))
    ax2.xaxis.grid(True, color=GRID, linewidth=0.7); ax2.axvline(0, color=MUTED, linestyle="--", linewidth=1.0)
    for yi, (_, row) in zip(y_m2, mcmc_df.iterrows()):
        m_val, lo, hi = row["posterior_mean"], row["ci_low_95"], row["ci_high_95"]
        col = BLUE if m_val >= 0 else NAVY
        ax2.errorbar(m_val, yi, xerr=[[m_val - lo], [hi - m_val]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=5.0)
        ax2.text(m_val + (hi - m_val + 0.4 if m_val >= 0 else -(m_val - lo + 0.4)), yi, f"{m_val:+.1f}", va="center", ha="left" if m_val >= 0 else "right", fontsize=8.0, fontweight="bold", color=col)
    ax2.set_yticks(y_m2); ax2.set_yticklabels(mcmc_df["label"], fontsize=8.0)
    ax2.set_xlabel("Efek Posterior per +1 SD (95% Credible Interval)", fontsize=8.6)
    ax2.set_title("MCMC Bayesian Regression (n=27.607)", fontsize=9.8, fontweight="bold", color=NAVY)
    for s in ["top", "right", "left"]: ax2.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "shap_and_mcmc_2022_2025.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    print("ALL MULTI-CYCLE (2022+2025) BENCHMARKS & FIGURES SAVED.")


if __name__ == "__main__":
    main()
