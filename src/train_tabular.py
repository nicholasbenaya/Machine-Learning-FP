import json
import sys
from pathlib import Path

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

DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
PREDS_DIR = OUT_DIR / "preds"
MODELS_DIR = OUT_DIR / "models"
FIG_DIR = ROOT / "docs" / "figures"

OOF_COLS = [
    "CNTSTUID",
    "fold",
    "y_true_reg",
    "y_pred_reg",
    "y_true_cls",
    "y_prob_cls",
    "W_FSTUWT",
]
SEED = 42

PARAM_GRIDS = {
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


def load_data():
    df = pd.read_parquet(DATA_DIR / "pisa_idn_2022.parquet")
    splits = pd.read_parquet(DATA_DIR / "splits.parquet")
    schema = json.loads((DATA_DIR / "feature_schema.json").read_text(encoding="utf-8"))
    assert (df["CNTSTUID"].to_numpy() == splits["CNTSTUID"].to_numpy()).all()
    return df, splits, schema


def reg_metrics(y_true, y_pred, w):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=w))),
        "mae": float(mean_absolute_error(y_true, y_pred, sample_weight=w)),
        "r2": float(r2_score(y_true, y_pred, sample_weight=w)),
    }


def cls_metrics(y_true, y_prob, w, threshold=0.5):
    y_hat = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob, sample_weight=w)),
        "roc_auc": float(roc_auc_score(y_true, y_prob, sample_weight=w)),
        "macro_f1": float(f1_score(y_true, y_hat, average="macro", sample_weight=w)),
    }


def norm_weights(w):
    # Skala W_FSTUWT rata-rata ~282, dinormalisasi ke mean 1 supaya regularisasi tetap normal
    return w / np.mean(w)


def balanced_weights(y, w):
    w_norm = norm_weights(w)
    w_pos = float(w_norm[y == 1].sum())
    w_neg = float(w_norm[y == 0].sum())
    total = w_pos + w_neg
    out = w_norm.copy()
    out[y == 1] *= total / (2.0 * w_pos)
    out[y == 0] *= total / (2.0 * w_neg)
    return out


def build_fold_cache(df, splits, schema, scale_numeric=False):
    features = schema["all_features"]
    folds = splits["fold"].to_numpy()
    cache = []
    for fold in range(5):
        va = folds == fold
        tr = ~va
        prep = build_preprocessor(schema, scale_numeric=scale_numeric)
        X_tr = prep.fit_transform(df.loc[tr, features])
        X_va = prep.transform(df.loc[va, features])
        cache.append((np.flatnonzero(tr), np.flatnonzero(va), X_tr, X_va))
    return cache


def build_model(name, task, params):
    if name == "ridge":
        if task == "reg":
            return Ridge(**params)
        return LogisticRegression(max_iter=1000, random_state=SEED, **params)
    if name == "rf":
        cls = RandomForestRegressor if task == "reg" else RandomForestClassifier
        return cls(random_state=SEED, n_jobs=-1, **params)
    if name == "lgbm":
        cls = LGBMRegressor if task == "reg" else LGBMClassifier
        return cls(subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1, **params)
    if name == "xgb":
        if task == "reg":
            return XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=-1, **params)
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=-1, **params)
    raise ValueError(f"Model tidak dikenal: {name}/{task}")


def eval_cv(fold_cache, y, w, name, task, params):
    oof = np.zeros(len(y), dtype=np.float64)
    train_scores = []

    for tr_idx, va_idx, X_tr, X_va in fold_cache:
        model = build_model(name, task, params)
        sw = norm_weights(w[tr_idx]) if task == "reg" else balanced_weights(y[tr_idx], w[tr_idx])
        model.fit(X_tr, y[tr_idx], sample_weight=sw)

        if task == "reg":
            oof[va_idx] = model.predict(X_va)
            train_scores.append(reg_metrics(y[tr_idx], model.predict(X_tr), w[tr_idx])["rmse"])
        else:
            oof[va_idx] = model.predict_proba(X_va)[:, 1]
            train_scores.append(cls_metrics(y[tr_idx], model.predict_proba(X_tr)[:, 1], w[tr_idx])["pr_auc"])

    if task == "reg":
        m = reg_metrics(y, oof, w)
        m["train_rmse"] = float(np.mean(train_scores))
        m["rmse_gap"] = float(m["rmse"] - m["train_rmse"])
    else:
        m = cls_metrics(y, oof, w)
        m["train_pr_auc"] = float(np.mean(train_scores))
        m["pr_auc_gap"] = float(m["train_pr_auc"] - m["pr_auc"])
    return oof, m


def run_baseline(splits, y_reg, y_cls, w):
    folds = splits["fold"].to_numpy()
    oof_reg = np.zeros(len(y_reg), dtype=np.float64)
    oof_cls = np.zeros(len(y_cls), dtype=np.float64)
    tr_rmses, tr_prs = [], []

    for fold in range(5):
        va = folds == fold
        tr = ~va
        mean_y = float(np.average(y_reg[tr], weights=w[tr]))
        rate_y = float(np.average(y_cls[tr], weights=w[tr]))
        oof_reg[va] = mean_y
        oof_cls[va] = rate_y
        tr_rmses.append(reg_metrics(y_reg[tr], np.full(tr.sum(), mean_y), w[tr])["rmse"])
        tr_prs.append(cls_metrics(y_cls[tr], np.full(tr.sum(), rate_y), w[tr])["pr_auc"])

    m_reg = reg_metrics(y_reg, oof_reg, w)
    m_reg["train_rmse"] = float(np.mean(tr_rmses))
    m_reg["rmse_gap"] = float(m_reg["rmse"] - m_reg["train_rmse"])

    m_cls = cls_metrics(y_cls, oof_cls, w)
    m_cls["train_pr_auc"] = float(np.mean(tr_prs))
    m_cls["pr_auc_gap"] = float(m_cls["train_pr_auc"] - m_cls["pr_auc"])
    return oof_reg, oof_cls, m_reg, m_cls


def select_best(fold_cache, y, w, name, task, grid):
    best_cfg, best_oof, best_m = None, None, None
    for cfg in grid:
        oof, m = eval_cv(fold_cache, y, w, name, task, cfg)
        if best_m is None:
            is_better = True
        elif task == "reg":
            is_better = m["rmse"] < best_m["rmse"]
        else:
            is_better = m["pr_auc"] > best_m["pr_auc"]
        if is_better:
            best_cfg, best_oof, best_m = cfg, oof, m
    return best_cfg, best_oof, best_m


def save_oof(name, df, splits, pred_reg, prob_cls):
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({
        "CNTSTUID": df["CNTSTUID"].to_numpy(),
        "fold": splits["fold"].to_numpy(),
        "y_true_reg": df["target_math"].to_numpy(),
        "y_pred_reg": pred_reg,
        "y_true_cls": df["below_l2_math"].to_numpy(),
        "y_prob_cls": np.clip(prob_cls, 0.0, 1.0),
        "W_FSTUWT": df["W_FSTUWT"].to_numpy(),
    })[OOF_COLS]
    path = PREDS_DIR / f"oof_{name}.csv"
    out.to_csv(path, index=False)
    return path


def check_pv_stability(df, fold_cache, schema, reg_name, reg_params, cls_name, cls_params):
    w = df[schema["weight_column"]].to_numpy()
    cutoff = schema["level2_cutoffs"]["math"]
    rows = []
    for pv_col in schema["plausible_values"]["math"]:
        y_reg = df[pv_col].to_numpy()
        y_cls = (y_reg < cutoff).astype("int8")
        _, m_reg = eval_cv(fold_cache, y_reg, w, reg_name, "reg", reg_params)
        _, m_cls = eval_cv(fold_cache, y_cls, w, cls_name, "cls", cls_params)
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


def check_domains(df, fold_cache, schema, reg_name, reg_params, cls_name, cls_params):
    w = df[schema["weight_column"]].to_numpy()
    targets = [
        ("Math", "target_math", "below_l2_math"),
        ("Reading", "target_read", "below_l2_read"),
        ("Science", "target_scie", "below_l2_scie"),
    ]
    rows = []
    for domain, reg_col, cls_col in targets:
        _, m_reg = eval_cv(fold_cache, df[reg_col].to_numpy(), w, reg_name, "reg", reg_params)
        _, m_cls = eval_cv(fold_cache, df[cls_col].to_numpy(), w, cls_name, "cls", cls_params)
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


def save_best_models(df, schema, reg_name, reg_params, cls_name, cls_params):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X = df[schema["all_features"]]
    w = df[schema["weight_column"]].to_numpy()
    y_reg = df["target_math"].to_numpy()
    y_cls = df["below_l2_math"].to_numpy()

    reg_pipe = Pipeline([
        ("prep", build_preprocessor(schema, scale_numeric=(reg_name == "ridge"))),
        ("model", build_model(reg_name, "reg", reg_params)),
    ])
    reg_pipe.fit(X, y_reg, model__sample_weight=norm_weights(w))

    cls_pipe = Pipeline([
        ("prep", build_preprocessor(schema, scale_numeric=(cls_name == "ridge"))),
        ("model", build_model(cls_name, "cls", cls_params)),
    ])
    cls_pipe.fit(X, y_cls, model__sample_weight=balanced_weights(y_cls, w))

    joblib.dump(reg_pipe, MODELS_DIR / "best_tabular_reg.joblib", compress=3)
    joblib.dump(cls_pipe, MODELS_DIR / "best_tabular_cls.joblib", compress=3)
    return reg_pipe, cls_pipe


def plot_summary(metrics_df, pv_df):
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
    for bar, val in zip(bars, rmses):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=navy)
    ax1.set_ylim(0, max(rmses) * 1.16)
    ax1.set_title("Weighted RMSE 5-Fold GroupKFold", fontsize=9.8, fontweight="bold", color=navy, pad=8)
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
    ax2.axhline(pv_df["rmse"].mean(), color=blue, linestyle="--", linewidth=1.2, label=f"Mean = {pv_df['rmse'].mean():.2f} +- {pv_df['rmse'].std():.2f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"PV{i}" for i in range(1, 11)], fontsize=8.2)
    ax2.set_ylim(pv_df["rmse"].min() - 3.0, pv_df["rmse"].max() + 3.0)
    ax2.set_title("Stabilitas Model Terbaik pada PV1-PV10", fontsize=9.8, fontweight="bold", color=navy, pad=8)
    ax2.set_ylabel("Weighted RMSE", fontsize=8.6, color="#1F2933")
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")
    for s in ["top", "right", "left"]:
        ax2.spines[s].set_visible(False)
    ax2.tick_params(axis="y", length=0, labelsize=8.2)

    fig.suptitle("Perbandingan Model Tabular dan Stabilitas PV1-PV10 (PISA 2022 Indonesia)", fontsize=11.0, fontweight="bold", color=navy, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "member2_tabular_results.png"
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def check_outputs(df, schema, metrics_df):
    for name in ["baseline", "ridge", "rf", "lgbm", "xgb"]:
        path = PREDS_DIR / f"oof_{name}.csv"
        sub = pd.read_csv(path)
        assert list(sub.columns) == OOF_COLS
        assert len(sub) == len(df)
        assert (sub["CNTSTUID"].to_numpy() == df["CNTSTUID"].to_numpy()).all()
        assert np.isfinite(sub[["y_true_reg", "y_pred_reg", "y_true_cls", "y_prob_cls", "W_FSTUWT"]].to_numpy()).all()
        assert ((sub["y_prob_cls"] >= 0.0) & (sub["y_prob_cls"] <= 1.0)).all()

    by_model = metrics_df.set_index("model")
    assert min(by_model.loc["lgbm", "rmse"], by_model.loc["xgb", "rmse"]) < by_model.loc["ridge", "rmse"]
    assert max(by_model.loc["lgbm", "pr_auc"], by_model.loc["xgb", "pr_auc"]) > by_model.loc["ridge", "pr_auc"]

    sample = df[schema["all_features"]].head(10)
    reg_pipe = joblib.load(MODELS_DIR / "best_tabular_reg.joblib")
    cls_pipe = joblib.load(MODELS_DIR / "best_tabular_cls.joblib")
    assert np.isfinite(reg_pipe.predict(sample)).all()
    probs = cls_pipe.predict_proba(sample)[:, 1]
    assert np.isfinite(probs).all() and ((probs >= 0.0) & (probs <= 1.0)).all()


def run_all(export_shared_models=True):
    df, splits, schema = load_data()
    y_reg = df["target_math"].to_numpy()
    y_cls = df["below_l2_math"].to_numpy()
    w = df[schema["weight_column"]].to_numpy()

    scaled_cache = build_fold_cache(df, splits, schema, scale_numeric=True)
    tree_cache = build_fold_cache(df, splits, schema, scale_numeric=False)

    records = []
    best_params = {}

    oof_b_reg, oof_b_cls, m_b_reg, m_b_cls = run_baseline(splits, y_reg, y_cls, w)
    save_oof("baseline", df, splits, oof_b_reg, oof_b_cls)
    records.append({"model": "baseline", "label": "Baseline\n(Mean/Maj)", **m_b_reg, **m_b_cls})

    model_list = [
        ("ridge", "Ridge /\nLogReg", scaled_cache),
        ("rf", "Random\nForest", tree_cache),
        ("lgbm", "LightGBM", tree_cache),
        ("xgb", "XGBoost", tree_cache),
    ]
    for name, label, cache in model_list:
        cfg_reg, oof_reg, m_reg = select_best(cache, y_reg, w, name, "reg", PARAM_GRIDS[name]["reg"])
        cfg_cls, oof_cls, m_cls = select_best(cache, y_cls, w, name, "cls", PARAM_GRIDS[name]["cls"])
        save_oof(name, df, splits, oof_reg, oof_cls)
        best_params[name] = {"reg": cfg_reg, "cls": cfg_cls}
        records.append({"model": name, "label": label, **m_reg, **m_cls})

    metrics_df = pd.DataFrame(records)
    gbdt_df = metrics_df[metrics_df["model"].isin(["lgbm", "xgb"])]
    best_reg = str(gbdt_df.sort_values("rmse").iloc[0]["model"])
    best_cls = str(gbdt_df.sort_values("pr_auc", ascending=False).iloc[0]["model"])

    if export_shared_models:
        save_best_models(df, schema, best_reg, best_params[best_reg]["reg"], best_cls, best_params[best_cls]["cls"])

    pv_df = check_pv_stability(df, tree_cache, schema, best_reg, best_params[best_reg]["reg"], best_cls, best_params[best_cls]["cls"])
    domain_df = check_domains(df, tree_cache, schema, best_reg, best_params[best_reg]["reg"], best_cls, best_params[best_cls]["cls"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.drop(columns=["label"]).to_csv(OUT_DIR / "tabular_metrics.csv", index=False)
    domain_df.to_csv(OUT_DIR / "cross_domain_metrics.csv", index=False)
    if export_shared_models:
        pv_df.to_csv(OUT_DIR / "pv_stability.csv", index=False)
    (OUT_DIR / "best_tabular_params.json").write_text(
        json.dumps({"best_reg_model": best_reg, "best_cls_model": best_cls, "tuned_params": best_params}, indent=2),
        encoding="utf-8",
    )

    fig_path = plot_summary(metrics_df, pv_df)
    check_outputs(df, schema, metrics_df)
    return {
        "metrics": metrics_df,
        "pv_stability": pv_df,
        "cross_domain": domain_df,
        "best_reg_model": best_reg,
        "best_cls_model": best_cls,
        "best_params": best_params,
        "figure": fig_path,
    }


if __name__ == "__main__":
    res = run_all()
    cols = ["model", "rmse", "train_rmse", "mae", "r2", "pr_auc", "train_pr_auc", "roc_auc", "macro_f1"]
    print(res["metrics"][cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nModel terbaik: reg={res['best_reg_model']}, cls={res['best_cls_model']}")
    print("\nRingkasan PV1-PV10:")
    print(res["pv_stability"].describe().loc[["mean", "std", "min", "max"]].to_string(float_format=lambda v: f"{v:.4f}"))
