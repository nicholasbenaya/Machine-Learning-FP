"""Member 4: Unified Model Comparison (CPMK 1-4), Bootstrap 95% CI, Slice Analysis, and TreeSHAP."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "Segoe UI"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "pisa_idn_2022.parquet"
SCHEMA_PATH = ROOT / "data" / "processed" / "feature_schema.json"
PREDS_DIR = ROOT / "outputs" / "preds"
MODELS_DIR = ROOT / "outputs" / "models"
FIG_DIR = ROOT / "docs" / "figures"

NAVY = "#13293D"
BLUE = "#1B6CA8"
SLATE = "#4A6680"
MUTED = "#52606D"
GRID = "#E2E8F0"

CPMK_LABELS = {
    "dummy_mean": "Baseline (Weighted Mean)",
    "dummy_majority": "Baseline (Majority Class)",
    "ridge": "CPMK-1: Ridge Regression",
    "gaussian_nb": "CPMK-1: Gaussian Naive Bayes",
    "logistic_regression": "CPMK-1: Logistic Regression",
    "decision_tree": "CPMK-3: Decision Tree",
    "random_forest": "CPMK-3: Random Forest",
    "lightgbm_default": "CPMK-3: LightGBM (Default)",
    "lightgbm_bayesopt": "CPMK-2+3: LightGBM (BayesOpt)",
    "xgboost_default": "CPMK-3: XGBoost (Default)",
    "xgboost_bayesopt": "CPMK-2+3: XGBoost (BayesOpt)",
    "pytorch_mlp": "CPMK-4: PyTorch Residual MLP",
}


def bootstrap_ci(y_true, y_pred, w, metric_fn, n_boot=300, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(metric_fn(y_true[idx], y_pred[idx], w[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def w_rmse(yt, yp, w):
    return float(np.sqrt(mean_squared_error(yt, yp, sample_weight=w)))


def w_mae(yt, yp, w):
    return float(mean_absolute_error(yt, yp, sample_weight=w))


def w_r2(yt, yp, w):
    return float(r2_score(yt, yp, sample_weight=w))


def evaluate_all_models() -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    tab_meta = json.loads((ROOT / "outputs" / "tabular_run_meta.json").read_text(encoding="utf-8"))
    m3_meta = json.loads((ROOT / "outputs" / "member3_summary.json").read_text(encoding="utf-8"))

    # --- REGRESSION ---
    reg_rows = []
    for f in sorted(PREDS_DIR.glob("oof_reg_*.csv")):
        name = f.stem.replace("oof_reg_", "")
        d = pd.read_csv(f)
        yt, yp, w = d["y_true"].to_numpy(), d["y_pred"].to_numpy(), d["W_FSTUWT"].to_numpy()
        rmse = w_rmse(yt, yp, w)
        mae = w_mae(yt, yp, w)
        r2 = w_r2(yt, yp, w)
        lo, hi = bootstrap_ci(yt, yp, w, w_rmse, n_boot=200)
        sec = tab_meta["regression"].get(name, {}).get("train_sec", m3_meta["pytorch"]["reg_sec"] if name == "pytorch_mlp" else np.nan)
        reg_rows.append({
            "model": name,
            "cpmk_label": CPMK_LABELS.get(name, name),
            "weighted_rmse": round(rmse, 2),
            "rmse_ci95_low": round(lo, 2),
            "rmse_ci95_high": round(hi, 2),
            "weighted_mae": round(mae, 2),
            "weighted_r2": round(r2, 4),
            "train_sec": sec,
        })
    reg_df = pd.DataFrame(reg_rows).sort_values("weighted_rmse", ascending=True).reset_index(drop=True)
    reg_df.to_csv(ROOT / "outputs" / "eval_regression_summary.csv", index=False)

    # --- CLASSIFICATION ---
    cls_rows = []
    for f in sorted(PREDS_DIR.glob("oof_cls_*.csv")):
        name = f.stem.replace("oof_cls_", "")
        d = pd.read_csv(f)
        yt, yp, w = d["y_true"].to_numpy(dtype=int), d["y_pred"].to_numpy(dtype=float), d["W_FSTUWT"].to_numpy()
        roc = float(roc_auc_score(yt, yp, sample_weight=w))
        pr = float(average_precision_score(yt, yp, sample_weight=w))

        # Threshold tuning for balanced Macro-F1 (except dummy)
        best_thr, best_f1 = 0.5, -1.0
        if name == "dummy_majority":
            y_hat = np.ones_like(yt)
            best_f1 = float(f1_score(yt, y_hat, average="macro", sample_weight=w))
        else:
            for thr in np.linspace(0.25, 0.85, 25):
                f1_val = float(f1_score(yt, (yp >= thr).astype(int), average="macro", sample_weight=w))
                if f1_val > best_f1:
                    best_f1 = f1_val
                    best_thr = float(thr)
            y_hat = (yp >= best_thr).astype(int)

        acc = float(accuracy_score(yt, y_hat, sample_weight=w))
        rec_at_risk = float(recall_score(yt, y_hat, pos_label=1, sample_weight=w))
        rec_prof = float(recall_score(yt, y_hat, pos_label=0, sample_weight=w))
        sec = tab_meta["classification"].get(name, {}).get("train_sec", m3_meta["pytorch"]["cls_sec"] if name == "pytorch_mlp" else np.nan)
        cls_rows.append({
            "model": name,
            "cpmk_label": CPMK_LABELS.get(name, name),
            "roc_auc": round(roc, 4),
            "pr_auc": round(pr, 4),
            "macro_f1": round(best_f1, 4),
            "best_thr": round(best_thr, 2),
            "weighted_acc": round(acc, 4),
            "recall_below_l2": round(rec_at_risk, 4),
            "recall_proficient": round(rec_prof, 4),
            "train_sec": sec,
        })
    cls_df = pd.DataFrame(cls_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    cls_df.to_csv(ROOT / "outputs" / "eval_classification_summary.csv", index=False)

    best_reg = str(reg_df.loc[reg_df["model"] != "dummy_mean", "model"].iloc[0])
    best_cls = str(cls_df.loc[cls_df["model"] != "dummy_majority", "model"].iloc[0])
    print("\n=== EMPIRICAL REGRESSION RANKING ===")
    print(reg_df[["cpmk_label", "weighted_rmse", "weighted_r2", "train_sec"]].to_string(index=False))
    print("\n=== EMPIRICAL CLASSIFICATION RANKING ===")
    print(cls_df[["cpmk_label", "roc_auc", "pr_auc", "macro_f1", "train_sec"]].to_string(index=False))

    # Plot side-by-side Model Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    r_plot = reg_df.sort_values("weighted_rmse", ascending=False)
    y1 = np.arange(len(r_plot))
    cols1 = [BLUE if m == best_reg else (NAVY if "dummy" not in m else "#94A3B8") for m in r_plot["model"]]
    ax1.barh(y1, r_plot["weighted_rmse"], color=cols1, height=0.62, zorder=3)
    ax1.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    for yi, v in zip(y1, r_plot["weighted_rmse"]):
        ax1.text(v + 0.6, yi, f"{v:.2f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color=NAVY)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(r_plot["cpmk_label"], fontsize=8.3)
    ax1.set_xlim(0, r_plot["weighted_rmse"].max() * 1.15)
    ax1.set_xlabel("Weighted RMSE (Lebih Rendah = Lebih Baik)", fontsize=8.6)
    ax1.set_title("Perbandingan Model Regresi (Skor Matematika)", fontsize=10.0, fontweight="bold", color=NAVY)
    for s in ["top", "right"]:
        ax1.spines[s].set_visible(False)

    c_plot = cls_df.sort_values("roc_auc", ascending=True)
    y2 = np.arange(len(c_plot))
    cols2 = [BLUE if m == best_cls else (NAVY if "dummy" not in m else "#94A3B8") for m in c_plot["model"]]
    ax2.barh(y2, c_plot["roc_auc"], color=cols2, height=0.62, zorder=3)
    ax2.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    for yi, v in zip(y2, c_plot["roc_auc"]):
        ax2.text(v + 0.008, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(c_plot["cpmk_label"], fontsize=8.3)
    ax2.set_xlim(0.4, min(1.0, c_plot["roc_auc"].max() * 1.12))
    ax2.set_xlabel("Weighted ROC-AUC (Lebih Tinggi = Lebih Baik)", fontsize=8.6)
    ax2.set_title("Perbandingan Model Klasifikasi (Risiko < Level 2)", fontsize=10.0, fontweight="bold", color=NAVY)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)

    fig.suptitle("Evaluasi Pembanding Lintas CPMK 1-4 (5-Fold GroupKFold Berbasis Sekolah)", fontsize=11.2, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    return reg_df, cls_df, best_reg, best_cls


def run_slice_and_confusion(df: pd.DataFrame, best_reg: str, best_cls: str, cls_df: pd.DataFrame) -> None:
    d_reg = pd.read_csv(PREDS_DIR / f"oof_reg_{best_reg}.csv")
    d_cls = pd.read_csv(PREDS_DIR / f"oof_cls_{best_cls}.csv")

    merged = df[["CNTSTUID", "slice_urban_rural", "SCHLTYPE", "ESCS"]].copy()
    merged["y_true_reg"] = d_reg["y_true"]
    merged["y_pred_reg"] = d_reg["y_pred"]
    merged["W_FSTUWT"] = d_reg["W_FSTUWT"]
    merged["escs_quartile"] = pd.qcut(merged["ESCS"].fillna(merged["ESCS"].median()), 4, labels=["Q1_Low", "Q2", "Q3", "Q4_High"]).astype(str)
    merged["school_sector"] = merged["SCHLTYPE"].map({"3": "Public", "1": "Private_Indep", "2": "Private_GovDep"}).fillna("Unknown")

    slice_rows = []
    for dim, col in [("Lokasi", "slice_urban_rural"), ("Sektor Sekolah", "school_sector"), ("Kuartil ESCS", "escs_quartile")]:
        for val, g in merged.groupby(col):
            if len(g) < 50:
                continue
            rmse = w_rmse(g["y_true_reg"].to_numpy(), g["y_pred_reg"].to_numpy(), g["W_FSTUWT"].to_numpy())
            mae = w_mae(g["y_true_reg"].to_numpy(), g["y_pred_reg"].to_numpy(), g["W_FSTUWT"].to_numpy())
            bias = float(np.average(g["y_pred_reg"] - g["y_true_reg"], weights=g["W_FSTUWT"]))
            slice_rows.append({
                "dimension": dim,
                "slice": str(val),
                "n_students": int(len(g)),
                "weighted_rmse": round(rmse, 2),
                "weighted_mae": round(mae, 2),
                "mean_bias": round(bias, 2),
            })
    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(ROOT / "outputs" / "slice_error_analysis.csv", index=False)

    # Confusion matrix + Slice error figure
    best_thr = float(cls_df.loc[cls_df["model"] == best_cls, "best_thr"].iloc[0])
    yt_c = d_cls["y_true"].to_numpy(dtype=int)
    yh_c = (d_cls["y_pred"].to_numpy(dtype=float) >= best_thr).astype(int)
    cm = confusion_matrix(yt_c, yh_c)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pred: >= Level 2", "Pred: < Level 2 (Risiko)"], fontsize=8.6)
    ax1.set_yticklabels(["Aktual: >= Level 2", "Aktual: < Level 2 (Risiko)"], fontsize=8.6)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = val / cm[i].sum() * 100.0
            col = "#FFFFFF" if val > cm.max() * 0.5 else NAVY
            ax1.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center", color=col, fontsize=9.5, fontweight="bold")
    ax1.set_title(f"Confusion Matrix ({CPMK_LABELS.get(best_cls, best_cls)}, thr={best_thr:.2f})", fontsize=9.6, fontweight="bold", color=NAVY)

    s_plot = slice_df[slice_df["dimension"].isin(["Lokasi", "Kuartil ESCS"])].copy()
    labels = [f"{r['dimension']}: {r['slice']}" for _, r in s_plot.iterrows()]
    y_pos = np.arange(len(s_plot))
    ax2.barh(y_pos, s_plot["weighted_rmse"], color=NAVY, height=0.58, zorder=3)
    ax2.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    for yi, v in zip(y_pos, s_plot["weighted_rmse"]):
        ax2.text(v + 0.6, yi, f"{v:.1f}", va="center", ha="left", fontsize=8.3, fontweight="bold", color=NAVY)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlim(0, s_plot["weighted_rmse"].max() * 1.18)
    ax2.set_xlabel("Weighted RMSE (Poin PISA)", fontsize=8.6)
    ax2.set_title(f"Slice Error Analysis ({CPMK_LABELS.get(best_reg, best_reg)})", fontsize=9.6, fontweight="bold", color=NAVY)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "slice_and_confusion.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def run_shap_analysis(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    pipe = joblib.load(MODELS_DIR / "best_tabular_reg.joblib")
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    features = schema["all_features"]

    # Sample 2,000 students deterministically for fast, crisp TreeSHAP
    sample_df = df.sample(n=min(2000, len(df)), random_state=42)
    X_trans = prep.transform(sample_df[features])
    feat_names = list(prep.get_feature_names_out())
    clean_names = [n.replace("num_ord__", "").replace("nom__", "") for n in feat_names]

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_trans)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp_df = pd.DataFrame({"feature": clean_names, "mean_abs_shap": np.round(mean_abs, 3)})
    imp_df = imp_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df.to_csv(ROOT / "outputs" / "shap_importance.csv", index=False)

    # Top 12 SHAP bar plot
    top12 = imp_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    y_pos = np.arange(len(top12))
    cols = [BLUE if i >= len(top12) - 3 else NAVY for i in range(len(top12))]
    ax.barh(y_pos, top12["mean_abs_shap"], color=cols, height=0.62, zorder=3)
    for yi, v in zip(y_pos, top12["mean_abs_shap"]):
        ax.text(v + 0.25, yi, f"{v:.2f}", va="center", ha="left", fontsize=8.3, fontweight="bold", color=NAVY)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top12["feature"], fontsize=8.7)
    ax.set_xlim(0, top12["mean_abs_shap"].max() * 1.16)
    ax.set_xlabel("Rata-Rata |SHAP Value| (Dampak dalam Poin PISA Matematika)", fontsize=8.8)
    ax.set_title("12 Fitur Paling Berpengaruh pada Skor Matematika PISA 2022 (TreeSHAP)", fontsize=10.2, fontweight="bold", color=NAVY)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "shap_summary.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    print("SHAP Top 5 features:", imp_df.head(5).to_dict(orient="records"))
    return imp_df


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    reg_df, cls_df, best_reg, best_cls = evaluate_all_models()
    run_slice_and_confusion(df, best_reg, best_cls, cls_df)
    run_shap_analysis(df, schema)
    print(f"Unified evaluation complete | Empirical Winners: Reg={best_reg}, Cls={best_cls}")


if __name__ == "__main__":
    main()
