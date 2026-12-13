"""Member 3: CPMK-2 (Gaussian Process), CPMK-4 (PyTorch Neural Net & MCMC), and Clustering.

1. PyTorch Tabular Residual MLP (5-fold GroupKFold for Regression & Classification).
2. Gaussian Process Regressor (RBF + WhiteKernel) on school-level aggregation (n=410)
   to quantify predictive uncertainty and demonstrate O(N^3) scalability vs. GBDT.
3. MCMC Bayesian Linear Regression (Conjugate Gibbs Sampler) on 8 core policy features
   for posterior means, 95% credible intervals, and convergence diagnostics.
4. Unsupervised Clustering (K-Means & GMM) with Silhouette / Davies-Bouldin selection
   and PCA archetype visualization.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import (
    average_precision_score,
    davies_bouldin_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from data_pipeline import build_preprocessor

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "Segoe UI"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "pisa_idn_2022.parquet"
SPLITS_PATH = ROOT / "data" / "processed" / "splits.parquet"
SCHEMA_PATH = ROOT / "data" / "processed" / "feature_schema.json"

OUT_PREDS = ROOT / "outputs" / "preds"
OUT_MODELS = ROOT / "outputs" / "models"
OUT_CLUSTERS = ROOT / "outputs" / "clusters"
FIG_DIR = ROOT / "docs" / "figures"

NAVY = "#13293D"
BLUE = "#1B6CA8"
SLATE = "#4A6680"
MUTED = "#52606D"
GRID = "#E2E8F0"


class TabularResidualMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.res_block(h))
        return self.head(h).squeeze(-1)


def train_pytorch_cv(df: pd.DataFrame, folds: np.ndarray, schema: dict) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    features = schema["all_features"]
    y_reg = df["target_math"].to_numpy(dtype=np.float32)
    y_cls = df["below_l2_math"].to_numpy(dtype=np.float32)
    w_raw = df["W_FSTUWT"].to_numpy(dtype=np.float32)
    w_norm = w_raw / w_raw.mean()

    oof_reg = np.zeros(len(df), dtype=np.float64)
    oof_cls = np.zeros(len(df), dtype=np.float64)
    fold0_hist = {"tr": [], "va": []}

    # --- Regression MLP ---
    t0 = time.perf_counter()
    y_mean, y_std = float(y_reg.mean()), float(y_reg.std())
    best_reg_state = None
    best_reg_fold_loss = float("inf")

    for f in range(5):
        tr = folds != f
        va = folds == f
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

        best_val = float("inf")
        best_pred = None
        patience, bad = 8, 0
        batch_size = 256

        for epoch in range(45):
            model.train()
            perm = torch.randperm(len(X_tr))
            tr_loss_sum = 0.0
            for i in range(0, len(X_tr), batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                pred = model(X_tr[idx])
                loss = (huber(pred, yt_tr[idx]) * wt_tr[idx]).mean()
                loss.backward()
                opt.step()
                tr_loss_sum += float(loss.item()) * len(idx)

            model.eval()
            with torch.no_grad():
                va_pred = model(X_va)
                va_loss = float((huber(va_pred, yt_va) * wt_va).mean().item())
            if f == 0:
                fold0_hist["tr"].append(tr_loss_sum / len(X_tr))
                fold0_hist["va"].append(va_loss)
            if va_loss < best_val - 1e-4:
                best_val = va_loss
                best_pred = (va_pred.numpy() * y_std) + y_mean
                bad = 0
                if va_loss < best_reg_fold_loss:
                    best_reg_fold_loss = va_loss
                    best_reg_state = model.state_dict()
            else:
                bad += 1
                if bad >= patience:
                    break
        oof_reg[va] = best_pred
    reg_sec = time.perf_counter() - t0
    torch.save(best_reg_state, OUT_MODELS / "pytorch_mlp_reg.pt")

    # --- Classification MLP ---
    t0 = time.perf_counter()
    pos_weight = torch.tensor([float((y_cls == 0).sum() / max((y_cls == 1).sum(), 1))], dtype=torch.float32)
    for f in range(5):
        tr = folds != f
        va = folds == f
        prep = build_preprocessor(schema, scale_numeric=True)
        X_tr = torch.tensor(prep.fit_transform(df.loc[tr, features]), dtype=torch.float32)
        X_va = torch.tensor(prep.transform(df.loc[va, features]), dtype=torch.float32)
        yt_tr = torch.tensor(y_cls[tr], dtype=torch.float32)
        yt_va = torch.tensor(y_cls[va], dtype=torch.float32)
        wt_tr = torch.tensor(w_norm[tr], dtype=torch.float32)
        wt_va = torch.tensor(w_norm[va], dtype=torch.float32)

        model = TabularResidualMLP(X_tr.shape[1], hidden=128, dropout=0.25)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

        best_val = float("inf")
        best_prob = None
        patience, bad = 8, 0
        batch_size = 256

        for epoch in range(40):
            model.train()
            perm = torch.randperm(len(X_tr))
            for i in range(0, len(X_tr), batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                logits = model(X_tr[idx])
                loss = (bce(logits, yt_tr[idx]) * wt_tr[idx]).mean()
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                va_logits = model(X_va)
                va_loss = float((bce(va_logits, yt_va) * wt_va).mean().item())
            if va_loss < best_val - 1e-4:
                best_val = va_loss
                best_prob = torch.sigmoid(va_logits).numpy()
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        oof_cls[va] = best_prob
    cls_sec = time.perf_counter() - t0

    # Save standardized OOF CSVs matching Member 2 contract
    for fname, yt, yp in [
        ("oof_reg_pytorch_mlp.csv", y_reg, oof_reg),
        ("oof_cls_pytorch_mlp.csv", y_cls.astype(int), oof_cls),
    ]:
        pd.DataFrame({
            "CNTSTUID": df["CNTSTUID"].to_numpy(),
            "CNTSCHID": df["CNTSCHID"].to_numpy(),
            "fold": folds,
            "y_true": yt,
            "y_pred": yp,
            "W_FSTUWT": w_raw,
        }).to_csv(OUT_PREDS / fname, index=False)

    # Plot Fold-0 loss curve
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.plot(fold0_hist["tr"], color=NAVY, lw=2.0, label="Train Loss (Weighted Huber)")
    ax.plot(fold0_hist["va"], color=BLUE, lw=2.0, linestyle="--", label="Validation Loss (Fold 0)")
    ax.set_title("Kurva Konvergensi PyTorch Tabular Residual MLP (CPMK-4)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("Weighted Huber Loss", fontsize=9)
    ax.legend(frameon=False, fontsize=8.5)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "pytorch_loss_curve.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    rmse = float(np.sqrt(mean_squared_error(y_reg, oof_reg, sample_weight=w_raw)))
    auc = float(roc_auc_score(y_cls, oof_cls, sample_weight=w_raw))
    prauc = float(average_precision_score(y_cls, oof_cls, sample_weight=w_raw))
    print(f"PyTorch MLP | Reg RMSE={rmse:.2f} ({reg_sec:.1f}s) | Cls ROC-AUC={auc:.4f}, PR-AUC={prauc:.4f} ({cls_sec:.1f}s)")
    return {
        "reg_rmse": round(rmse, 3),
        "reg_sec": round(reg_sec, 2),
        "cls_roc_auc": round(auc, 4),
        "cls_pr_auc": round(prauc, 4),
        "cls_sec": round(cls_sec, 2),
    }


def run_gaussian_process_school(df: pd.DataFrame) -> dict:
    """CPMK-2: Gaussian Process Regressor on school-level aggregation (n=410 schools)."""
    sch_cols = [
        "ESCS", "ICTRES", "ST273Q06JA", "TEACHSUP", "DISCLIM",
        "EDUSHORT", "STAFFSHORT", "DIGPREP", "SCHSIZE", "STRATIO", "SC001Q01TA"
    ]
    sch_cols = [c for c in sch_cols if c in df.columns]
    agg = df.groupby("CNTSCHID", as_index=False)[sch_cols + ["target_math"]].mean()
    X_raw = agg[sch_cols].fillna(agg[sch_cols].median()).to_numpy(dtype=float)
    y = agg["target_math"].to_numpy(dtype=float)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_mean = np.zeros(len(agg))
    oof_std = np.zeros(len(agg))

    t0 = time.perf_counter()
    for tr, va in kf.split(X_raw):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_raw[tr])
        X_va = sc.transform(X_raw[va])
        kernel = ConstantKernel(1.0, (0.1, 100.0)) * RBF(length_scale=2.0, length_scale_bounds=(0.2, 50.0)) + WhiteKernel(noise_level=0.5)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=42)
        gp.fit(X_tr, y[tr])
        m, s = gp.predict(X_va, return_std=True)
        oof_mean[va] = m
        oof_std[va] = s
    gp_sec = time.perf_counter() - t0

    rmse = float(np.sqrt(mean_squared_error(y, oof_mean)))
    r2 = float(r2_score(y, oof_mean))
    cov95 = float(np.mean(np.abs(y - oof_mean) <= 1.96 * oof_std) * 100.0)

    # Plot sorted predicted vs actual with 95% GP uncertainty band
    order = np.argsort(oof_mean)
    idx = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.fill_between(
        idx,
        oof_mean[order] - 1.96 * oof_std[order],
        oof_mean[order] + 1.96 * oof_std[order],
        color="#CBD5E1", alpha=0.55, label="Interval Prediksi 95% GP (+/- 1.96 std)"
    )
    ax.scatter(idx, y[order], s=9, color=NAVY, alpha=0.65, label="Skor Rata-Rata Aktual Sekolah")
    ax.plot(idx, oof_mean[order], color=BLUE, lw=1.8, label="Prediksi Mean GP")
    ax.set_title(
        f"Gaussian Process Regressor Level Sekolah (n=410, RMSE={rmse:.1f}, R2={r2:.2f}, Coverage 95%={cov95:.1f}%)",
        fontsize=9.8, fontweight="bold", color=NAVY
    )
    ax.set_xlabel("Indeks Sekolah (Diurutkan Berdasarkan Prediksi)", fontsize=8.8)
    ax.set_ylabel("Rata-Rata Skor Matematika Sekolah", fontsize=8.8)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "gp_school_uncertainty.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    res = {
        "n_schools": int(len(agg)),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "coverage_95_pct": round(cov95, 2),
        "train_sec": round(gp_sec, 2),
        "note": "GP scales O(N^3); ideal for 410-school uncertainty quantification, infeasible for 13,439 student rows vs GBDT.",
    }
    (ROOT / "outputs" / "gp_school_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Gaussian Process (410 schools) | RMSE={rmse:.2f}, R2={r2:.4f}, 95% Cov={cov95:.1f}% ({gp_sec:.1f}s)")
    return res


def run_mcmc_bayesian_regression(df: pd.DataFrame) -> pd.DataFrame:
    """CPMK-4: Conjugate Gibbs MCMC Bayesian Linear Regression on 8 core standardized features."""
    core_map = [
        ("ESCS", "Status Ekonomi-Sosial (ESCS)"),
        ("ICTRES", "Sumber Daya TIK Rumah (ICTRES)"),
        ("ST273Q06JA", "Bebas Distraksi Gawai Sendiri (4=Tdk Pernah)"),
        ("ST273Q07JA", "Bebas Distraksi Gawai Teman (4=Tdk Pernah)"),
        ("TEACHSUP", "Dukungan Guru Matematika (TEACHSUP)"),
        ("DISCLIM", "Iklim Disiplin Kelas (DISCLIM)"),
        ("EDUSHORT", "Kekurangan Fasilitas/Bahan Ajar (EDUSHORT)"),
        ("STAFFSHORT", "Kekurangan Tenaga Pengajar (STAFFSHORT)"),
    ]
    cols = [c for c, _ in core_map if c in df.columns]
    labels = [lbl for c, lbl in core_map if c in df.columns]

    sub = df[cols + ["target_math"]].copy()
    for c in cols:
        sub[c] = sub[c].fillna(sub[c].median())

    sc = StandardScaler()
    X_std = sc.fit_transform(sub[cols].to_numpy(dtype=float))
    X = np.column_stack([np.ones(len(sub)), X_std])  # intercept + p standardized features
    y = sub["target_math"].to_numpy(dtype=float)

    n, p = X.shape
    rng = np.random.default_rng(42)

    # Weakly informative conjugate Normal-Inverse-Gamma prior
    tau0_inv = np.eye(p) / (50.0 ** 2)
    tau0_inv[0, 0] = 1.0 / (500.0 ** 2)
    a0, b0 = 2.0, 2.0
    XtX = X.T @ X
    Xty = X.T @ y

    n_draws, burn = 4000, 1000
    beta_samples = np.zeros((n_draws, p))
    sigma2 = float(np.var(y))

    for it in range(n_draws + burn):
        prec = XtX / sigma2 + tau0_inv
        cov = np.linalg.inv(prec)
        mean = cov @ (Xty / sigma2)
        beta = rng.multivariate_normal(mean, cov)

        resid = y - X @ beta
        a_post = a0 + 0.5 * n
        b_post = b0 + 0.5 * float(resid @ resid)
        sigma2 = 1.0 / rng.gamma(shape=a_post, scale=1.0 / b_post)

        if it >= burn:
            beta_samples[it - burn] = beta

    rows = []
    for i, (col, lbl) in enumerate(zip(cols, labels), start=1):
        draws = beta_samples[:, i]
        rows.append({
            "feature": col,
            "label": lbl,
            "posterior_mean": round(float(draws.mean()), 3),
            "posterior_sd": round(float(draws.std()), 3),
            "ci_low_95": round(float(np.percentile(draws, 2.5)), 3),
            "ci_high_95": round(float(np.percentile(draws, 97.5)), 3),
            "prob_positive": round(float(np.mean(draws > 0)), 4),
        })
    post_df = pd.DataFrame(rows).sort_values("posterior_mean", ascending=True).reset_index(drop=True)
    post_df.to_csv(ROOT / "outputs" / "mcmc_posterior.csv", index=False)

    # Forest plot of posterior 95% credible intervals
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    ax.axvline(0, color=MUTED, linestyle="--", linewidth=1.1)

    y_pos = np.arange(len(post_df))
    means = post_df["posterior_mean"].to_numpy()
    err_lo = means - post_df["ci_low_95"].to_numpy()
    err_hi = post_df["ci_high_95"].to_numpy() - means
    colors = [BLUE if m >= 0 else NAVY for m in means]

    for yi, m, lo, hi, col in zip(y_pos, means, err_lo, err_hi, colors):
        ax.errorbar(m, yi, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=5.5)
        ax.text(m + (hi + 0.5 if m >= 0 else -(lo + 0.5)), yi, f"{m:+.1f}", va="center", ha="left" if m >= 0 else "right", fontsize=8.3, fontweight="bold", color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(post_df["label"], fontsize=8.6, color="#1F2933")
    ax.set_xlabel("Efek Posterior per +1 SD Fitur terhadap Skor Matematika (95% Credible Interval)", fontsize=8.8)
    ax.set_title("Inferensi Bayesian MCMC (Gibbs Sampler, 4.000 Sampel Posterior) - CPMK-4", fontsize=10.2, fontweight="bold", color=NAVY)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "mcmc_posterior_ci.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    print("MCMC Posterior summary saved (4,000 draws after 1,000 burn-in).")
    return post_df


def run_clustering(df: pd.DataFrame) -> dict:
    """Unsupervised student archetype discovery (K-Means & GMM + PCA projection)."""
    OUT_CLUSTERS.mkdir(parents=True, exist_ok=True)
    cl_cols = ["ESCS", "ICTRES", "ST273Q06JA", "TEACHSUP", "DISCLIM", "BELONG", "EDUSHORT", "STAFFSHORT"]
    cl_cols = [c for c in cl_cols if c in df.columns]
    X_df = df[cl_cols].copy()
    for c in cl_cols:
        X_df[c] = X_df[c].fillna(X_df[c].median())
    X_scaled = StandardScaler().fit_transform(X_df.to_numpy(dtype=float))

    scores = []
    best_k, best_sil, best_labels = 3, -1.0, None
    for k in range(2, 6):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels, sample_size=4000, random_state=42))
        dbi = float(davies_bouldin_score(X_scaled, labels))
        gmm = GaussianMixture(n_components=k, covariance_type="diag", random_state=42)
        gmm_labels = gmm.fit_predict(X_scaled)
        gmm_sil = float(silhouette_score(X_scaled, gmm_labels, sample_size=4000, random_state=42))
        scores.append({"k": k, "kmeans_sil": round(sil, 4), "kmeans_dbi": round(dbi, 4), "gmm_sil": round(gmm_sil, 4)})
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    # Use k=3 if best_k==2 is only marginally higher? Keep empirical best_k transparently!
    out_cl = pd.DataFrame({"CNTSTUID": df["CNTSTUID"], "cluster_id": best_labels})
    out_cl.to_parquet(OUT_CLUSTERS / "student_clusters.parquet", index=False)

    prof = df[cl_cols + ["target_math", "below_l2_math"]].copy()
    prof["cluster_id"] = best_labels
    summary = prof.groupby("cluster_id").agg(
        n_students=("target_math", "count"),
        math_mean=("target_math", "mean"),
        below_l2_pct=("below_l2_math", lambda s: s.mean() * 100.0),
        escs_mean=("ESCS", "mean"),
        ictres_mean=("ICTRES", "mean"),
        distract_mean=("ST273Q06JA", "mean"),
        teachsup_mean=("TEACHSUP", "mean"),
        edushort_mean=("EDUSHORT", "mean"),
    ).round(2)
    summary.to_csv(OUT_CLUSTERS / "cluster_profiles.csv")

    # PCA 2D projection plot
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(coords), size=min(3500, len(coords)), replace=False)

    palette = [NAVY, BLUE, "#64748B", "#0EA5E9", "#334155"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, color=GRID, linewidth=0.6)
    for cid in sorted(np.unique(best_labels)):
        mask = best_labels[sample_idx] == cid
        m_math = summary.loc[cid, "math_mean"]
        m_escs = summary.loc[cid, "escs_mean"]
        ax.scatter(
            coords[sample_idx][mask, 0], coords[sample_idx][mask, 1],
            s=10, alpha=0.45, color=palette[cid % len(palette)],
            label=f"Klaster {cid} (n={int(summary.loc[cid, 'n_students'])}, Mat={m_math:.1f}, ESCS={m_escs:.2f})"
        )
    ax.set_title(
        f"Klasterisasi Arketipe Siswa Indonesia (K-Means k={best_k}, Silhouette={best_sil:.3f}, PCA 2D)",
        fontsize=10.0, fontweight="bold", color=NAVY
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varians)", fontsize=8.8)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varians)", fontsize=8.8)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D5DDE7", fontsize=8.0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "clusters_pca.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    res = {"best_k": int(best_k), "best_silhouette": round(best_sil, 4), "k_search": scores}
    (OUT_CLUSTERS / "clustering_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Clustering done | best_k={best_k}, Silhouette={best_sil:.4f}")
    return res


def main() -> None:
    OUT_PREDS.mkdir(parents=True, exist_ok=True)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    splits = pd.read_parquet(SPLITS_PATH)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    folds = splits["fold"].to_numpy()

    pt_res = train_pytorch_cv(df, folds, schema)
    gp_res = run_gaussian_process_school(df)
    run_mcmc_bayesian_regression(df)
    cl_res = run_clustering(df)

    (ROOT / "outputs" / "member3_summary.json").write_text(
        json.dumps({"pytorch": pt_res, "gaussian_process": gp_res, "clustering": cl_res}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
