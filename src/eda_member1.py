"""Member 1: Exploratory Data Analysis (EDA) on Processed PISA 2022 Indonesia Microdata."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "pisa_idn_2022.parquet"
FIG_DIR = ROOT / "docs" / "figures"

plt.rcParams["font.family"] = "Segoe UI"
NAVY = "#13293D"
BLUE = "#1B6CA8"
SLATE = "#4A6680"
MUTED = "#52606D"
GRID = "#E2E8F0"


def weighted_mean(vals: pd.Series, weights: pd.Series) -> float:
    mask = vals.notna() & weights.notna()
    return float(np.average(vals[mask], weights=weights[mask]))


def plot_score_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), dpi=220, sharey=True)
    fig.patch.set_facecolor("#FFFFFF")

    specs = [
        ("target_math", "below_l2_math", 420.07, "Matematika", NAVY),
        ("target_read", "below_l2_read", 407.47, "Membaca", BLUE),
        ("target_scie", "below_l2_scie", 409.54, "Sains", SLATE),
    ]
    w = df["W_FSTUWT"]

    for ax, (col, l2_col, cutoff, title, color) in zip(axes, specs):
        ax.set_facecolor("#FFFFFF")
        ax.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.hist(df[col], bins=28, weights=w / w.sum() * 100.0, color=color, alpha=0.82, edgecolor="#FFFFFF", linewidth=0.5, zorder=3)
        ax.axvline(cutoff, color="#1F2933", linestyle="--", linewidth=1.2, zorder=4)

        w_mean = weighted_mean(df[col], w)
        pct_below = weighted_mean(df[l2_col], w) * 100.0
        ax.set_title(f"{title} (Rata-rata: {w_mean:.1f})", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
        ax.text(
            cutoff + 8, ax.get_ylim()[1] * 0.80,
            f"Level 2 ({cutoff:.0f})\n{pct_below:.1f}% di bawah",
            fontsize=8.2, color="#1F2933", fontweight="semibold", va="top",
        )
        ax.set_xlabel("Skor PISA (PV1)", fontsize=8.8, color="#1F2933")
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=8.3, colors=MUTED)
        ax.tick_params(axis="x", labelsize=8.3, colors="#1F2933")

    axes[0].set_ylabel("Proporsi Siswa Berbobot (%)", fontsize=8.8, color="#1F2933")
    fig.suptitle("Distribusi Skor OECD PISA 2022 Indonesia (n = 13.439 Siswa, 410 Sekolah)", fontsize=11.5, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "eda_pisa2022_distributions.png"
    fig.savefig(out, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved:", out)


def plot_key_gaps(df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: Math score by In-Class Digital Distraction (ST273Q06JA)
    # PISA 2022 coding: 1=Every lesson, 2=Most lessons, 3=Some lessons, 4=Never or almost never
    dist_map = {
        1.0: "Setiap\npelajaran",
        2.0: "Sebagian besar\npelajaran",
        3.0: "Beberapa\npelajaran",
        4.0: "Tidak pernah /\nhampir tidak",
    }
    sub1 = df[df["ST273Q06JA"].isin(dist_map.keys())].copy()
    order1 = [1.0, 2.0, 3.0, 4.0]
    vals1 = [weighted_mean(sub1.loc[sub1["ST273Q06JA"] == k, "target_math"], sub1.loc[sub1["ST273Q06JA"] == k, "W_FSTUWT"]) for k in order1]
    labels1 = [dist_map[k] for k in order1]

    ax1.set_facecolor("#FFFFFF")
    ax1.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax1.set_axisbelow(True)
    bars1 = ax1.bar(labels1, vals1, color=[NAVY, SLATE, SLATE, BLUE], width=0.58, zorder=3)
    for b, v in zip(bars1, vals1):
        ax1.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 440)
    ax1.set_title("Skor Matematika vs. Distraksi Gawai di Kelas", fontsize=10.2, fontweight="bold", color=NAVY, pad=8)
    ax1.set_ylabel("Rata-rata Skor Matematika (Berbobot)", fontsize=8.8, color="#1F2933")
    for s in ["top", "right", "left"]:
        ax1.spines[s].set_visible(False)
    ax1.tick_params(axis="y", length=0, labelsize=8.3, colors=MUTED)
    ax1.tick_params(axis="x", length=0, labelsize=8.3, colors="#1F2933")

    # Right: Math score by ESCS quartiles
    sub2 = df[df["ESCS"].notna()].copy()
    sub2["escs_q"] = pd.qcut(sub2["ESCS"], 4, labels=["Q1\n(Terendah)", "Q2", "Q3", "Q4\n(Tertinggi)"])
    order2 = ["Q1\n(Terendah)", "Q2", "Q3", "Q4\n(Tertinggi)"]
    vals2 = [weighted_mean(sub2.loc[sub2["escs_q"] == q, "target_math"], sub2.loc[sub2["escs_q"] == q, "W_FSTUWT"]) for q in order2]

    ax2.set_facecolor("#FFFFFF")
    ax2.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)
    bars2 = ax2.bar(order2, vals2, color=[SLATE, SLATE, BLUE, NAVY], width=0.58, zorder=3)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 440)
    ax2.set_title("Skor Matematika Menurut Kuintil/Kuartil Ekonomi (ESCS)", fontsize=10.2, fontweight="bold", color=NAVY, pad=8)
    for s in ["top", "right", "left"]:
        ax2.spines[s].set_visible(False)
    ax2.tick_params(axis="y", length=0, labelsize=8.3, colors=MUTED)
    ax2.tick_params(axis="x", length=0, labelsize=8.3, colors="#1F2933")

    fig.suptitle("Temuan Awal EDA: Distraksi Digital & Latar Ekonomi pada PISA 2022 Indonesia", fontsize=11.2, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "eda_pisa2022_key_gaps.png"
    fig.savefig(out, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    print("Saved:", out)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED)
    plot_score_distributions(df)
    plot_key_gaps(df)


if __name__ == "__main__":
    main()
