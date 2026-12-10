# Paradoks Modernisasi Pendidikan Indonesia (Machine Learning Final Project)

**Repositori:** [nicholasbenaya/Machine-Learning-FP](https://github.com/nicholasbenaya/Machine-Learning-FP)  
**Status Dokumen:** Laporan Progres Implementasi (per Kamis, 10 Desember 2026)  
**Jadwal:** Presentasi Proposal (Senin, 7 Desember 2026, Selesai) | Presentasi & Demonstrasi Final (Senin, 14 Desember 2026)

## Anggota Kelompok

| No | Nama | NRP |
| :-: | :--- | :--- |
| 1 | Nicholas Benaya | 5024241050 |
| 2 | Ilan Hawwari Prasojo | 5024241039 |
| 3 | Nayaka Shafarrel Razaan Nalaprassya | 5024241057 |
| 4 | Umar Abdurrahman | 5024241010 |

## Ringkasan Proyek

Proyek ini memodelkan mikrodata resmi **OECD PISA 2022 Indonesia** (`13.439` siswa di `410` sekolah, `56` fitur terkurasi pasca-gabung Kuesioner Siswa + Kepala Sekolah) untuk menjawab paradoks stagnasi skor PISA selama 25 tahun (2000-2025) di tengah meluasnya akses sekolah (~90%) dan perangkat digital.

Pemodelan dirumuskan dalam tiga tahap Machine Learning yang saling terhubung pada dataset yang sama:
1. **Regresi:** Memprediksi skor kognitif kontinu siswa (Matematika, Membaca, Sains) dari fitur akses TIK/distraksi digital, latar sosial-ekonomi (`ESCS`), dukungan guru, dan fasilitas sekolah.
2. **Klasifikasi (Deteksi Dini Risiko):** Menandai siswa yang berada di bawah batas kompetensi dasar **Level 2 OECD** (`420.07` Matematika, `407.47` Membaca, `409.54` Sains).
3. **Explainability, Klasterisasi & Simulasi "What-If":** Membedah model tahap 1-2 dengan **TreeSHAP** untuk mengukur penyebab skor naik/turun, **K-Means / GMM** untuk memetakan arketipe siswa, serta **Simulator Kebijakan "What-If"** (Streamlit/Gradio) untuk menguji skenario perbaikan fitur.

---

## 1. Progres Tahap Proposal & Perencanaan

| No | Task / Pekerjaan | Status | Tanggal | Keterangan / Keluaran |
| :-: | :--- | :---: | :---: | :--- |
| 1 | Perumusan topik & validasi data resmi OECD PISA Indonesia (2000-2025) serta benchmark Vietnam & OECD 2025 | Selesai | 6 Des 2026 | Data resmi PISA 2022 (`13.439` siswa, `410` sekolah) & PISA 2025 (`14.168` siswa, `419` sekolah, rilis 8 Sept 2026) terverifikasi. |
| 2 | Penyusunan dokumen proposal lengkap (masalah, dataset, preprocessing, model, evaluasi, pembagian tugas, jadwal) | Selesai | 6 Des 2026 | Dokumen proposal 3 halaman A4. |
| 3 | Pembuatan 2 grafik data resmi OECD PISA (tren 25 tahun 2000-2025 & perbandingan PISA 2025 IDN-VNM-OECD) | Selesai | 6 Des 2026 | Dua grafik 300 DPI tertanam di slide presentasi proposal. |
| 4 | Pembuatan dek presentasi proposal berbahasa Indonesia + *speaker notes* per slide | Selesai | 6-7 Des 2026 | Dek 9 slide dengan revisi intuitif pada Slide `01` dan `02`. |
| 5 | Presentasi Proposal & verifikasi kesesuaian seluruh kriteria penilaian | Selesai | 7 Des 2026 | Seluruh 6 poin wajib proposal terpenuhi. |

---

## 2. Daftar Task Implementasi, Expected Result & Gate Tahap Berikutnya (Menuju 14 Desember 2026)

| No | Task / Pekerjaan | PJ | Status | Keterangan & Ketergantungan (Dependency) | Expected Result & Gate ke Tahap Berikutnya |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | Unduh & parsing `.sav` OECD PISA 2022 (`pyreadstat`), gabung Siswa + Sekolah via `CNTSCHID`, saring kolom *unadministered*, simpan Parquet bersih, kunci 5-fold `GroupKFold` (`school_id`), `ColumnTransformer`, dan grafik EDA | Anggota 1 | **Selesai** (10 Des 2026) | **Blocker utama terbuka.** Dataset bersih, skema fitur, dan indeks split sudah di-push ke `main`. | **Output:** `pisa_idn_2022.parquet` (`13.439` x `56` fitur), `splits.parquet`, `feature_schema.json`, dan 2 grafik EDA di `docs/figures/`.<br>**Gate lanjut ke Task 2-4:** `python src/data_pipeline.py` lulus seluruh `assert` (0 *school leakage*, 0 `NaN/Inf`) dan file sudah di-push. |
| 2 | Latih & tuning model Baseline (Weighted Mean/Majority, Ridge, Logistic Regression), Random Forest, LightGBM, dan XGBoost untuk Regresi & Klasifikasi; tangani *class imbalance* dan uji stabilitas `PV1`-`PV10` | Anggota 2 | Belum | **Siap langsung dikerjakan sekarang** (cukup `git pull` dan baca `data/processed/`). | **Output:** `src/train_tabular.py`, prediksi OOF seragam `outputs/preds/oof_{ridge,rf,lgbm,xgb}.csv` (`CNTSTUID, fold, y_true_reg, y_pred_reg, y_true_cls, y_prob_cls, W_FSTUWT`), model terbaik `outputs/models/best_tabular_{reg,cls}.joblib`, serta cek stabilitas `PV1`-`PV10`.<br>**Gate lanjut ke Task 4-5:** Model GBDT mengalahkan Baseline pada weighted RMSE & PR-AUC tanpa *overfitting* ekstrem, lalu seluruh file `oof_*.csv` & `.joblib` di-push. |
| 3 | Bangun arsitektur **PyTorch Tabular Residual MLP** (entity embeddings, BatchNorm, Dropout, weighted Huber/BCE loss) & jalankan klasterisasi **K-Means / GMM** (Silhouette + PCA/UMAP) | Anggota 3 | Belum | **Siap langsung dikerjakan paralel** memakai `pisa_idn_2022.parquet`, `splits.parquet`, dan `build_preprocessor()`. | **Output:** `src/train_pytorch.py` -> `outputs/preds/oof_pytorch_mlp.csv` (format kolom sama dengan Task 2), `outputs/models/pytorch_mlp.pt`, kurva *train/val loss* konvergen; plus `src/clustering.py` -> `outputs/clusters/student_clusters.parquet`, tabel profil tiap klaster, Silhouette & Davies-Bouldin Score, dan plot `docs/figures/clusters_pca.png`.<br>**Gate lanjut ke Task 4-5:** `oof_pytorch_mlp.csv` dan profil/plot klaster sudah di-push ke repo. |
| 4 | Bangun harness evaluasi terpadu (RMSE/MAE/R² + Bootstrap 95% CI, PR-AUC/ROC-AUC/Macro-F1, Slice Error Kota/Desa & `ESCS`), analisis **TreeSHAP** + simulasi kontrafaktual, serta aplikasi demo **Streamlit / Gradio** | Anggota 4 | Belum | **Kerangka evaluasi & UI bisa langsung dibuat sekarang**; integrasi akhir SHAP & perbandingan semua model menunggu `oof_*.csv` dan `.joblib` dari Task 2 & Task 3. | **Output:** `src/evaluate_shap.py` -> `outputs/eval_summary.csv` (perbandingan semua model + 95% CI), *confusion matrix*, *Slice Error* (Kota/Desa, Negeri/Swasta, kuartil `ESCS`), plot `docs/figures/shap_summary.png` & `shap_interaction.png`; plus `app/demo_app.py` (5-7 *slider* fitur teratas SHAP yang mengubah prediksi skor & risiko `< Level 2` secara *real-time*).<br>**Gate lanjut ke Task 5:** Seluruh grafik evaluasi/SHAP tersimpan dan aplikasi demo berjalan mulus tanpa error. |
| 5 | Susun slide Presentasi Final (implementasi, perbandingan metrik model, temuan SHAP & klaster) serta gladi resik demo & Q&A individu | Semua Anggota | Belum | **Menunggu Task 2, 3, dan 4 selesai** untuk angka aktual dan tangkapan layar demo; kerangka slide dapat disiapkan paralel sejak 12 Des. | **Output:** Dek presentasi final berisi hasil evaluasi nyata, temuan utama paradoks modernisasi, serta skenario live demo.<br>**Gate siap presentasi (14 Des):** Gladi resik demo lancar di laptop presentasi dan seluruh 4 anggota siap menjawab Q&A individu. |

---

## 3. Temuan Awal EDA (Anggota 1 - Data Asli PISA 2022 Indonesia)

Hasil verifikasi langsung dari `data/processed/pisa_idn_2022.parquet` (`n = 13.439` siswa, `410` sekolah, berbobot `W_FSTUWT`):
- **Skor rata-rata berbobot (PV1):** Matematika **`365.6`** (`81.8%` di bawah Level 2), Membaca **`358.7`** (`74.7%` di bawah Level 2), Sains **`382.0`** (`66.2%` di bawah Level 2).
- **Distraksi gawai di kelas (`ST273Q06JA`):** Siswa yang terdistraksi gawai setiap pelajaran memiliki rata-rata Matematika **`344.8`**, tertinggal **`30.7` poin** dibanding siswa yang hanya sesekali terdistraksi (**`375.5`**).
- **Kesenjangan ekonomi (`ESCS`):** Rata-rata Matematika kuartil ekonomi tertinggi Q4 (**`388.0`**) unggul **`36.2` poin** dari Q1 (**`351.8`**), namun tetap berada di bawah ambang Level 2 OECD (`420`).

![Distribusi Skor OECD PISA 2022 Indonesia](docs/figures/eda_pisa2022_distributions.png)

![Temuan Awal EDA: Distraksi Digital & Latar Ekonomi](docs/figures/eda_pisa2022_key_gaps.png)

---

## 4. Cara Pakai Dataset & Pipeline (Untuk Anggota 2, 3, dan 4)

Dataset hasil olahan (`3.86 MB`) sudah tersedia langsung di repositori sehingga anggota lain tidak perlu mengunduh ulang arsip mentah 2 GB dari OECD:

```python
import json
import pandas as pd
from src.data_pipeline import build_preprocessor

df = pd.read_parquet("data/processed/pisa_idn_2022.parquet")
splits = pd.read_parquet("data/processed/splits.parquet")
schema = json.loads(open("data/processed/feature_schema.json").read())

features = schema["all_features"]
w = df[schema["weight_column"]].to_numpy()
y_reg = df["target_math"].to_numpy()      # Regresi (PV1MATH)
y_cls = df["below_l2_math"].to_numpy()    # Klasifikasi (1 = di bawah Level 2)

for fold in range(5):
    tr_idx = splits["fold"] != fold
    va_idx = splits["fold"] == fold
    prep = build_preprocessor(schema, scale_numeric=True)
    X_tr = prep.fit_transform(df.loc[tr_idx, features])
    X_va = prep.transform(df.loc[va_idx, features])
```

## 5. Struktur Repositori

```text
Machine-Learning-FP/
├── README.md                                     # Laporan progres & panduan tim
├── requirements.txt                              # Dependensi Python (.venv)
├── .gitignore                                    # Mengabaikan .venv/ dan data/raw/
├── data/
│   ├── raw/                                      # File .sav OECD PISA mentah (di-ignore Git)
│   └── processed/
│       ├── pisa_idn_2022.parquet                 # Dataset bersih Indonesia (13.439 x 56 fitur + target)
│       ├── splits.parquet                        # Indeks 5-fold GroupKFold berbasis CNTSCHID
│       └── feature_schema.json                   # Daftar fitur, target, cutoff, & missingness
├── docs/
│   └── figures/
│       ├── eda_pisa2022_distributions.png        # Grafik distribusi skor & batas Level 2
│       └── eda_pisa2022_key_gaps.png             # Grafik gap distraksi digital & kuartil ESCS
└── src/
    ├── data_pipeline.py                          # Pipeline Anggota 1 (parsing, merge, GroupKFold, preprocessor)
    └── eda_member1.py                            # Skrip pembangkit grafik EDA Anggota 1
```
