# Paradoks Modernisasi Pendidikan Indonesia (Machine Learning Final Project)

**Repositori:** [nicholasbenaya/Machine-Learning-FP](https://github.com/nicholasbenaya/Machine-Learning-FP)  
**Status Dokumen:** Laporan Sementara (per Kamis, 10 Desember 2026)  
**Jadwal:** Presentasi Proposal (Senin, 7 Desember 2026, Selesai) | Presentasi & Demonstrasi Final (Senin, 14 Desember 2026)

## Anggota Kelompok

| No | Nama | NRP |
| :-: | :--- | :--- |
| 1 | Nicholas Benaya | 5024241050 |
| 2 | Ilan Hawwari Prasojo | 5024241039 |
| 3 | Nayaka Shafarrel Razaan Nalaprassya | 5024241057 |
| 4 | Umar Abdurrahman | 5024241010 |

## Ringkasan Proyek

Proyek ini memodelkan mikrodata resmi **OECD PISA Indonesia** (gabungan siklus **2022** sebanyak `13.439` siswa / `410` sekolah dan **2025** sebanyak `14.168` siswa / `419` sekolah, total `~27.607` siswa dan `829` sekolah) untuk menjawab paradoks stagnasi skor PISA selama 25 tahun (2000-2025) di tengah meluasnya akses sekolah (~90%) dan perangkat digital.

Pemodelan dirumuskan dalam tiga tahap Machine Learning yang saling terhubung pada dataset yang sama:
1. **Regresi:** Memprediksi skor kognitif kontinu siswa (Matematika, Membaca, Sains) dari fitur akses TIK/distraksi digital, latar sosial-ekonomi (`ESCS`), dukungan guru, dan fasilitas sekolah.
2. **Klasifikasi (Deteksi Dini Risiko):** Menandai siswa yang berada di bawah batas kompetensi dasar **Level 2 OECD** (~420 Matematika, ~407 Membaca, ~410 Sains).
3. **Explainability, Klasterisasi & Simulasi "What-If":** Membedah model tahap 1-2 dengan **TreeSHAP** untuk mengukur penyebab skor naik/turun, **K-Means / GMM** untuk memetakan arketipe siswa, serta **Simulator Kebijakan "What-If"** (Streamlit/Gradio) untuk menguji skenario perbaikan fitur.

---

## 1. Progres yang Sudah Dikerjakan (Tahap Proposal & Perencanaan)

| No | Task / Pekerjaan | Status | Tanggal | Keterangan / Keluaran |
| :-: | :--- | :---: | :---: | :--- |
| 1 | Perumusan topik & validasi data resmi OECD PISA Indonesia (2000-2025) serta benchmark Vietnam & OECD 2025 | Selesai | 6 Des 2026 | Data resmi PISA 2022 (`13.439` siswa, `410` sekolah) & PISA 2025 (`14.168` siswa, `419` sekolah, rilis 8 Sept 2026) terverifikasi. |
| 2 | Penyusunan dokumen proposal lengkap (masalah, dataset, preprocessing, model, evaluasi, pembagian tugas, jadwal) | Selesai | 6 Des 2026 | Dokumen `ML_Final_Project_Proposal_PISA_Indonesia.pdf` (3 halaman A4). |
| 3 | Pembuatan 2 grafik data resmi OECD PISA (tren 25 tahun 2000-2025 & perbandingan PISA 2025 IDN-VNM-OECD) | Selesai | 6 Des 2026 | Dua grafik 300 DPI tervalidasi tanpa tumpukan label, tertanam di slide presentasi. |
| 4 | Pembuatan dek presentasi proposal berbahasa Indonesia + *speaker notes* per slide | Selesai | 6 Des 2026 | Dek `Proposal_Proyek_Akhir_ML_PISA_Indonesia.pptx` dengan gaya minimalis monokrom biru-abu. |
| 5 | Pengisian identitas 4 anggota kelompok & penyesuaian struktur menjadi 9 slide | Selesai | 7 Des 2026 | Nama & NRP anggota tercantum di Slide 1; struktur slide diringkas sesuai kebutuhan presentasi. |
| 6 | Revisi Slide `01` (Latar Belakang) & Slide `02` (Rumusan Masalah & Tujuan ML) agar lebih intuitif | Selesai | 7 Des 2026 | Menambahkan definisi PISA & isi kuesionernya, alasan penggunaan ~27.607 data individu vs. 9 titik tahunan, serta keterkaitan Regresi, Klasifikasi, SHAP, Klaster, dan "What-If". |
| 7 | Presentasi Proposal & verifikasi kesesuaian seluruh kriteria penilaian | Selesai | 7 Des 2026 | Seluruh 6 poin wajib proposal (masalah, dataset, preprocessing, model, evaluasi, pembagian tugas) terpenuhi. |

---

## 2. Daftar Task Implementasi & Demo Final (Menuju 14 Desember 2026)

| No | Task / Pekerjaan | Penanggung Jawab | Status | Keterangan & Ketergantungan (Dependency) |
| :-: | :--- | :--- | :---: | :--- |
| 1 | Unduh & parsing file `.sav` OECD PISA 2022 & 2025 (`pyreadstat`), gabung Siswa + Sekolah via `CNTSCHID`, harmonisasi ~40-60 fitur, simpan dataset Parquet bersih, serta kunci split 5-fold `GroupKFold` (`school_id`) dan `ColumnTransformer` | Anggota 1 | Belum | **Prioritas utama (blocker inti).** Harus selesai terlebih dahulu agar dataset bersih, skema fitur final, dan indeks split `GroupKFold` dapat dipakai seragam oleh seluruh anggota. |
| 2 | Latih & tuning model Baseline (Weighted Mean/Majority, Ridge, Logistic Regression), Random Forest, LightGBM, dan XGBoost untuk Regresi & Klasifikasi; tangani *class imbalance* dan uji stabilitas `PV1`-`PV10` | Anggota 2 | Belum | **Menunggu Task 1 selesai** untuk pelatihan pada data asli. Sambil menunggu, skrip pipeline training, *hyperparameter tuning*, dan validasi `GroupKFold` sudah dapat ditulis memakai skema dummy. |
| 3 | Bangun arsitektur **PyTorch Tabular Residual MLP** (entity embeddings, BatchNorm, Dropout, weighted Huber/BCE loss) & jalankan klasterisasi **K-Means / GMM** (Silhouette + PCA/UMAP) | Anggota 3 | Belum | **Bisa langsung dikerjakan tanpa menunggu Task 1 selesai.** Arsitektur PyTorch, *custom Dataset/DataLoader*, fungsi *weighted loss*, dan skrip klasterisasi dapat dibangun serta diuji pada data sintetis lebih dulu; pelatihan final langsung dijalankan setelah file Parquet dari Task 1 tersedia. |
| 4 | Bangun harness evaluasi terpadu (RMSE/MAE/R² + Bootstrap 95% CI, PR-AUC/ROC-AUC/Macro-F1, Slice Error Kota/Desa & `ESCS`), analisis **TreeSHAP** + simulasi kontrafaktual, serta aplikasi demo **Streamlit / Gradio** | Anggota 4 | Belum | **Bisa dikerjakan sebagian tanpa menunggu Task 1-3 selesai.** Fungsi metrik evaluasi, Bootstrap CI, template *slice analysis*, dan kerangka antarmuka Streamlit/Gradio dapat dibuat sekarang; integrasi SHAP dan hasil akhir menunggu model terlatih dari Task 2 dan Task 3. |
| 5 | Susun slide Presentasi Final (implementasi, perbandingan metrik model, temuan SHAP & klaster) serta gladi resik demo & Q&A individu | Semua Anggota | Belum | **Menunggu Task 2, 3, dan 4 selesai** untuk memasukkan hasil evaluasi aktual dan tangkapan layar demo. Kerangka slide final dapat mulai disiapkan secara paralel sejak Sabtu, 12 Desember 2026. |

---

## 3. Rencana Struktur Repositori

```text
Machine-Learning-FP/
├── README.md                 # Laporan sementara & dokumentasi utama proyek
├── requirements.txt          # Daftar dependensi Python
├── docs/                     # Proposal PDF & deck presentasi (Proposal & Final)
├── data/
│   ├── raw/                  # File .sav OECD PISA (di-ignore Git karena ukuran besar)
│   └── processed/            # Dataset bersih (.parquet) & indeks split GroupKFold
├── src/
│   ├── data_pipeline.py      # Parsing .sav, merge CNTSCHID, harmonisasi, GroupKFold
│   ├── train_tabular.py      # Baseline, Random Forest, LightGBM, XGBoost
│   ├── train_pytorch.py      # PyTorch Tabular Residual MLP
│   ├── clustering.py         # K-Means / GMM, Silhouette, PCA / UMAP
│   └── evaluate_shap.py      # Metrik terpadu, Bootstrap CI, Slice Analysis, SHAP
└── app/
    └── demo_app.py           # Aplikasi interaktif "What-If Policy Simulator" (Streamlit/Gradio)
```

## 4. Sumber Data & Pustaka Utama

- **Dataset:** OECD PISA 2022 & PISA 2025 Public-Use Microdata ([oecd.org](https://www.oecd.org/en/data/datasets/pisa-2022-database.html)), ditambah seri historis 2000-2025 (`learningtower` / OECD) untuk konteks tren 25 tahun.
- **Pustaka Python:** `pyreadstat`, `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `torch`, `shap`, `matplotlib`, `streamlit` / `gradio`.
