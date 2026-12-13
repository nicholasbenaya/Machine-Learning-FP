# Paradoks Modernisasi Pendidikan Indonesia (Machine Learning Final Project)

**Repositori:** [nicholasbenaya/Machine-Learning-FP](https://github.com/nicholasbenaya/Machine-Learning-FP)  
**Status Dokumen:** Integrasi Lengkap CPMK 1-4 & Demo Final (per Minggu, 13 Desember 2026)  
**Jadwal:** Presentasi Proposal (7 Des 2026, Selesai) | Presentasi & Demonstrasi Final (Senin, 14 Desember 2026)

## Anggota Kelompok

| No | Nama | NRP |
| :-: | :--- | :--- |
| 1 | Nicholas Benaya | 5024241050 |
| 2 | Ilan Hawwari Prasojo | 5024241039 |
| 3 | Nayaka Shafarrel Razaan Nalaprassya | 5024241057 |
| 4 | Umar Abdurrahman | 5024241010 |

## Ringkasan Proyek & Cakupan CPMK 1-4

Proyek ini memodelkan mikrodata resmi **OECD PISA 2022 Indonesia** (`13.439` siswa di `410` sekolah, `56` fitur terkurasi pasca-gabung Kuesioner Siswa + Kepala Sekolah, `120` dimensi pasca-encoding) menggunakan **5-fold `GroupKFold` berbasis `CNTSCHID`** (0 *school leakage*) untuk menjawab paradoks stagnasi skor PISA Indonesia selama 25 tahun.

Seluruh model pembanding dijalankan secara nyata pada split yang identik untuk memenuhi **CPMK 1-4**:
- **CPMK-1 (Linear Prediction & Bayes' Rule):** `Ridge Regression`, `Logistic Regression`, dan `Gaussian Naive Bayes`.
- **CPMK-2 (Gaussian Processes & Bayesian Optimization):** `Optuna TPE Bayesian Optimization` untuk tuning hyperparameter GBDT, serta `Gaussian Process Regressor (RBF + WhiteKernel)` pada level agregasi `410` sekolah (`RMSE 27.97`, `R² 0.60`, `95% Coverage 94.1%`).
- **CPMK-3 (Decision Trees & Random Forests):** `Decision Tree`, `Random Forest`, serta perbandingan lanjutan `LightGBM` & `XGBoost` (termasuk analisis lintas domain Matematika, Membaca, dan Sains di `outputs/cross_domain_metrics.csv`).
- **CPMK-4 (Neural Networks & MCMC):** `PyTorch Tabular Residual MLP` (Regresi & Klasifikasi) serta `MCMC Gibbs Sampler Bayesian Linear Regression` (`4.000` sampel posterior, 95% Credible Interval).

---

## 1. Status Task Implementasi (Menuju 14 Desember 2026)

| No | Task / Pekerjaan | PJ | Status | Hasil Utama |
| :-: | :--- | :--- | :---: | :--- |
| 1 | Pipeline data OECD PISA 2022 (`pyreadstat`, merge `CNTSCHID`, 5-fold `GroupKFold`, `ColumnTransformer`, EDA) | Anggota 1 | **Selesai** | `src/data_pipeline.py`, `data/processed/pisa_idn_2022.parquet`, `splits.parquet`, `feature_schema.json`, 2 grafik EDA. |
| 2 | Model Tabular & Benchmark CPMK 1-3 (`Dummy`, `Ridge`, `GaussianNB`, `Logistic`, `DecisionTree`, `RandomForest`, `LightGBM`, `XGBoost` + `Optuna BayesOpt`), lintas domain, & stabilitas `PV1`-`PV10` | Anggota 2 | **Selesai** | `src/train_tabular.py`, `notebooks/train_tabular.ipynb`, `src/train_cpmk_benchmark.py`, `outputs/tabular_metrics.csv`, `outputs/cross_domain_metrics.csv`, `outputs/models/best_tabular_{reg,cls}.joblib`. |
| 3 | CPMK-2 GP (410 sekolah), CPMK-4 `PyTorch Residual MLP` + `MCMC Gibbs Sampler`, & Klasterisasi `K-Means / GMM` | Anggota 3 | **Selesai** | `src/train_pytorch_mcmc_gp.py`, `outputs/mcmc_posterior.csv`, `outputs/gp_school_results.json`, `outputs/clusters/*`. |
| 4 | Evaluasi terpadu (Bootstrap 95% CI, Confusion Matrix, Slice Error), `TreeSHAP`, & Demo Interaktif Streamlit | Anggota 4 | **Selesai** | `src/evaluate_shap.py`, `outputs/eval_*_summary.csv`, `app/demo_app.py`, grafik di `docs/figures/`. |
| 5 | Penyusunan slide Presentasi Final & gladi resik demo / Q&A individu | Semua Anggota | Sedang Berjalan | Seluruh angka evaluasi, grafik nyata, dan aplikasi demo sudah terintegrasi di `main`. |

---

## 2. Hasil Perbandingan Empiris Model (5-Fold `GroupKFold`)

### A. Regresi (Target: Skor Matematika `PV1MATH`)

| Peringkat | Model (CPMK) | Weighted RMSE | Weighted R² | Waktu Latih (5-fold) |
| :-: | :--- | :-: | :-: | :-: |
| **1** | **CPMK-2+3: LightGBM (BayesOpt)** | **49.22** | **0.3751** | **6.2s** |
| 2 | CPMK-2+3: XGBoost (BayesOpt) | 49.78 | 0.3607 | 9.3s |
| 3 | CPMK-3: LightGBM (Default) | 49.86 | 0.3586 | 5.1s |
| 4 | CPMK-4: PyTorch Residual MLP | 51.57 | 0.3140 | 43.9s |
| 5 | CPMK-3: Random Forest | 51.59 | 0.3134 | 17.4s |
| 6 | CPMK-1: Ridge Regression | 52.56 | 0.2871 | 1.2s |
| 7 | CPMK-3: XGBoost (Default) | 54.02 | 0.2470 | 4.1s |
| 8 | CPMK-3: Decision Tree | 56.78 | 0.1681 | 2.0s |
| 9 | Baseline (Weighted Mean) | 62.43 | -0.0055 | 1.0s |

*Catatan:* Eksperimen independen Anggota 2 (`src/train_tabular.py` / `notebooks/train_tabular.ipynb`) juga mengonfirmasi pola pemenang yang sama (`LightGBM` RMSE `49.34`, R² `0.3720`, ROC-AUC `0.8240`). Uji stabilitas `PV1MATH`-`PV10MATH` pada `LightGBM (BayesOpt)`: **RMSE `49.68 ± 0.54`**, **R² `0.3636 ± 0.0089`**.

### B. Klasifikasi (Target: Risiko Di Bawah Level 2 OECD `< 420.07`)

| Peringkat | Model (CPMK) | ROC-AUC | PR-AUC | Macro-F1 | Waktu Latih (5-fold) |
| :-: | :--- | :-: | :-: | :-: | :-: |
| **1** | **CPMK-2+3: LightGBM (BayesOpt)** | **0.8194** | **0.9493** | **0.7059** | **11.3s** |
| 2 | CPMK-3: LightGBM (Default) | 0.8119 | 0.9471 | 0.6908 | 5.8s |
| 3 | CPMK-3: Random Forest | 0.8092 | 0.9450 | 0.6938 | 7.0s |
| 4 | CPMK-4: PyTorch Residual MLP | 0.8064 | 0.9432 | 0.6886 | 30.5s |
| 5 | CPMK-1: Logistic Regression | 0.7970 | 0.9414 | 0.6820 | 2.5s |
| 6 | CPMK-3: XGBoost (Default) | 0.7945 | 0.9414 | 0.6823 | 6.0s |
| 7 | CPMK-1: Gaussian Naive Bayes | 0.7445 | 0.9188 | 0.4517 | 1.4s |
| 8 | CPMK-3: Decision Tree | 0.7343 | 0.9153 | 0.6399 | 2.3s |
| 9 | Baseline (Majority Class) | 0.5000 | 0.8177 | 0.4499 | 0.9s |

### Kesimpulan Pemilihan Model ("Mengapa LightGBM + Bayesian Optimization Terpilih?")
1. **Unggul konsisten di kedua tugas:** `LightGBM (BayesOpt)` menempati peringkat #1 pada Regresi (`RMSE 49.22`, `R² 0.3751`) dan Klasifikasi (`ROC-AUC 0.8194`, `PR-AUC 0.9493`, `Macro-F1 0.7059`).
2. **Dampak nyata Bayesian Optimization (CPMK-2):** Tuning Optuna menurunkan RMSE `XGBoost` dari `54.02` ke `49.78` (`-4.24` poin) dan meningkatkan `LightGBM` pada Regresi maupun Klasifikasi.
3. **Lebih akurat dan ~7x lebih cepat dari Neural Network (CPMK-4):** `PyTorch Residual MLP` membutuhkan `43.9s` (`RMSE 51.57`), kalah akurasi dan kecepatan dibanding `LightGBM (BayesOpt)` (`6.2s`, `RMSE 49.22`) pada data survei tabular `13.439` baris.
4. **Melampaui Linear & Bayes' Rule (CPMK-1) dan Single Tree / RF (CPMK-3):** Mengonfirmasi adanya interaksi non-linear antar fitur digital, iklim kelas, dan sosial-ekonomi yang tidak tertangkap oleh Ridge, Naive Bayes, maupun satu Decision Tree.
5. **Peran pelengkap GP (CPMK-2) & MCMC (CPMK-4):** `Gaussian Process` akurat di level `410` sekolah (`R² 0.60`, `95% Coverage 94.1%`) namun kompleksitas $O(N^3)$ membuatnya tidak praktis di `13.439` siswa; `MCMC Gibbs Sampler` memberikan interval kredibilitas 95% Bayesian atas pengaruh faktor utama.

![Evaluasi Pembanding Lintas CPMK 1-4](docs/figures/model_comparison.png)

![Hasil Tabular Anggota 2](docs/figures/member2_tabular_results.png)

---

## 3. Temuan Utama: TreeSHAP, MCMC, Gaussian Process & Klasterisasi

- **TreeSHAP (Model Terbaik):** 5 fitur teratas penentu skor Matematika adalah jumlah perangkat digital di rumah (`ST253Q01JA`, `|SHAP| = 13.03`), *growth mindset* (`GROSAGR`, `7.32`), total waktu belajar/PR (`ST296Q04JA`, `5.21`), iklim disiplin kelas (`DISCLIM`, `4.79`), dan kebiasaan **mematikan notifikasi media sosial saat pelajaran** (`ST322Q01JA`, `4.57`).
- **MCMC Bayesian Regression (`4.000` sampel posterior, efek per +1 SD):** `ICTRES` (`+15.3`), `ESCS` (`+8.1`), `DISCLIM` (`+3.9`), bebas distraksi gawai teman (`+2.7`), sedangkan **kekurangan fasilitas/bahan ajar sekolah (`EDUSHORT`) menekan skor `-8.5` poin** (95% Credible Interval ketat di bawah 0).
- **Klasterisasi K-Means (`k=3`, Silhouette `0.149`):** Memisahkan 3 arketipe siswa Indonesia, dari klaster ber-`ESCS` lebih tinggi (`Mat 402.6`, `ESCS -0.72`, `n=5.344`) hingga dua klaster ber-`ESCS` rendah (`Mat 364.9` & `Mat 359.0`).

![TreeSHAP Top 12 Fitur](docs/figures/shap_summary.png)

![Inferensi Bayesian MCMC](docs/figures/mcmc_posterior_ci.png)

![Gaussian Process Level Sekolah](docs/figures/gp_school_uncertainty.png)

![Confusion Matrix & Slice Error](docs/figures/slice_and_confusion.png)

![Klasterisasi Arketipe Siswa](docs/figures/clusters_pca.png)

---

## 4. Cara Menjalankan Demo Interaktif (Streamlit)

```powershell
# Dari dalam folder Machine-Learning-FP
.\.venv\Scripts\streamlit.exe run app/demo_app.py
```
