# OkupansiAI — Hospitality Booking Cancellation & Revenue Protection Intelligence

[![Python](https://img.shields.io/badge/Python-3.11-1F2937?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-0F4C81?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/Benchmark-LightGBM%204.5-0E1015?style=flat-square)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ROC-AUC](https://img.shields.io/badge/Test%20ROC--AUC-0.9113-15803D?style=flat-square)](#4-ringkasan-performa--model-card)
[![Cost Reduction](https://img.shields.io/badge/Spoilage%20Cost--73.58%25-B45309?style=flat-square)](#44-dampak-ekonomi-error-analysis--pre-allocation-ablation)
[![Tests](https://img.shields.io/badge/Pytest-4%2F4%20Passing-15803D?style=flat-square)](#8-instalasi-reproduksibilitas--pengujian-otomatis)

**Hotel Booking Cancellation Prediction, Isotonic Probability Calibration, Explainable AI (SHAP), & Cost-Sensitive Revenue Management**

[Bahasa Indonesia](#bahasa-indonesia) | [English](#english)

---

## Bahasa Indonesia

### 1. Ringkasan Eksekutif & Permasalahan Bisnis Nyata

**OkupansiAI** adalah sistem Machine Learning *end-to-end* untuk manajemen pendapatan dan mitigasi pembatalan reservasi kamar hotel (*hospitality revenue management*) yang dikembangkan mulai dari audit forensik data mentah, eliminasi *target leakage*, rekayasa fitur domain perhotelan, eksperimen 6 algoritma di Kaggle Cloud, hingga aplikasi prototipe berbasis web bergaya **Power BI** bagi staf *front-office* maupun manajer reservasi.

Dalam operasional perhotelan modern yang didominasi agen perjalanan daring (*Online Travel Agencies / OTA*) dengan opsi pembatalan gratis, tingginya tingkat pembatalan mendadak menimbulkan dua risiko ekonomi yang tidak simetris:
- **Kerugian Kamar Kosong Tak Terjual (*Room-Night Spoilage / False Negative*):** Gagal mendeteksi reservasi yang akhirnya batal menyebabkan inventaris kamar hangus mendekati tanggal *check-in* dan hilangnya pendapatan *Average Daily Rate (ADR)*. Dalam proyek ini dimodelkan rasio biaya asimetris $\text{FN} : \text{FP} = 4 : 1$.
- **Biaya Friksi Retensi & Pengalaman Tamu (*False Positive*):** Intervensi berlebihan (konfirmasi berulang, permintaan deposit ketat, atau *overbooking* agresif) terhadap tamu yang sebenarnya berkomitmen menginap menimbulkan biaya operasional dan menurunkan kepuasan pelanggan.

Melalui eliminasi ketat fitur bocor pasca-kejadian, **6 fitur rekayasa domain perhotelan**, **kalibrasi probabilitas isotonik**, **optimasi ambang keputusan berbasis biaya (*cost-sensitive thresholding*)**, dan **Explainable AI**, sistem ini mencapai **ROC-AUC uji 0,9113**, **PR-AUC 0,7975**, serta menurunkan ekspektasi biaya kerugian pembatalan hingga **73,58%** pada data uji *out-of-sample*.

---

### 2. Arsitektur Pipeline End-to-End

```mermaid
flowchart LR
    A["Data Mentah (119.390 reservasi, 32 kolom)"] --> B["Eliminasi Leakage & Pembersihan\n(Drop reservation_status, -31.994 duplikat, -166 0-tamu, -2 ADR anomali)"]
    B --> C["Stratified Split 80:20\n(69.782 Latih / 17.446 Uji | 27,52% Batal)"]
    C --> D["ColumnTransformer Leak-Free\n(Median/Mode Imputation + OneHot max_categories=15 + 6 Fitur Domain)"]
    D --> E["5-Fold Stratified CV Benchmark\n(6 Keluarga Algoritma Klasifikasi)"]
    E --> F["RandomizedSearchCV & Isotonic Calibration\n(CalibratedClassifierCV, cv=5)"]
    F --> G["Cost-Sensitive Decision Thresholding\n(Optimal F1: 0,40 | Optimal Cost 4:1: 0,21)"]
    G --> H["OkupansiAI Dashboard, Slide, & Laporan\n(IDR/EUR, XAI, What-If, Batch CSV, MD/DOCX)"]
```

---

### 3. Audit Data Mentah, Pencegahan *Target Leakage*, & Pola Domain Perhotelan

#### 3.1 Audit Forensik Data Mentah (`jessemostipak/hotel-booking-demand`)
Dataset mentah terdiri dari **119.390 baris** dan **32 atribut** (`75.166` menginap / `62,96%` dan `44.224` batal / `37,04%`). Proses audit dan pembersihan deterministik di `src/data_prep.py` menangani isu kritis berikut:
- **Eliminasi Mutlak *Target Leakage*:** Kolom `reservation_status` (`Check-Out`, `Canceled`, `No-Show`) dan `reservation_status_date` dihapus secara permanen karena mencatat status akhir pasca-kejadian yang mustahil diketahui pada saat pemesanan dibuat.
- **Penanganan Atribut Non-Generalisasi & Sparsitas Tinggi:** `arrival_date_year` dihapus agar model tidak menghafal tahun kalender historis; ID mentah `agent` (`13,69%` kosong) dan `company` (`94,31%` kosong) dikonversi menjadi indikator biner bermakna (`has_agent`, `has_company`) sebelum kolom ID dihapus.
- **Deduplikasi Ketat:** `31.994` baris duplikat identik dihapus sebelum pembagian latih-uji guna mencegah kebocoran evaluasi lintas-split.
- **Penyaringan Anomali Domain:** `166` reservasi mustahil tanpa tamu (`adults + children + babies <= 0`) serta `2` anomali tarif kamar (`adr < 0` atau `adr > 1.000` EUR) dihapus.
- **Himpunan Data Bersih:** **87.228 reservasi unik** (`63.220` hadir / `72,48%` dan `24.008` batal / `27,52%`), dibagi secara *stratified 80:20* menjadi **69.782 data latih** dan **17.446 data uji** (`12.644` hadir, `4.802` batal).

#### 3.2 Rekayasa Fitur Domain Perhotelan (Bebas *Data Leakage*)
Enam fitur operasional direkayasa secara deterministik pada level baris reservasi:
1. `total_nights` $= \text{stays\_in\_weekend\_nights} + \text{stays\_in\_week\_nights}$ — total durasi malam menginap.
2. `total_guests` $= \text{adults} + \text{children} + \text{babies}$ — total okupansi tamu per kamar.
3. `estimated_revenue` $= \text{adr} \times \text{total\_nights}$ — estimasi nilai pendapatan kotor reservasi.
4. `prior_cancel_ratio` $= \text{previous\_cancellations} / \max(\text{previous\_cancellations} + \text{previous\_bookings\_not\_canceled}, 1)$ — rasio riwayat pembatalan tamu.
5. `weekend_ratio` $= \text{stays\_in\_weekend\_nights} / \max(\text{total\_nights}, 1)$ — proporsi malam akhir pekan (*leisure* vs *business*).
6. `is_room_reassigned` $= \mathbb{I}(\text{reserved\_room\_type} \neq \text{assigned\_room\_type})$ — indikator realokasi tipe kamar oleh operasional hotel.

#### 3.3 Pola Risiko Pembatalan pada Data Bersih
- **Tipe Properti (`hotel`):** *City Hotel* (`61,07%` populasi) memiliki tingkat pembatalan lebih tinggi (**30,10%**) dibandingkan *Resort Hotel* (**23,48%**).
- **Saluran Pemesanan (`market_segment`):** Reservasi melalui *Online TA / OTA* (`59,10%` volume) mencatat tingkat pembatalan tertinggi (**35,38%**), jauh di atas *Direct* (**14,75%**) dan *Corporate* (**12,12%**).
- **Jarak Pemesanan (`lead_time`) & Loyalitas:** Median `lead_time` reservasi yang batal mencapai **80 hari** (lebih dari dua kali lipat tamu yang hadir, yakni **38 hari**); tamu berulang (`is_repeated_guest = 1`) hanya membatalkan **7,73%** reservasi dibanding tamu baru (**28,32%**).

---

### 4. Ringkasan Performa & Model Card

Seluruh eksperimen benchmark 6 algoritma, *hyperparameter tuning* (`RandomizedSearchCV`), kalibrasi isotonik, evaluasi *hold-out*, analisis SHAP, dan studi ablasi dieksekusi di **Kaggle Cloud** (`afrizalilzamunadhif/uas-ml-hotel-cancellation-andi`), sementara artefak *serving* lokal (`models/hotel_cancellation_pipeline.joblib` & `.pkl`) disinkronkan menggunakan `HistGradientBoostingClassifier` terkalibrasi agar stabil lintas sistem operasi.

#### 4.1 Benchmark 6 Algoritma Klasifikasi (5-Fold Stratified Cross-Validation)

| Algoritma | CV ROC-AUC (Mean ± Std) | CV PR-AUC (Mean ± Std) | CV F1 | CV Precision | CV Recall | CV Brier Score | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Champion Kaggle)** | **0,9034 ± 0,0037** | **0,7841 ± 0,0069** | **0,7115** | **0,6227** | 0,8298 | **0,1257** | 16,58 dtk |
| HistGradientBoosting (Local Serving) | 0,9012 ± 0,0034 | 0,7786 ± 0,0058 | 0,7063 | 0,6136 | 0,8321 | 0,1284 | 45,46 dtk |
| XGBoost | 0,8988 ± 0,0038 | 0,7750 ± 0,0063 | 0,7032 | 0,6083 | 0,8334 | 0,1314 | 20,19 dtk |
| Random Forest | 0,8871 ± 0,0050 | 0,7508 ± 0,0088 | 0,6765 | 0,5619 | 0,8499 | 0,1398 | 46,43 dtk |
| Decision Tree (CART) | 0,8582 ± 0,0047 | 0,6471 ± 0,0087 | 0,6345 | 0,4941 | **0,8865** | 0,1579 | **8,09 dtk** |
| Logistic Regression (Baseline) | 0,8440 ± 0,0052 | 0,6768 ± 0,0068 | 0,6328 | 0,5261 | 0,7939 | 0,1648 | 51,77 dtk |

#### 4.2 Hyperparameter Optimal Hasil `RandomizedSearchCV` (`LightGBM`, CV ROC-AUC = `0,9057`)

| Parameter | Nilai Optimal | Peran Pengendalian Kompleksitas & Generalisasi |
| :--- | :---: | :--- |
| `n_estimators` | `600` | Jumlah pohon *gradient boosting* sekuensial |
| `num_leaves` | `95` | Kapasitas interaksi fitur non-linier pada pertumbuhan *Leaf-Wise* |
| `learning_rate` | `0.04` | Laju penyusutan (*shrinkage*) kontribusi tiap pohon |
| `min_child_samples` | `35` | Batas sampel minimum pada daun untuk meredam *overfitting* |
| `subsample` | `0.85` | Pencuplikan stokastik baris per iterasi |
| `colsample_bytree` | `0.90` | Pencuplikan stokastik fitur per pohon |

#### 4.3 Evaluasi Akhir Data Uji (*Hold-Out Set*, $N = 17.446$)

| Skenario Operasi | Threshold | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Standar | `0,50` | `0,9113` | `0,7975` | `0,1060` | **`84,72%`** | **`74,80%`** | `67,12%` | `70,75%` | `11.558 / 1.086 / 1.579 / 3.223` |
| **Optimal F1-Score** | **`0,40`** | **`0,9113`** | **`0,7975`** | **`0,1060`** | `84,51%` | `69,96%` | `76,63%` | **`73,15%`** | **`11.064 / 1.580 / 1.122 / 3.680`** |
| **Optimal Biaya Bisnis (4:1)** | **`0,21`** | `0,9113` | `0,7975` | `0,1060` | `78,52%` | `56,87%` | **`90,80%`** | `69,94%` | `9.338 / 3.306 / 442 / 4.360` |
| Local Serving (`HistGB`) | `0,41` | `0,9060` | `0,7861` | `0,1092` | `84,18%` | `69,76%` | `75,07%` | `72,32%` | `11.081 / 1.563 / 1.197 / 3.605` |

#### 4.4 Dampak Ekonomi, *Error Analysis*, & *Pre-Allocation Ablation*
- **Penghematan Biaya Kerugian (`-73,58%`):** Kebijakan pasif (*no action*) menanggung kerugian `19.208` unit ($4 \times 4.802$ pembatalan tak terantisipasi), sedangkan mengintervensi seluruh pesanan (*flag all*) membebani `12.644` unit. Penetapan ambang optimal biaya $\tau = 0,21$ menangkap **90,80%** pembatalan aktual (`4.360` dari `4.802`) dan menekan total biaya menjadi **`5.074` unit** ($4(442) + 1(3.306)$).
- **Studi Ablasi (*Pre-Allocation* tanpa `deposit_type` & `assigned_room_type`):** Model murni berbasis profil awal pesanan tetap meraih **ROC-AUC uji `0,8920`**, **PR-AUC `0,7580`**, dan **Akurasi `83,02%`** (`TN=11.562, FP=1.082, FN=1.880, TP=2.922`), memastikan model tidak sekadar bergantung pada kebijakan deposit atau penempatan kamar internal.

---

### 5. Interpretabilitas Global & Uji Profil Kasus (*Explainable AI*)

#### Peringkat 5 Fitur Penentu Utama (*Mean Absolute SHAP*)
1. `required_car_parking_spaces` (`0,85348`) — permintaan slot parkir kendaraan pribadi (indikator komitmen kedatangan fisik yang sangat kuat)
2. `country_PRT` (`0,81970`) — dinamika pemesanan domestik vs wisatawan internasional
3. `lead_time` (`0,52195`) — rentang hari antara tanggal reservasi dan tanggal *check-in*
4. `market_segment_Online TA` (`0,51848`) — pemesanan melalui kanal OTA berfleksibilitas pembatalan tinggi
5. `total_of_special_requests` (`0,42252`) — jumlah permintaan khusus tamu kepada pihak hotel

#### Hasil Verifikasi 3 Studi Kasus Reservasi
- **Profil Risiko Rendah** (pemesanan *Direct*, *lead time* pendek, membawa kendaraan/permintaan khusus): probabilitas batal **`0,00%`**
- **Profil Perbatasan (*Borderline*)** (pemesanan *Online TA*, *lead time* menengah-panjang tanpa permintaan khusus): probabilitas batal **`81,87%`**
- **Profil Risiko Tinggi** (*lead time* sangat jauh, riwayat pembatalan sebelumnya tinggi, kanal OTA): probabilitas batal **`100,00%`**

---

### 6. Fitur Aplikasi Prototipe (`OkupansiAI`) & Skema Input

Dashboard **Streamlit** (`app/streamlit_app.py`) dirancang dengan estetika korporat **Power BI / Enterprise Analytics** tanpa emoji dan memuat tiga ruang kerja terpadu:
1. **Simulasi Risiko Reservasi Individu:** Formulir parameter reservasi berbahasa Indonesia dengan konversi otomatis **Rupiah (IDR) ↔ Euro (EUR)** (kurs default `Rp 17.000/EUR`), kartu KPI eksposur pendapatan kamar, *Risk Zone Bar*, grafik kontribusi fitur lokal (*Explainable AI*), dan **Simulator Retensi What-If** (rekomendasi deposit, pengingat konfirmasi, maupun *special request engagement*).
2. **Analitik Portofolio & Batch CSV:** Skoring massal ribuan daftar kedatangan tamu (*arrival list*), estimasi total nilai pendapatan berisiko (*Revenue at Risk*), penyaringan prioritas tindak lanjut *front-office*, serta unduhan hasil skoring CSV.
3. **Evaluasi & Tata Kelola Model:** Tabel perbandingan 5-Fold CV ke-6 algoritma dan galeri diagnostik ilmiah resolusi tinggi 300 DPI (`reports/figures/`).

#### Skema 28 Atribut Input Reservasi Bebas *Leakage*
`hotel`, `lead_time`, `arrival_date_month`, `arrival_date_week_number`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `meal`, `country`, `market_segment`, `distribution_channel`, `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`, `reserved_room_type`, `assigned_room_type`, `booking_changes`, `deposit_type`, `days_in_waiting_list`, `customer_type`, `adr`, `required_car_parking_spaces`, `total_of_special_requests`, `has_agent`, `has_company`.

---

### 7. Struktur Repositori & Penjelasan Modul

```text
hotel-cancellation-prediction/
├── .streamlit/
│   └── config.toml                                 # Tema korporat Power BI Streamlit
├── app/
│   ├── assets/                                     # Logo vektor SVG & ikon OkupansiAI
│   │   ├── okupansiai_icon.png
│   │   └── okupansiai_logo.svg
│   └── streamlit_app.py                            # Dashboard interaktif OkupansiAI
├── data/
│   ├── raw/hotel_bookings.csv                      # Dataset sumber mentah (119.390 baris)
│   └── processed/hotel_bookings_cleaned.csv        # Dataset bersih bebas leakage (87.228 baris)
├── models/
│   ├── hotel_cancellation_pipeline.joblib          # Serving pipeline terkalibrasi (.joblib)
│   ├── hotel_cancellation_pipeline.pkl             # Artefak model pendamping (.pkl)
│   └── model_metrics.json                          # Metrik eksperimen Kaggle & runtime lokal
├── notebooks/
│   └── 01_Hotel_Cancellation_End_to_End_ML.ipynb   # Notebook lengkap dengan output eksekusi Kaggle
├── reports/
│   ├── figures/                                    # 7 visualisasi diagnostik 300 DPI
│   ├── Laporan_Teknis_UAS_ML_Hotel_Cancellation.md
│   └── Laporan_Teknis_UAS_ML_Hotel_Cancellation.docx
├── slides/
│   ├── assets/okupansiai_app_demo.png              # Tangkapan layar aplikasi prototipe
│   ├── Presentasi_OkupansiAI.html                  # Slide presentasi interaktif (1920x1080)
│   └── Presentasi_OkupansiAI.pdf                   # Ekspor slide widescreen PDF (12 halaman)
├── src/
│   ├── config.py                                   # Skema fitur, matriks biaya 4:1, & kamus label
│   ├── data_prep.py                                # Eliminasi leakage, deduplikasi, & 6 fitur domain
│   ├── modeling.py                                 # Pipeline ColumnTransformer, CV, tuning, & kalibrasi
│   ├── explainability.py                           # Penjelasan fitur lokal & simulator retensi What-If
│   ├── train_pipeline.py                           # Skrip pelatihan & sinkronisasi serving model lokal
│   └── build_report.py                             # Generator otomatis Laporan Resmi MD & DOCX (APA 7th)
├── tests/
│   └── test_pipeline.py                            # Automated unit & integration tests (4 pengujian pytest)
├── .gitignore
├── requirements.txt                                # Dependensi runtime aplikasi
└── requirements-dev.txt                            # Dependensi penuh riset, Kaggle/XGBoost/SHAP, & DOCX
```

---

### 8. Instalasi, Reproduksibilitas, & Pengujian Otomatis

#### Menjalankan Aplikasi Prototipe secara Lokal
```bash
# 1. Klon repositori dan masuk ke direktori proyek
git clone https://github.com/andytridiyanto/hotel-cancellation-prediction.git
cd hotel-cancellation-prediction

# 2. (Disarankan) Buat virtual environment Python 3.11
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# 3. Instal dependensi runtime aplikasi
pip install -r requirements.txt

# 4. Jalankan dashboard OkupansiAI
streamlit run app/streamlit_app.py
```

#### Menjalankan Pipeline Pelatihan, Pengujian, & Generator Laporan
```bash
# Instal seluruh dependensi riset dan pengujian
pip install -r requirements-dev.txt

# Jalankan 4 pengujian otomatis (leakage removal, split/fitur, model artifact, & XAI)
python -m pytest tests/test_pipeline.py -v

# (Opsional) Latih ulang dan sinkronkan model serving lokal
python -m src.train_pipeline

# Bangun ulang Laporan Resmi (.md & .docx) dari model_metrics.json
python -m src.build_report
```

---

### 9. Strategi Branching Git (`main` & `dev`)
- **`main`**: Branch rilis stabil (*production-ready*) berisi kode sumber teruji, artefak model terkalibrasi, slide presentasi, dan laporan resmi.
- **`dev`**: Branch pengembangan & integrasi pembaruan fitur atau ekspansi dokumentasi sebelum digabungkan (*merge*) ke `main`.

---

### 10. Atribusi Akademik & Referensi Ilmiah Utama
- **Penulis / Peneliti:** Andi Tridiyanto (`NIM: 221240001331`)
- **Mata Kuliah:** Machine Learning — **UNISNU Jepara**
- **Dataset:** *Hotel Booking Demand Dataset* ([jessemostipak/hotel-booking-demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand); António, de Almeida, & Nunes, 2019, *Data in Brief*)
- **Referensi Kunci:** António et al. (2017, 2019a, 2019b); Breiman (2001) *Random Forests*; Chen & Guestrin (2016) *XGBoost*; Elkan (2001) *Cost-Sensitive Learning*; Ke et al. (2017) *LightGBM*; Lundberg & Lee (2017) *SHAP*; Morales & Wang (2010) *Cancellation Forecasting*; Niculescu-Mizil & Caruana (2005) *Isotonic Calibration*; Sánchez-Medina & C-Sánchez (2020); Talluri & van Ryzin (2004) *Revenue Management*.

---

## English

### 1. Executive Summary & Real-World Problem
**OkupansiAI** is an end-to-end Machine Learning decision-support system for **Hospitality Revenue Management**—spanning forensic raw-data auditing, strict post-outcome leakage elimination, domain feature engineering, 6-model 5-fold stratified benchmarking, isotonic probability calibration, cost-sensitive decision thresholding, SHAP explainability, and a **Power BI-styled Streamlit** dashboard tailored for layperson hotel staff.

In modern OTA-driven hospitality operations, unexpected booking cancellations create asymmetric financial risks:
- **Unsold Room-Night Spoilage (*False Negative*):** Failing to anticipate a cancellation leaves perishable room inventory empty near check-in (modeled at a conservative cost ratio of $\text{FN}:\text{FP} = 4:1$).
- **Retention Friction & Guest Overhead (*False Positive*):** Over-intervening on committed guests incurs unnecessary staff effort and guest friction.

---

### 2. Leakage Elimination, Feature Engineering, & Hospitality Risk Signals
- **Forensic Audit (`119,390` $\rightarrow$ `87,228` clean rows):** Permanently dropped post-event target leakage columns (`reservation_status`, `reservation_status_date`), converted sparse IDs (`agent` `13.69%` missing, `company` `94.31%` missing) into binary channel indicators (`has_agent`, `has_company`), dropped non-generalizing `arrival_date_year`, deduplicated `31,994` identical records prior to splitting, and removed `166` zero-guest anomalies plus `2` invalid ADR records.
- **Stratified Split (`80:20`):** `69,782` training / `17,446` hold-out test bookings preserving `27.52%` cancellation prevalence.
- **Six Engineered Domain Features:** `total_nights`, `total_guests`, `estimated_revenue`, `prior_cancel_ratio`, `weekend_ratio`, and `is_room_reassigned`.
- **Observed Domain Patterns:** *City Hotel* bookings cancel at `30.10%` vs *Resort Hotel* at `23.48%`; *Online TA* bookings cancel at `35.38%` vs *Direct* (`14.75%`) and *Corporate* (`12.12%`); canceled bookings exhibit more than double the median `lead_time` (`80` vs `38` days).

---

### 3. Model Card & Verified Hold-Out Evaluation

| Model / Scenario | Validation Scope | ROC-AUC | PR-AUC | Brier Score | Accuracy | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Champion)** | 5-Fold Stratified CV (`n=69,782`) | **0.9034** | **0.7841** | **0.1257** | — | **0.7115** |
| HistGradientBoosting | 5-Fold Stratified CV (`n=69,782`) | 0.9012 | 0.7786 | 0.1284 | — | 0.7063 |
| XGBoost | 5-Fold Stratified CV (`n=69,782`) | 0.8988 | 0.7750 | 0.1314 | — | 0.7032 |
| **Champion Hold-Out (`thr=0.40`)** | Out-of-Sample Test (`n=17,446`) | **0.9113** | **0.7975** | **0.1060** | **84.51%** | **73.15%** |
| Cost-Optimal (`thr=0.21`, 4:1) | Out-of-Sample Test (`n=17,446`) | 0.9113 | 0.7975 | 0.1060 | 78.52% | 69.94% |
| Pre-Allocation Ablation | Hold-Out w/o `deposit` & `assigned_room` | 0.8920 | 0.7580 | 0.1171 | 83.02% | 66.36% |
| Local Serving Runtime (`HistGB`) | Cross-Platform `.joblib`/`.pkl` (`thr=0.41`) | 0.9060 | 0.7861 | 0.1092 | 84.18% | 72.32% |

- **Revenue Protection Impact:** Operating at the cost-optimal threshold (`0.21`) captures **`90.80%`** of actual cancellations and cuts simulated spoilage/intervention cost by **`73.58%`** (`19,208` units under no-action down to `5,074` units).
- **Simulated Case Verification:** Low-risk booking **`0.00%`**, borderline OTA booking **`81.87%`**, high-risk booking **`100.00%`**.

---

### 4. Prototype Features, Reproducibility, & Testing

- **OkupansiAI Dashboard (`app/streamlit_app.py`):** Enterprise Power BI-inspired interface (zero emojis) offering automatic **IDR $\leftrightarrow$ EUR** currency scaling, single-reservation risk scoring with local feature attributions, an interactive **What-If** retention policy simulator, and batch CSV arrival-list portfolio analytics.
- **Quick Start & Verification:**
  ```bash
  git clone https://github.com/andytridiyanto/hotel-cancellation-prediction.git
  cd hotel-cancellation-prediction
  pip install -r requirements-dev.txt
  python -m pytest tests/test_pipeline.py -v
  python -m src.build_report
  streamlit run app/streamlit_app.py
  ```
- **Branches:** `main` (stable release) and `dev` (development integration).
- **Academic Attribution:** Andi Tridiyanto (`NIM: 221240001331`) — Machine Learning, UNISNU Jepara.
