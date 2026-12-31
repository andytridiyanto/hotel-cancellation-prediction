# Laporan Mini Capstone Project — Sistem Prediksi Pembatalan Reservasi Hotel & Proteksi Pendapatan (*OkupansiAI*) Berbasis Machine Learning

**Ujian Akhir Semester (UAS) — Mata Kuliah Machine Learning**  
**Tema:** Business & Hospitality Revenue Management — Prediksi Pembatalan Reservasi  
**Jenis Permasalahan:** *Supervised Binary Classification*  
**Penulis / Peneliti:** Andi Tridiyanto  
**NIM:** 221240001331  
**Institusi:** UNISNU Jepara  
**Dataset Sumber:** *Hotel Booking Demand Dataset* (`jessemostipak/hotel-booking-demand`, $N = 119,390$ reservasi)  
**Lingkungan Eksperimen:** Kaggle Notebook (`afrizalilzamunadhif/uas-ml-hotel-cancellation-andi`) & Prototipe Streamlit (`OkupansiAI`)

---

## Abstrak

Ketidakpastian akibat pembatalan reservasi kamar secara mendadak menimbulkan kerugian inventori kamar tidak terjual (*room-night spoilage*) dalam *Hospitality Revenue Management*. Penelitian ini membangun pipeline Machine Learning *end-to-end* bebas *target leakage* dari *Hotel Booking Demand Dataset* ($N = 119,390$ reservasi; 32 kolom) melalui eliminasi mutlak fitur pasca-kejadian (`reservation_status`, `reservation_status_date`), pembersihan duplikat dan anomali tarif ($N_{\text{clean}} = 87,228$), penerapan `RobustScaler` khusus model linier `Logistic Regression`, rekayasa enam fitur domain perhotelan, serta komparasi enam keluarga algoritma klasifikasi via *5-Fold Stratified Cross-Validation*. Model terbaik **LightGBM** setelah *tuning* dan kalibrasi isotonik meraih **ROC-AUC uji 0,9113**, **PR-AUC 0,7975**, **Brier Score 0,1060**, **Akurasi 84,51%**, serta **F1-Score 73,15%** pada ambang $\tau = 0,40$. Optimasi ambang keputusan berbasis matriks biaya ($\text{FN}:\text{FP} = 4:1$ pada $\tau = 0,21$) menekan kerugian hingga **73,58%**, sementara studi ablasi *Pre-Allocation* tetap mencapai **ROC-AUC 0,8920**. Solusi dideploy sebagai prototipe dashboard bergaya Power BI (**OkupansiAI**) lengkap dengan konversi **IDR ↔ EUR**, penjelasan **SHAP**, dan simulator *What-If*.

---

## Ringkasan Eksekutif

| Indikator Utama | Hasil Eksperimen | Keterangan |
| :--- | :---: | :--- |
| **Observasi Mentah → Bersih** | **119,390 → 87,228** | 31,994 duplikat, 166 0-tamu, & 2 ADR anomali dihapus; kolom bocor dibuang |
| **Pembagian Data (*Stratified 80:20*)** | **69,782 Latih / 17,446 Uji** | Rasio pembatalan identik 27,52% pasca-pembersihan |
| **Algoritma Terbaik (Kaggle)** | **LightGBM** | 5-Fold CV ROC-AUC **0,9057** |
| **Performa Uji (ROC-AUC / PR-AUC)** | **0,9113 / 0,7975** | Brier Score terkalibrasi **0,1060** |
| **Performa Uji (Threshold F1 = 0,40)** | **F1 73,15% / Akurasi 84,51%** | Precision 69,96%, Recall 76,63% |
| **Dampak Bisnis (*Cost Reduction*)** | **Turun 73,58%** | Biaya kerugian turun dari 19,208 menjadi 5,074 unit |

---

## BAB I — Pendahuluan

### 1.1 Latar Belakang dan Urgensi Permasalahan
Kamar hotel merupakan inventori tidak tahan lama (*perishable inventory*): setiap kamar kosong pada suatu malam berarti hilangnya pendapatan permanen (António et al., 2017). Kebijakan operasional statis—seperti *blanket overbooking* atau deposit seragam—menimbulkan dua kerugian asimetris (Elkan, 2001):
1. **Kerugian Kamar Kosong (*Room-Night Spoilage / False Negative*):** Gagal mendeteksi pembatalan membuat hotel kehilangan tarif harian kamar (*ADR*) karena terlambat membuka inventori kembali (bobot biaya $\text{FN} : \text{FP} = 4 : 1$).
2. **Gangguan Pengalaman Tamu (*False Positive*):** Memberlakukan syarat deposit ketat atau konfirmasi berulang pada tamu loyal yang sebenarnya hadir (*check-out*).

### 1.2 Perumusan Masalah dan Jenis Permasalahan Machine Learning
Permasalahan dirumuskan sebagai tugas ***Supervised Binary Classification***: memprediksi probabilitas pembatalan (`is_canceled = 1`) dibandingkan hadir (`is_canceled = 0`) menggunakan fitur pra-kedatangan bebas *target leakage*, lalu mengoptimalkan ambang intervensi berdasarkan biaya kamar kosong versus biaya retensi.

### 1.3 Tujuan dan Manfaat
- Menghapus kolom bocor pasca-kejadian, membersihkan duplikat dan anomali tarif, serta merancang fitur domain perhotelan bebas *leakage*.
- Membandingkan enam algoritma klasifikasi (*melebihi syarat minimal dua algoritma*), menerapkan kalibrasi isotonik, dan membuktikan akurasi uji secara matematis dari Confusion Matrix.
- Menghadirkan prototipe dashboard eksekutif ala **Power BI (`OkupansiAI`)** dalam **Streamlit** (konversi **IDR ↔ EUR**, SHAP, *What-If*, *Batch CSV*) yang siap didemonstrasikan saat ujian.

---

## BAB II — Landasan Teori dan Studi Literatur

### 2.1 Formulasi Masalah Klasifikasi Biner Terawasi (*Supervised Binary Classification*)
Prediksi pembatalan reservasi kamar hotel dimodelkan sebagai masalah klasifikasi biner terawasi pada himpunan $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, dengan $\mathbf{x}_i \in \mathbb{R}^d$ merepresentasikan fitur pra-kedatangan (*lead time*, ADR, segmen pasar, kebijakan deposit, permintaan khusus, serta histori tamu) dan $y_i \in \{0, 1\}$ (`0` = *Check-Out / Hadir*, `1` = *Dibatalkan*). Tujuan pemodelan adalah mempelajari fungsi hipotesis $h_\theta(\mathbf{x}) = \hat{P}(y = 1 \mid \mathbf{x})$ melalui *Empirical Risk Minimization* terregularisasi (Bishop, 2006; Hastie et al., 2009):

$$\min_{\theta} \frac{1}{N} \sum_{i=1}^{N} \ell\big(y_i, h_\theta(\mathbf{x}_i)\big) + \Omega(\theta)$$

### 2.2 Karakteristik Teoretis Enam Keluarga Algoritma Klasifikasi
1. **Regresi Logistik (*Logistic Regression*):**  
   Memodelkan *log-odds* pembatalan sebagai fungsi linier $\eta = \mathbf{w}^T\mathbf{x} + b$ yang dipetakan melalui **Sigmoid** (Hosmer et al., 2013):
   $$\hat{p}(\mathbf{x}) = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$
   Estimasi bobot meminimalkan **Binary Cross-Entropy (Log-Loss)** berpenalti $L_2$ (Bishop, 2006), sehingga memerlukan penskalaan numerik (`RobustScaler`):
   $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \Big] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$

2. **Pohon Keputusan (*Decision Tree / CART*):**  
   Melakukan partisi rekursif ortogonal ruang fitur dengan memaksimalkan pengurangan **Gini Impurity** atau **Shannon Entropy** (Breiman et al., 1984):
   $$\text{Gini}(t) = 1 - \sum_{c \in \{0,1\}} p_c^2, \qquad H(t) = -\sum_{c \in \{0,1\}} p_c \log_2(p_c)$$
   Meski mudah ditafsirkan dan invarian terhadap skala, pohon tunggal ber**varians tinggi (*high variance*)** dan rentan *overfitting* pada variabel berkardinalitas tinggi seperti `country` (Hastie et al., 2009).

3. **Random Forest (*Bagging Ensemble*):**  
   Menggabungkan $B$ pohon terpisah via **Bootstrap Aggregating** dan *random feature subspacing* ($m \approx \sqrt{d}$) untuk memangkas varians menjadi (Breiman, 2001):
   $$\text{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})\right) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2$$

4. **Gradient Boosting Decision Trees (`HistGradientBoosting`, `XGBoost`, `LightGBM`):**  
   Membangun pohon secara **sekuensial dan aditif** $F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x})$ untuk mereduksi **bias** dengan menghampiri gradien negatif fungsi kerugian (Friedman, 2001):
   - **XGBoost:** Mengoptimalkan **ekspansi Taylor orde kedua** ($g_i$ & Hessian $h_i$) disertai penalti jumlah daun $\gamma T$ dan bobot daun $L_2$ (Chen & Guestrin, 2016):
     $$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i h_t(\mathbf{x}_i) + \frac{1}{2} h_i h_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \qquad w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$$
   - **HistGradientBoosting (`scikit-learn`):** Menggunakan diskretisasi *histogram binning* ($\le 255$ bins), memangkas kompleksitas ke $O(n_{\text{bins}})$ (Pedregosa et al., 2011).
   - **LightGBM:** Memadukan **Leaf-Wise (Best-First) Growth**, **GOSS**, dan **EFB** sehingga sangat akurat dan cepat pada > 87 ribu data reservasi (Ke et al., 2017).

### 2.3 Evaluasi Imbalanced, Kalibrasi Isotonik, *Cost-Sensitive Thresholding*, & SHAP
1. **Metrik Imbalanced (`ROC-AUC` & `PR-AUC`):** Pada proporsi pembatalan 27,52%, evaluasi dilengkapi **PR-AUC** yang lebih jujur terhadap lonjakan *False Positive* dibanding ROC semata (Saito & Rehmsmeier, 2015).
2. **Kalibrasi Isotonik (*PAVA*) & Brier Score:** Menyelaraskan probabilitas mentah *tree boosting* terhadap frekuensi empiris guna menurunkan **Brier Score** $\text{BS} = \frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2$ (Niculescu-Mizil & Caruana, 2005).
3. ***Cost-Sensitive Thresholding*:** Melatih model pada distribusi asli lalu menggeser ambang keputusan $\tau^*$ menurut aturan risiko Bayes dengan rasio biaya kamar kosong terhadap retensi $4:1$ (Elkan, 2001):
   $$\tau^* = \arg\min_{\tau \in (0,1)} \Big( 4 \cdot \text{FN}(\tau) + 1 \cdot \text{FP}(\tau) \Big)$$
4. **Explainable AI (*SHAP / TreeSHAP*):** Menjamin atribusi fitur aditif yang konsisten secara matematis berdasarkan nilai Shapley (Lundberg & Lee, 2017).

### 2.4 Studi Literatur Terkait & Matriks Penelitian Terdahulu
Riset prediksi pembatalan hotel berkembang pesat dari model ekonometrika parametrik ke sistem pendukung keputusan berbasis *machine learning*. António et al. (2017) membuktikan potensi klasifikasi ML dalam meredam ketidakpastian *net demand* hotel resor. Falk dan Vieru (2018) menganalisis determinan perilaku pembatalan tamu menggunakan model probit dan mengonfirmasi peran krusial `lead_time`, saluran *Online TA*, serta tarif kamar. António et al. (2019a) kemudian mendemonstrasikan keberhasilan penerapan sistem pendukung keputusan berbasis *AutoML* secara langsung di hotel nyata. Lebih lanjut, Sánchez-Medina dan C-Sánchez (2020) menunjukkan bahwa model ML tetap akurat menggunakan fitur pra-kedatangan ringkas yang mudah dikumpulkan staf operasional.

| Peneliti & Tahun | Domain / Dataset | Metode Utama | Temuan Kunci | Kesenjangan yang Dijawab Proyek Ini |
| :--- | :--- | :--- | :--- | :--- |
| António et al. (2017) | Dataset PMS hotel resor Portugal | Classification models (RF, DT, ANN, dll.) | Membuktikan ML mampu memprediksi pembatalan secara akurat untuk mengurangi ketidakpastian revenue. | Belum menekankan kalibrasi isotonik, optimasi biaya eksplisit, serta dashboard interaktif. |
| Falk & Vieru (2018) | Data pemesanan hotel individual skala besar | Model ekonometrika Probit | Mengungkap pengaruh signifikan lead_time, saluran OTA vs direct, dan harga kamar terhadap pembatalan. | Fokus pada inferensi parametrik linier-probit sehingga belum menangkap interaksi non-linier kompleks. |
| António et al. (2019a) | Implementasi langsung pada lingkungan hotel riil | Automated ML Decision Support System | Mencapai akurasi >84% dan AUC >0,88 secara real-time untuk mendukung manajemen overbooking. | Tidak membahas uji ablasi fitur deposit_type maupun penjelasan lokal SHAP per reservasi. |
| Sánchez-Medina & C-Sánchez (2020) | Data reservasi besar (PNR ringkas, 13 variabel) | Genetic-ANN, Random Forest, SVM | Menunjukkan efisiensi variabel pra-kedatangan ringkas yang mudah dikumpulkan staf hotel. | Belum menyertakan cost-sensitive thresholding berbasis rasio kerugian kamar kosong vs retensi. |
| Proyek Ini — OkupansiAI (2026) | Hotel Booking Demand (87.228 bersih, bebas leakage) | 6 Algoritma + LightGBM Tuned + Isotonic + Cost 4:1 + SHAP | ROC-AUC 0,9113, PR-AUC 0,7975, Brier 0,1060, reduksi biaya 73,58%, & ablasi pre-allocation 0,8920. | Melengkapi literatur dengan audit leakage ketat, bukti matematis Confusion Matrix, & UI Power BI IDR/EUR. |


---

## BAB III — Metodologi Penelitian

### 3.1 Pengumpulan dan Karakteristik Dataset
Penelitian menggunakan *Hotel Booking Demand Dataset* (`https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand`; António et al., 2019b) berisi **119,390 reservasi** dan **32 kolom** dari *City Hotel* dan *Resort Hotel*.

### 3.2 Pembersihan Data, Pencegahan *Leakage*, *Encoding*, dan Normalisasi
1. **Target Leakage Removal:** Kolom `reservation_status` (`Canceled`, `Check-Out`, `No-Show`) dan `reservation_status_date` baru muncul pasca-kejadian sehingga **dihapus mutlak**.
2. **Temporal Overfitting & Data Cleaning:** Kolom `arrival_date_year` serta ID mentah `agent` (kosong 13,69%) dan `company` (kosong 94.31%) dibuang lalu diringkas menjadi `has_agent` dan `has_company`. Selain itu dihapus **31,994 duplikat identik**, **166 baris nol tamu**, dan **2 baris ADR anomali** (`adr < 0` atau `adr > 1000`), menyisakan **87,228 baris bersih**.
3. **Missing Value Handling & Encoding:** Nilai hilang numerik diimputasi dengan median khusus data latih; fitur kategorikal diimputasi modus lalu dikodekan dengan `OneHotEncoder(handle_unknown="ignore", max_categories=15, sparse_output=False)` agar variabel berkardinalitas tinggi seperti `country` tetap terkendali (Pedregosa et al., 2011).
4. **Normalization / Standardization (`RobustScaler` Selektif):** Dalam `src/modeling.py`, **`RobustScaler`** diterapkan **khusus pada `Logistic Regression`** (`scale_numeric=True`) agar penalti $L_2$ tidak didominasi fitur berskala besar seperti `lead_time`, sedangkan lima model berbasis pohon tidak membutuhkan penskalaan (`scale_numeric=False`) (Hastie et al., 2009).

### 3.3 Exploratory Data Analysis (EDA)

#### A. Statistik Deskriptif Fitur Numerik Data Bersih ($N_{\text{clean}} = 87,228$)

| Fitur Numerik | N Valid | Mean | Std. Dev | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lead_time` | 87,228 | 79,97 | 86,06 | 0,00 | 11,00 | 49,00 | 125,00 | 737,00 |
| `adr` | 87,228 | 106,46 | 51,88 | 0,00 | 72,25 | 98,20 | 134,10 | 510,00 |
| `total_of_special_requests` | 87,228 | 0,70 | 0,83 | 0,00 | 0,00 | 0,00 | 1,00 | 5,00 |
| `stays_in_weekend_nights` | 87,228 | 1,00 | 1,03 | 0,00 | 0,00 | 1,00 | 2,00 | 19,00 |
| `stays_in_week_nights` | 87,228 | 2,62 | 2,04 | 0,00 | 1,00 | 2,00 | 4,00 | 50,00 |
| `adults` | 87,228 | 1,88 | 0,62 | 0,00 | 2,00 | 2,00 | 2,00 | 55,00 |
| `previous_cancellations` | 87,228 | 0,03 | 0,37 | 0,00 | 0,00 | 0,00 | 0,00 | 26,00 |
| `booking_changes` | 87,228 | 0,27 | 0,71 | 0,00 | 0,00 | 0,00 | 0,00 | 18,00 |
| `required_car_parking_spaces` | 87,228 | 0,08 | 0,28 | 0,00 | 0,00 | 0,00 | 0,00 | 8,00 |

Fitur `lead_time` sangat condong kanan (*mean* 79,97 hari vs *median* 49,0 hari; maks 737 hari), sedangkan `adr` berpusat pada rata-rata EUR 106,46 (*median* EUR 98,20).

#### B. Segmentasi Pembatalan Kategorikal Domain

| Atribut Domain | Kategori | Jumlah (N) | Pangsa Data | Kasus Batal | Tingkat Pembatalan |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Jenis Properti Hotel | `City Hotel` | 53,273 | 61,07% | 16,034 | **30,10%** |
| Jenis Properti Hotel | `Resort Hotel` | 33,955 | 38,93% | 7,974 | **23,48%** |
| Kebijakan Deposit | `No Deposit` | 86,084 | 98,69% | 23,000 | **26,72%** |
| Kebijakan Deposit | `Non Refund` | 1,037 | 1,19% | 982 | **94,70%** |
| Kebijakan Deposit | `Refundable` | 107 | 0,12% | 26 | **24,30%** |
| Segmen Pasar Pemesanan | `Online TA` | 51,553 | 59,10% | 18,242 | **35,38%** |
| Segmen Pasar Pemesanan | `Offline TA/TO` | 13,854 | 15,88% | 2,056 | **14,84%** |
| Segmen Pasar Pemesanan | `Direct` | 11,780 | 13,50% | 1,737 | **14,75%** |
| Segmen Pasar Pemesanan | `Groups` | 4,921 | 5,64% | 1,332 | **27,07%** |
| Segmen Pasar Pemesanan | `Corporate` | 4,200 | 4,81% | 509 | **12,12%** |
| Segmen Pasar Pemesanan | `Complementary` | 692 | 0,79% | 85 | **12,28%** |
| Segmen Pasar Pemesanan | `Aviation` | 226 | 0,26% | 45 | **19,91%** |
| Segmen Pasar Pemesanan | `Undefined` | 2 | 0,00% | 2 | **100,00%** |
| Kategori Tamu | `Transient` | 71,861 | 82,38% | 21,660 | **30,14%** |
| Kategori Tamu | `Transient-Party` | 11,691 | 13,40% | 1,783 | **15,25%** |
| Kategori Tamu | `Contract` | 3,135 | 3,59% | 512 | **16,33%** |
| Kategori Tamu | `Group` | 541 | 0,62% | 53 | **9,80%** |

Perhatikan bahwa `Online TA` mencatat tingkat batal **35,38%** (lebih dari dua kali lipat `Direct` **14,75%**), sedangkan `Non Refund` (**94,70%**) mencerminkan pencatatan transaksi blok grup PMS Portugal (António et al., 2019b)—memperkuat urgensi uji ablasi *Pre-Allocation*.

![Audit Data Mentah Perhotelan](figures/fig1_raw_data_audit.png)
*Gambar 1. Distribusi target pembatalan pada data mentah, deteksi anomali ADR ekstrem, dan sebaran lead time.*

![Pola Pembatalan Domain Perhotelan](figures/fig2_hospitality_patterns.png)
*Gambar 2. Tingkat pembatalan aktual berdasarkan Kebijakan Deposit dan Segmen Pasar.*

### 3.4 *Feature Engineering* Domain Perhotelan
Enam fitur deterministik ditambahkan di `src/data_prep.py`:
1. `total_nights` $= \text{stays\_in\_weekend\_nights} + \text{stays\_in\_week\_nights}$
2. `total_guests` $= \text{adults} + \text{children} + \text{babies}$
3. `estimated_revenue` $= \text{adr} \times \text{total\_nights}$
4. `prior_cancel_ratio` $= \text{previous\_cancellations} / \max(\text{previous\_cancellations} + \text{previous\_bookings\_not\_canceled}, 1)$
5. `weekend_ratio` $= \text{stays\_in\_weekend\_nights} / \max(\text{total\_nights}, 1)$
6. `is_room_reassigned` $= \mathbb{I}(\text{reserved\_room\_type} \neq \text{assigned\_room\_type})$

### 3.5 Prosedur Pembagian Data (*Stratified 80:20*) dan Validasi Silang

| Subset Data | Total Baris | Kelas `0` (Tidak Batal) | Kelas `1` (Batal) | Proporsi Pembatalan |
| :--- | :---: | :---: | :---: | :---: |
| Data Bersih (*Clean*) | 87,228 | 63,220 | 24,008 | 27,52% |
| Data Latih (*Training 80%*) | 69,782 | 50,576 | 19,206 | 27,52% |
| **Data Uji (*Testing 20%*)** | **17,446** | **12,644** | **4,802** | **27,52%** |

---

## BAB IV — Implementasi dan Eksperimen

### 4.1 Lingkungan Pengembangan dan Konfigurasi Pipeline
Eksperimen dijalankan di **Kaggle Notebook Cloud** (`afrizalilzamunadhif/uas-ml-hotel-cancellation-andi`) menggunakan `ColumnTransformer` + `Pipeline` `scikit-learn` dan *5-Fold Stratified CV* eksklusif pada `69.782` data latih.

### 4.2 Pelatihan 6 Algoritma & Hyperparameter Optimal (`RandomizedSearchCV`)
Model terbaik **LightGBM** hasil penyetelan mencapai **CV ROC-AUC 0,9057** dengan konfigurasi parameter optimal berikut:

| Hyperparameter LightGBM | Nilai Optimal Terpilih | Peran Penyeimbangan Bias–Variance |
| :--- | :---: | :--- |
| `subsample` | `0.85` | Fraksi sampel acak per iterasi pohon untuk menekan korelasi error dan overfitting |
| `num_leaves` | `95` | Kapasitas maksimum simpul daun per pohon (strategi Leaf-Wise LightGBM) |
| `n_estimators` | `600` | Jumlah iterasi boosting aditif sekuensial |
| `min_child_samples` | `35` | Minimum sampel dalam satu daun guna menghindari pemecahan simpul berisiko noise |
| `learning_rate` | `0.04` | Faktor penyusutan (shrinkage nu) kontribusi pohon per iterasi untuk konvergensi halus |
| `colsample_bytree` | `0.9` | Fraksi acak fitur per pohon untuk meningkatkan keragaman ensemble |

### 4.3 Implementasi Kalibrasi, Thresholding, dan Prototipe `OkupansiAI`
Setelah kalibrasi isotonik (`cv=5`), model diintegrasikan ke dalam aplikasi web **Streamlit** (`app/streamlit_app.py`) berdesain dashboard eksekutif ala **Power BI** (tanpa emoji, logo `okupansiai_logo.svg`, konversi **IDR ↔ EUR**, *Bullet Risk Gauge*, **Simulator Kebijakan Retensi What-If**, dan *Batch CSV Portfolio Analytics*). Demi stabilitas lintas-platform di Windows dan *container* cloud, *serving bundle* lokal (`models/hotel_cancellation_pipeline.joblib` & salinan `.pkl`) menggunakan `HistGradientBoostingClassifier` + *Isotonic Calibration* (**ROC-AUC 0,9060**, **PR-AUC 0,7861**, **Akurasi 84,18%** pada $\tau = 0,41$).

---

## BAB V — Hasil, Evaluasi, dan Pembahasan

### 5.1 Perbandingan Kinerja 6 Algoritma (5-Fold Stratified CV)

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | CV Precision | CV Recall | CV Brier | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM | 0,9034 ± 0,0037 | 0,7841 ± 0,0069 | 0,7115 | 0,6227 | 0,8298 | 0,1257 | 16.58s |
| HistGradientBoosting | 0,9012 ± 0,0034 | 0,7786 ± 0,0058 | 0,7063 | 0,6136 | 0,8321 | 0,1284 | 45.46s |
| XGBoost | 0,8988 ± 0,0038 | 0,7750 ± 0,0063 | 0,7032 | 0,6083 | 0,8334 | 0,1314 | 20.19s |
| Random Forest | 0,8871 ± 0,0050 | 0,7508 ± 0,0088 | 0,6765 | 0,5619 | 0,8499 | 0,1398 | 46.43s |
| Decision Tree | 0,8582 ± 0,0047 | 0,6471 ± 0,0087 | 0,6345 | 0,4941 | 0,8865 | 0,1579 | 8.09s |
| Logistic Regression | 0,8440 ± 0,0052 | 0,6768 ± 0,0068 | 0,6328 | 0,5261 | 0,7939 | 0,1648 | 51.77s |

**LightGBM** unggul pada seluruh metrik peringkat (`ROC-AUC 0,9034 ± 0,0037`, `PR-AUC 0,7841`, `Brier 0,1257`) sekaligus hampir 3x lebih cepat (`16,58s`) dibandingkan `HistGradientBoosting` (`45,46s`) dan `Random Forest` (`46,43s`), menegaskan keunggulan pertumbuhan *Leaf-Wise* dan *GOSS* pada data reservasi skala besar (Ke et al., 2017).

![Benchmark 6 Model 5-Fold CV](figures/fig3_cv_model_benchmark.png)
*Gambar 3. Perbandingan skor 5-Fold CV ROC-AUC dan PR-AUC antar enam algoritma.*

### 5.2 Evaluasi Data Uji (*Hold-Out*) & Pembuktian Matematis 3 Threshold

| Skenario Ambang Batas | Threshold | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Standar | 0,50 | 0,9113 | 0,7975 | 0,1060 | 84,72% | 74,80% | 67,12% | 70,75% |
| **Optimal F1-Score** | **0,40** | **0,9113** | **0,7975** | **0,1060** | **84,51%** | **69,96%** | **76,63%** | **73,15%** |
| Optimal Biaya Bisnis ($4:1$) | 0,21 | 0,9113 | 0,7975 | 0,1060 | 78,52% | 56,87% | 90,80% | 69,94% |

#### Confusion Matrix Data Uji pada Ambang Optimal F1 ($\tau = 0,40$, $N = 17,446$)

| Aktual \ Prediksi Model | Prediksi `0` (Tidak Batal) | Prediksi `1` (Batal) | Total Aktual |
| :--- | :---: | :---: | :---: |
| **Aktual `0` (Datang / Check-Out)** | **TN = 11,064** | **FP = 1,580** | 12,644 |
| **Aktual `1` (Batal)** | **FN = 1,122** | **TP = 3,680** | 4,802 |
| **Total Prediksi** | 12,186 | 5,260 | **N = 17,446** |

**Pembuktian Matematis Langkah demi Langkah ($\tau = 0,40$):**
1. $$\text{Accuracy} = \frac{TP + TN}{N} = \frac{3,680 + 11,064}{17,446} = \frac{14,744}{17,446} = 0,845122 \; (84,51\%) \quad [\text{sklearn: } 84,51\%]$$
2. $$\text{Precision} = \frac{TP}{TP + FP} = \frac{3,680}{3,680 + 1,580} = \frac{3,680}{5,260} = 0,699620 \; (69,96\%) \quad [\text{sklearn: } 69,96\%]$$
3. $$\text{Recall} = \frac{TP}{TP + FN} = \frac{3,680}{3,680 + 1,122} = \frac{3,680}{4,802} = 0,766347 \; (76,63\%) \quad [\text{sklearn: } 76,63\%]$$
4. $$\text{Specificity} = \frac{TN}{TN + FP} = \frac{11,064}{12,644} = 0,875040 \; (87,50\%)$$
5. $$F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times 0,699620 \times 0,766347}{0,699620 + 0,766347} = 0,731465 \; (73,15\%) \quad [\text{sklearn: } 73,15\%]$$

**Verifikasi Ambang Standar ($0,50$) & Optimal Biaya Bisnis ($0,21$):**
- **$\tau = 0,50$:** `TN=11,558, FP=1,086, FN=1,579, TP=3,223` $\Rightarrow$ Akurasi **84,72%**, Precision **74,80%**, Recall **67,12%**, F1 **70,75%**, Biaya **7,402 unit**.
- **$\tau = 0,21$ (Cost 4:1):** `TN=9,338, FP=3,306, FN=442, TP=4,360` $\Rightarrow$ Akurasi **78,52%**, Precision **56,87%**, Recall **90,80%**, Specificity **73,85%**, F1 **69,94%**, Biaya $4(442) + 1(3,306) =$ **5,074 unit**.

Seluruh hasil manual **identik 100% (`0,0000` selisih)** dengan keluaran `scikit-learn`.

![Diagnostik Evaluasi Data Uji](figures/fig4_test_diagnostics.png)
*Gambar 4. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix uji.*

![Optimasi Threshold Biaya Bisnis](figures/fig5_threshold_cost_optimization.png)
*Gambar 5. Optimasi decision threshold berbasis biaya kamar kosong vs biaya intervensi.*

### 5.3 Analisis Kesalahan, Dampak Finansial, & Studi Ablasi *Pre-Allocation*
- **Error Analysis & Penghematan Biaya (`-73,58%`):** Menggeser threshold ke `0,21` menekan pembatalan lolos (*FN*) lebih dari separuhnya (dari 1,122 ke **442**, **Recall 90,80%**), menurunkan beban biaya dari **19,208** unit (*no action*) menjadi **5,074** unit (Elkan, 2001).
- **Studi Ablasi *Pre-Allocation* (Tanpa `deposit_type` & `assigned_room_type`):** Model tetap meraih **ROC-AUC uji 0,8920**, **PR-AUC 0,7580**, **Brier 0,1171**, **Akurasi 83,02%**, dan **F1 66,36%** (`TN=11,562, FP=1,082, FN=1,880, TP=2,922`).

### 5.4 Interpretabilitas Global & Lokal (*Explainable AI / TreeSHAP*)

| Peringkat | Fitur / Atribut | Mean Absolute SHAP / Importance |
| :---: | :--- | :---: |
| 1 | `required_car_parking_spaces` | 0,85348 |
| 2 | `country_PRT` | 0,81970 |
| 3 | `lead_time` | 0,52195 |
| 4 | `market_segment_Online TA` | 0,51848 |
| 5 | `total_of_special_requests` | 0,42252 |
| 6 | `is_room_reassigned` | 0,36256 |
| 7 | `adr` | 0,34026 |
| 8 | `market_segment_Offline TA/TO` | 0,26070 |
| 9 | `booking_changes` | 0,19071 |
| 10 | `arrival_date_week_number` | 0,17616 |

Fitur `required_car_parking_spaces` (`0,85348`), `country_PRT` (`0,81970`), `lead_time` (`0,52195`), dan `market_segment_Online TA` (`0,51848`) menjadi kontributor terbesar (Lundberg & Lee, 2017). Pengujian 3 studi kasus menghasilkan probabilitas batal: **Risiko Rendah = 0,00%**, **Perbatasan = 81,87%**, dan **Risiko Tinggi = 100,00%**.

![Kepentingan Fitur Global](figures/fig6_feature_importance.png)
*Gambar 6. Peringkat 12 fitur paling berpengaruh pada risiko pembatalan hotel.*

![SHAP Beeswarm Plot](figures/fig7_shap_beeswarm.png)
*Gambar 7. SHAP Beeswarm Plot arah dan kekuatan pengaruh fitur terhadap pembatalan.*

### 5.5 Analisis Kelebihan, Kekurangan Model, & Potensi Penerapan Dunia Nyata
- **Kelebihan:** Bebas *target leakage* dan *temporal overfitting*, akurasi diskriminatif tinggi (ROC-AUC **0,9113**), terkalibrasi baik, transparan via TreeSHAP, serta siap pakai dalam antarmuka ala Power BI.
- **Kekurangan:** Data berasal dari dua properti hotel di Portugal dalam satuan Euro (António et al., 2019b) dan tidak menyertakan fitur eksternal seperti cuaca/event libur nasional.
- **Potensi Penerapan Dunia Nyata:** Integrasi dengan sistem PMS (*Property Management System*) untuk peringatan dini reservasi berisiko batal, optimasi kuota *overbooking* terukur, dan penyesuaian strategi retensi berbasis segmen pasar (António et al., 2019a; Sánchez-Medina & C-Sánchez, 2020).

---

## BAB VI — Kesimpulan dan Saran

### 6.1 Kesimpulan
1. **LightGBM** terpilih sebagai algoritma terbaik (**5-Fold CV ROC-AUC 0,9057**; *Test* **ROC-AUC 0,9113**, **PR-AUC 0,7975**, **Brier 0,1060**, **Akurasi 84,51%**, **F1 73,15%**), terverifikasi identik 100% melalui perhitungan manual Confusion Matrix.
2. Optimasi *cost-sensitive threshold* ($\text{FN}:\text{FP} = 4:1$) menekan potensi kerugian hingga **73,58%**, dan studi ablasi *Pre-Allocation* tetap mencapai **ROC-AUC 0,8920**.
3. Prototipe **OkupansiAI** siap didemonstrasikan saat ujian sebagai instrumen praktis proteksi pendapatan hotel.

### 6.2 Keterbatasan dan Saran Pengembangan
1. Melakukan *retraining* berkala dengan data PMS jaringan hotel di Indonesia serta memantau pergeseran musiman (*seasonal concept drift*).
2. Menambahkan fitur kalender libur nasional, indikator cuaca destinasi, dan elastisitas harga kompetitor (*competitor ADR*).
3. Menerapkan mekanisme *continuous learning* berbasis umpan balik resepsionis sebagaimana direkomendasikan António et al. (2019a).

---

## Daftar Pustaka

1. António, N., de Almeida, A., & Nunes, L. (2017). Predicting hotel booking cancellations to decrease uncertainty and increase revenue. Tourism & Management Studies, 13(2), 25-39.
2. António, N., de Almeida, A., & Nunes, L. (2019a). An automated machine learning based decision support system to predict hotel booking cancellations. Data Science Journal, 18(1), 32.
3. António, N., de Almeida, A., & Nunes, L. (2019b). Hotel booking demand datasets. Data in Brief, 22, 41-49.
4. Bishop, C. M. (2006). Pattern Recognition and Machine Learning. Springer.
5. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.
6. Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). Classification and Regression Trees. Wadsworth.
7. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785-794.
8. Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI), 973-978.
9. Falk, M., & Vieru, M. (2018). Modelling the cancellation behaviour of hotel guests. International Journal of Contemporary Hospitality Management, 30(10), 3100-3116.
10. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics, 29(5), 1189-1232.
11. Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning: Data Mining, Inference, and Prediction (2nd ed.). Springer.
12. Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (3rd ed.). John Wiley & Sons.
13. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.
14. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems (NeurIPS), 30.
15. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. Proceedings of the 22nd International Conference on Machine Learning (ICML), 625-632.
16. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
17. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE, 10(3), e0118432.
18. Sánchez-Medina, A. J., & C-Sánchez, E. (2020). Using machine learning and big data for efficient forecasting of hotel booking cancellations. International Journal of Hospitality Management, 89, 102546.
