# PREDIKSI PEMBATALAN RESERVASI HOTEL BERBASIS MACHINE LEARNING TERKALIBRASI DAN EXPLAINABLE AI

**LAPORAN MINI CAPSTONE PROJECT — Ujian Akhir Semester (UAS) Mata Kuliah Machine Learning**  
**Judul Proyek:** Sistem Proteksi Pendapatan Perhotelan OkupansiAI Berbasis Dashboard Power BI  
**Tema:** Business & Hospitality Revenue Management — Prediksi Pembatalan Reservasi Hotel  
**Jenis Permasalahan:** Supervised Binary Classification (Klasifikasi Biner Terawasi)  
**Penulis / Peneliti:** Andi Tridiyanto (`NIM: 221240001331`)  
**Program Studi / Institusi:** UNISNU Jepara  
**Dataset Sumber:** `jessemostipak/hotel-booking-demand (N = 119,390 reservasi)`  
**Lingkungan Eksperimen:** Kaggle Notebook (`afrizalilzamunadhif/uas-ml-hotel-cancellation-andi`) & Prototipe Streamlit  
**Tahun Akademik:** 2026

---

## ABSTRAK

Tingginya pembatalan reservasi kamar hotel akibat fleksibilitas saluran agen perjalanan daring (*Online Travel Agencies / OTA*) menimbulkan kerugian kamar kosong tak terjual (*room-night spoilage*) serta ketidaktepatan kebijakan deposit bagi pengelola properti perhotelan. Penelitian ini merancang sistem Machine Learning *end-to-end* pada *Hotel Booking Demand Dataset* (119,390 reservasi mentah; 32 atribut) melalui audit forensik ketat yang mengeliminasi atribut bocor pasca-kejadian (`reservation_status` dan `reservation_status_date`), mengonversi kolom `agent` dan `company` menjadi indikator kanal biner (`has_agent`, `has_company`), menghapus 31,994 baris duplikat identik, serta menyaring 166 reservasi tanpa tamu dan anomali tarif (`adr`), menghasilkan himpunan bersih berjumlah **87,228 reservasi unik** (prevalensi pembatalan 27,52%). Enam fitur operasional domain perhotelan direkayasa secara deterministik bersama `ColumnTransformer` berisikan penyandian `OneHotEncoder(max_categories=15)` dan penskalaan `RobustScaler` khusus untuk `Logistic Regression`. Komparasi enam algoritma via *5-Fold Stratified Cross-Validation* menempatkan **LightGBM** sebagai model terbaik (`CV ROC-AUC 0,9057` pasca-*tuning*). Setelah kalibrasi probabilitas isotonik, evaluasi *out-of-sample* ($N = 17,446$) mencapai **ROC-AUC 0,9113**, **PR-AUC 0,7975**, **Brier Score 0,1060**, serta **F1-Score 73,15%** dan **Akurasi 84,51%** pada ambang $\tau = 0,40$. Optimasi keputusan berbasis biaya asimetris $\text{FN}:\text{FP} = 4:1$ ($\tau = 0,21$) menangkap **90,80%** pembatalan aktual dan menekan ekspektasi biaya kerugian sebesar **73,58%**, sementara studi ablasi *Pre-Allocation* tetap meraih **ROC-AUC 0,8920**. Seluruh model dan atribusi **TreeSHAP** dikemas menjadi prototipe *dashboard* **OkupansiAI** bergaya *Power BI* berbahasa Indonesia dengan konversi **IDR ↔ EUR**.

**Kata Kunci:** Pembatalan Reservasi Hotel, *Revenue Management*, *Target Leakage*, *LightGBM*, Kalibrasi Isotonik, *Cost-Sensitive Thresholding*, *OkupansiAI*.

## ABSTRACT

High hotel booking cancellation rates driven by flexible Online Travel Agency (OTA) policies cause substantial room-night spoilage and revenue uncertainty across modern hospitality operations. This study constructs an end-to-end Machine Learning system using the *Hotel Booking Demand* dataset (119,390 raw bookings; 32 columns). Rigorous forensic auditing permanently dropped post-outcome target leakage features (`reservation_status`, `reservation_status_date`), transformed sparse identifiers (`agent`, `company`) into binary channel flags (`has_agent`, `has_company`), deduplicated 31,994 identical records, and filtered impossible zero-guest or extreme Average Daily Rate (ADR) outliers, leaving **87,228 clean bookings** (27.52% cancellation rate). Six hospitality domain features were engineered deterministically inside a leak-free `ColumnTransformer` pairing cardinality-bounded `OneHotEncoder(max_categories=15)` with selective `RobustScaler` for `Logistic Regression`. Across six classifiers evaluated via 5-Fold Stratified Cross-Validation, **LightGBM** achieved the highest performance (tuned CV ROC-AUC 0,9057). Following isotonic probability calibration, out-of-sample hold-out evaluation ($N = 17,446$) yielded **ROC-AUC 0,9113**, **PR-AUC 0,7975**, **Brier Score 0,1060**, and **F1-Score 73,15%** at $\tau = 0,40$. Cost-sensitive thresholding under a 4:1 spoilage-to-intervention loss ratio ($\tau = 0,21$) captured **90,80%** of true cancellations and reduced simulated expected spoilage cost by **73,58%**, while a pre-allocation ablation excluding `deposit_type` and `assigned_room_type` retained **ROC-AUC 0,8920**. The calibrated pipeline powers the **OkupansiAI** Power BI-styled Streamlit dashboard with automatic **IDR ↔ EUR** currency conversion and local TreeSHAP explanations.

**Keywords:** Hotel Cancellation Prediction, Hospitality Revenue Management, Target Leakage, *LightGBM*, Isotonic Calibration, *TreeSHAP*, *OkupansiAI*.

## RINGKASAN EKSEKUTIF

Tabel ringkasan eksekutif berikut menyajikan ikhtisar pencapaian utama proyek **OkupansiAI** dari tahap kurasi data pra-kedatangan hingga proteksi pendapatan pada data uji *out-of-sample*.

**Tabel 1. Ringkasan Eksekutif Indikator Kunci Kinerja dan Dampak Ekonomi OkupansiAI**

| Dimensi Evaluasi | Hasil Kuantitatif Terverifikasi | Keterangan Teknis & Operasional Hotel |
| :--- | :--- | :--- |
| Kurasi Data Mentah → Bersih | 119,390 → 87,228 baris | Drop `reservation_status*`, -31,994 duplikat, -166 0-tamu, -2 ADR anomali. |
| Pembagian Data (*Stratified 80:20*) | 69,782 Latih / 17,446 Uji | Prevalensi pembatalan terjaga identik 27,52% pada partisi latih & uji. |
| Algoritma Terbaik (*Kaggle Benchmark*) | LightGBM (*Tuned + Isotonic*) | 5-Fold CV ROC-AUC 0,9057 setelah penyetelan `RandomizedSearchCV`. |
| Performa Uji (*Rank & Calibration*) | ROC-AUC 0,9113 | PR-AUC 0,7975 | Brier Score 0,1060 memastikan kalibrasi probabilitas batal akurat. |
| Performa Uji (Threshold F1 = 0,40) | Akurasi 84,51% | F1 73,15% | Precision 69,96%, Recall 76,63%, Specificity 87,50%. |
| Proteksi Biaya (Cost 4:1, thr = 0,21) | Biaya Turun 73,58% | Menangkap 90,80% pembatalan; biaya turun dari 19,208 menjadi 5,074 unit. |
| Ketahanan Fitur (*Pre-Allocation*) | Ablasi ROC-AUC 0,8920 | Tetap sangat akurat tanpa `deposit_type` maupun `assigned_room_type`. |

## BAB I — Pendahuluan

### 1.1 Latar Belakang dan Urgensi Permasalahan

Industri perhotelan beroperasi di bawah kendala inventaris yang bersifat mudah hangus (*perishable inventory*): setiap kamar yang gagal terisi pada suatu malam tidak dapat disimpan untuk dijual keesokan harinya sehingga nilainya hilang permanen (*room-night spoilage*) (Talluri & van Ryzin, 2004). Dalam lanskap distribusi pariwisata kontemporer yang didominasi oleh agen perjalanan daring (*Online Travel Agencies / OTA*) dengan fasilitas pembatalan gratis (*free cancellation*), calon tamu kerap memesan kamar jauh-jauh hari lalu membatalkan secara sepihak menjelang tanggal kedatangan. Pada dataset *Hotel Booking Demand*, tingkat pembatalan mentah tercatat mencapai **37,04%** (atau **27,52%** setelah deduplikasi catatan identik), angka yang sangat menggerus kepastian arus kas serta stabilitas tingkat hunian (*occupancy rate*).

Tanpa dukungan prediksi berbasis data, manajer pendapatan hotel (*revenue manager*) dan staf *front-office* menghadapi dilema keputusan asimetris yang serupa dengan manajemen risiko layanan modern (Morales & Wang, 2010; António et al., 2017). Kesalahan tipe pertama berupa **kegagalan mengantisipasi pembatalan aktual (*False Negative*)**, yang memicu kamar kosong mendadak di hari-H, hilangnya pendapatan *Average Daily Rate (ADR)*, dan biaya operasional tenaga kerja yang sudah disiapkan. Sebaliknya, kesalahan tipe kedua berupa **alarm palsu terhadap tamu loyal yang sebenarnya hadir (*False Positive*)**, yang dapat menimbulkan friksi layanan akibat penagihan deposit ketat, konfirmasi berulang, atau risiko *overbooking* berlebih. Karena dampak hilangnya pendapatan kamar jauh melampaui biaya tindak lanjut administratif konfirmasi, proyek ini memodelkan rasio kerugian asimetris $\text{FN} : \text{FP} = 4 : 1$ (Elkan, 2001).

Di samping urgensi bisnis, banyak implementasi analitik pembatalan hotel terdahulu terjebak pada kesalahan metodologis serius berupa masuknya kolom pasca-kejadian (`reservation_status` dan `reservation_status_date`) ke dalam pelatihan model, yang menghasilkan akurasi semu mendekati 100% di laboratorium tetapi gagal total saat diterapkan pada reservasi baru (António et al., 2019b; Kaufman et al., 2012). Oleh sebab itu, proyek **OkupansiAI** menekankan audit forensik *zero-leakage*, *feature engineering* operasional murni pra-kedatangan, kalibrasi probabilitas, uji ablasi *Pre-Allocation*, serta pengemasan ke dalam *dashboard* bergaya **Power BI** yang mudah dioperasikan staf hotel awam dengan dukungan konversi **IDR ↔ EUR**.

### 1.2 Identifikasi Masalah dan Rumusan Masalah

Permasalahan prediksi pembatalan tamu diformulasikan sebagai tugas ***Supervised Binary Classification*** (*klasifikasi biner terawasi*) untuk memprediksi peluang terjadinya pembatalan (`is_canceled = 1`) dibandingkan tamu hadir *check-in* (`is_canceled = 0`) menggunakan informasi pemesanan sebelum tanggal kedatangan. Secara sistematis, penelitian ini menjawab lima rumusan masalah berikut:

1. Bagaimana mengidentifikasi serta mengeliminasi sumber *target leakage*, duplikasi massal, dan anomali tarif/tamu pada *Hotel Booking Demand Dataset* ($N = 119.390$), sekaligus merancang fitur domain perhotelan yang sah dipakai sebelum *check-in*?
2. Algoritma klasifikasi mana di antara enam kandidat (*Logistic Regression*, *Decision Tree*, *Random Forest*, *HistGradientBoosting*, *XGBoost*, dan *LightGBM*) yang menghasilkan daya diskriminasi (*ROC-AUC*, *PR-AUC*), kalibrasi (*Brier Score*), serta efisiensi terbaik pada *5-Fold Stratified CV*?
3. Bagaimana pembuktian matematis akurasi, *precision*, *recall*, *specificity*, dan *F1-Score* pada data uji *hold-out* ($N = 17.446$), serta berapa besar penghematan biaya *spoilage* melalui optimasi ambang keputusan berbasis rasio biaya $\text{FN}:\text{FP} = 4:1$?
4. Seberapa tangguh akurasi model pada skenario *Pre-Allocation* ketika atribut kebijakan `deposit_type` dan alokasi kamar aktual `assigned_room_type` dihilangkan sepenuhnya?
5. Bagaimana menyajikan probabilitas terkalibrasi, atribusi lokal *TreeSHAP*, konversi mata uang **IDR ↔ EUR**, dan simulator kebijakan retensi *What-If* dalam aplikasi prototipe **OkupansiAI** bagi staf hotel?

### 1.3 Batasan Masalah dan Asumsi Ekonomi Revenue Management

- **Sumber & Lingkup Data:** Menggunakan dataset publik *Hotel Booking Demand* (`jessemostipak/hotel-booking-demand`; António et al., 2019b) berisi 119,390 reservasi historis dari dua properti (*City Hotel* dan *Resort Hotel*) dengan satuan tarif harian `ADR` asli dalam Euro (EUR).
- **Konversi Mata Uang Prototipe:** Antarmuka **OkupansiAI** menggunakan kurs referensi default Rp 17,000 per EUR (`DEFAULT_EUR_TO_IDR = 17_000`) untuk menampilkan eksposur pendapatan reservasi dalam Rupiah bagi staf operasional di Indonesia.
- **Asumsi Matriks Biaya 4:1:** Setiap *False Negative* (kamar batal mendadak tak terjual) dibebankan biaya relatif $c_{\text{FN}} = 4{,}0$ unit, sedangkan *False Positive* (upaya konfirmasi/retensi terhadap tamu yang memang hadir) dibebankan $c_{\text{FP}} = 1{,}0$ unit.
- **Sinkronisasi Runtime Lintas-Platform:** Benchmark 6 algoritma, tuning, dan evaluasi resmi dijalankan di Kaggle Cloud (`LightGBM`, `CV ROC-AUC 0,9057`), sementara model *serving* lokal disinkronkan menggunakan `HistGradientBoostingClassifier` terkalibrasi dalam format `.joblib` & `.pkl` (`ROC-AUC lokal 0,9060`) guna menjamin keandalan eksekusi lintas sistem operasi.

### 1.4 Tujuan Penelitian

1. Menyusun *pipeline* kurasi data perhotelan yang bersih dari *target leakage* dan duplikat, dilengkapi enam fitur rekayasa domain serta `OneHotEncoder(max_categories=15)` untuk fitur negara berdimensi tinggi.
2. Membandingkan performa enam algoritma klasifikasi pada *5-Fold Stratified CV*, melakukan penyetelan hiperparameter serta kalibrasi probabilitas isotonik.
3. Membuktikan seluruh metrik klasifikasi uji secara matematis pada tiga skenario *threshold*, memvalidasi penghematan kerugian *spoilage* 4:1, dan menguji ketahanan ablasi *Pre-Allocation*.
4. Membangun *dashboard* interaktif **OkupansiAI** bergaya *Power BI* berbahasa Indonesia tanpa emoji yang mencakup skoring tunggal, simulator retensi *What-If*, serta analitik *batch arrival list*.

### 1.5 Manfaat Teoretis dan Praktis

**Manfaat Teoretis:** Memberikan kajian empiris terdokumentasi tentang deteksi serta eliminasi *post-event target leakage* pada data sistem manajemen properti (PMS) hotel, strategi penanganan kardinalitas tinggi (`country`), kalibrasi probabilistik, dan penggeseran ambang risiko Bayes di domain perhotelan (Falk & Vieru, 2018; Sánchez-Medina & C-Sánchez, 2020). **Manfaat Praktis:** Menghadirkan prototipe siap demo bagi tim *revenue management* dan resepsionis hotel untuk memprioritaskan panggilan konfirmasi, meninjau permintaan deposit secara selektif, serta melindungi pendapatan harian kamar (*ADR*) berbasis bukti probabilistik.

### 1.6 Sistematika Penulisan Laporan

Sistematika laporan disusun menjadi enam bab utuh: **BAB I Pendahuluan** merumuskan urgensi bisnis *hospitality revenue management* dan batasan sistem; **BAB II Landasan Teori dan Studi Literatur** membedah teori klasifikasi, taksonomi *target leakage*, penurunan matematis enam algoritma, kalibrasi, *TreeSHAP*, dan matriks tujuh riset perhotelan terdahulu; **BAB III Metodologi Penelitian** mengulas kamus data lengkap, audit penghapusan kebocoran dan duplikat, EDA komparatif antar-kelas, rekayasa enam fitur domain, serta pemisahan *stratified 80:20*; **BAB IV Implementasi dan Eksperimen** menjabarkan arsitektur kode modular, konfigurasi parameter, tuning, *dashboard* Power BI *OkupansiAI*, serta pengujian `pytest`; **BAB V Hasil, Evaluasi, dan Pembahasan** memaparkan bukti matematis tiga *threshold*, simulasi lima kebijakan biaya, ablasi *Pre-Allocation*, narasi SHAP, tiga kasus reservasi, dan tata kelola etika *Responsible AI*; serta **BAB VI Kesimpulan dan Saran** menutup dengan sintesis temuan dan peta jalan pengembangan operasional hotel.

## BAB II — Landasan Teori dan Studi Literatur

### 2.1 Kerangka Supervised Binary Classification, Empirical Risk Minimization, dan Bias–Variance Tradeoff

Prediksi pembatalan kamar hotel dirumuskan dalam kerangka pembelajaran terawasi pada himpunan observasi historis berlabel $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$, dengan $\mathbf{x}_i \in \mathbb{R}^{d}$ mewakili karakteristik pemesanan sebelum kedatangan dan $y_i \in \{0, 1\}$ menyatakan status akhir reservasi (`0` = tamu hadir menginap, `1` = reservasi dibatalkan). Model klasifikasi mempelajari pemetaan probabilistik posterior $h_\theta(\mathbf{x}) \approx P(y = 1 \mid \mathbf{x})$ dengan meminimalkan prinsip ***Regularized Empirical Risk Minimization (ERM)*** (Bishop, 2006; Hastie et al., 2009):

$$\min_{\theta} \; \frac{1}{N} \sum_{i=1}^{N} \ell\!\big(y_i, h_\theta(\mathbf{x}_i)\big) + \Omega(\theta) \qquad \text{(1)}$$

Fungsi kerugian $\ell(\cdot)$ mengukur deviasi prediksi terhadap status pembatalan aktual, sementara suku penalti $\Omega(\theta)$ mengendalikan kompleksitas struktural model untuk menjaga ***bias–variance tradeoff***. Pada data reservasi yang kaya fitur kategorikal dan musiman, model berkapasitas rendah menderita *underfitting* (gagal menangkap interaksi antara jarak pemesanan dan kanal OTA), sedangkan pohon tanpa pembatasan kedalaman berisiko menghafal *noise* musiman di bulan atau negara tertentu (*overfitting*) (Hastie et al., 2009).

### 2.2 Taksonomi Post-Event Target Leakage dan Prapemrosesan Data Reservasi Kardinalitas Tinggi

Menurut Kaufman et al. (2012), kebocoran target (*target leakage*) merupakan ancaman validitas terbesar dalam proyek *data mining* bisnis. Pada dataset PMS perhotelan, kolom `reservation_status` (yang bernilai `Check-Out`, `Canceled`, atau `No-Show`) beserta `reservation_status_date` merupakan catatan status final pasca-kejadian yang memiliki korelasi deterministik 100% terhadap variabel target `is_canceled` (António et al., 2019b). Menyertakan fitur tersebut akan menghasilkan akurasi evaluasi palsu mendekati sempurna namun tidak berguna secara operasional karena pada saat reservasi dibuat, status final tersebut belum terjadi.

Selain eliminasi *target leakage* dan pembersihan baris duplikat identik sebelum pemisahan latih–uji (*train–test contamination control*), data reservasi menghadirkan dua tantangan teknis: (1) atribut berkardinalitas sangat tinggi seperti `country` (> 170 kode negara) serta ID `agent`/`company` yang sangat jarang (*sparse*), dan (2) distribusi condong kanan (*right-skewed*) pada `lead_time`, `adr`, dan `days_in_waiting_list`. Untuk membatasi ledakan dimensi matriks, penyandi `OneHotEncoder` dikonfigurasi dengan `max_categories=15` dan `handle_unknown='ignore'` (Pedregosa et al., 2011), sementara ID `agent` dan `company` diringkas terlebih dahulu menjadi indikator biner `has_agent` dan `has_company`. Bagi model linier `Logistic Regression`, fitur numerik dinormalisasi memakai **`RobustScaler`** berbasis median dan rentang antarkuartil (*IQR*):

$$x'_{ij} = \frac{x_{ij} - Q_2(\mathbf{x}_{\cdot j})}{Q_3(\mathbf{x}_{\cdot j}) - Q_1(\mathbf{x}_{\cdot j})} \qquad \text{(2)}$$

Sebaliknya, kelima algoritma berbasis pohon keputusan tidak menggunakan `RobustScaler` (`scale_numeric=False`) karena pencarian titik pemisah pohon bersifat invarian terhadap transformasi skala monotonik, dan seluruh imputasi dijalankan di dalam `Pipeline` khusus fold latih.

### 2.3 Landasan Matematis Enam Keluarga Algoritma Klasifikasi

Mengacu literatur komparasi algoritma prediksi pembatalan hotel (António et al., 2017; Sánchez-Medina & C-Sánchez, 2020), enam model kandidat dari tiga paradigma utama dievaluasi secara konsisten:

**2.3.1 Regresi Logistik (*Logistic Regression*)**

Memodelkan *log-odds* pembatalan sebagai kombinasi linier fitur $\eta(\mathbf{x}) = \mathbf{w}^T\mathbf{x} + b$ yang dipetakan melalui fungsi **Sigmoid** ke rentang $(0, 1)$ (Hosmer et al., 2013), dengan estimasi parameter meminimalkan **Binary Cross-Entropy** berpenalti $L_2$ dan pembobotan kelas seimbang (Bishop, 2006):

$$\hat{p}(\mathbf{x}) = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}} \qquad \text{(3)}$$

$$\mathcal{L}_{\text{BCE}}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i) \Big] + \frac{1}{2C}\|\mathbf{w}\|_2^2 \qquad \text{(4)}$$

**2.3.2 Pohon Keputusan (*Decision Tree / CART*)**

Algoritma *CART* membagi ruang reservasi secara rekursif berdasarkan kriteria penurunan impuritas maksimum memakai **Gini Impurity** pada tiap simpul $t$ (Breiman et al., 1984):

$$\text{Gini}(t) = 1 - \sum_{c \in \{0,1\}} p_{t,c}^2, \qquad \Delta\text{Gini}(t, f, s) = \text{Gini}(t) - \left(\frac{N_L}{N_t}\text{Gini}(t_L) + \frac{N_R}{N_t}\text{Gini}(t_R)\right) \qquad \text{(5)}$$

**2.3.3 Random Forest (*Bagging Ensemble*)**

Menggabungkan $B$ pohon independen melalui **Bootstrap Aggregating** dan pengacakan sub-ruang fitur ($m \approx \sqrt{d}$ fitur kandidat di setiap cabang) sehingga varians gabungan menurun signifikan sebagai fungsi korelasi antar-pohon $\rho$ (Breiman, 2001):

$$\text{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2 \qquad \text{(6)}$$

**2.3.4 Histogram-Based Gradient Boosting (`HistGradientBoosting`)**

Melatih pohon secara aditif sekuensial $F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x})$ untuk menghampiri gradien negatif fungsi kerugian (Friedman, 2001), dengan diskretisasi *histogram binning* ($\le 255$ bins) milik `scikit-learn` yang cepat secara komputasi dan tahan lintas sistem operasi (Pedregosa et al., 2011).

$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x}), \qquad 0 < \nu \le 1 \qquad \text{(7)}$$

**2.3.5 Extreme Gradient Boosting (`XGBoost`)**

Mengoptimalkan objektif terregularisasi melalui pendekatan **ekspansi Taylor orde kedua** berbasis gradien $g_i$ dan Hessian $h_i$ serta penalti kompleksitas struktur pohon $\gamma T$ dan bobot daun $\lambda$ (Chen & Guestrin, 2016):

$$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \qquad w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda} \qquad \text{(8)}$$

**2.3.6 Light Gradient Boosting Machine (`LightGBM`)**

Dikembangkan oleh Ke et al. (2017) dengan mengintegrasikan pertumbuhan pohon ***Leaf-Wise (Best-First)***, teknik ***Gradient-based One-Side Sampling (GOSS)***, serta ***Exclusive Feature Bundling (EFB)*** yang sangat efektif mengompresi ratusan kolom jarang hasil *One-Hot Encoding* segmen pasar dan negara asal tamu pada hampir tujuh puluh ribu baris data latih perhotelan.

### 2.4 Evaluasi Imbalanced, Kalibrasi Isotonik, dan Bayes Revenue Protection Thresholding

Dengan prevalensi pembatalan sebesar 27,52% pada data bersih, ketergantungan semata pada akurasi dapat menutupi kegagalan deteksi pembatalan. Oleh karena itu evaluasi disusun memadukan **ROC-AUC** (Fawcett, 2006) dan **PR-AUC (*Precision-Recall AUC*)** (Saito & Rehmsmeier, 2015). Untuk menjamin probabilitas pembatalan yang tampil di *dashboard* resepsionis sejalan dengan peluang aktual terjadinya *cancellation*, dilakukan **Kalibrasi Isotonik (*PAVA*)** yang meminimalkan **Brier Score** (Brier, 1950; Niculescu-Mizil & Caruana, 2005):

$$\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \min_{m} \sum_{i=1}^{N} \big(y_i - m(f_i)\big)^2 \;\; \text{s.t.}\;\; m(f_i) \le m(f_j) \;\forall\, f_i \le f_j \qquad \text{(9)}$$

Mengintegrasikan kerangka manajemen pendapatan perhotelan (Talluri & van Ryzin, 2004) dan teori keputusan Bayes *cost-sensitive* (Elkan, 2001), ambang keputusan optimal $\tau^*$ diturunkan langsung dari minimasi total ekspektasi kerugian *spoilage* dan friksi operasional:

$$\tau^* = \arg\min_{\tau \in (0, 1)} \Big[ c_{\text{FN}} \cdot \text{FN}(\tau) + c_{\text{FP}} \cdot \text{FP}(\tau) \Big], \qquad c_{\text{FN}} = 4{,}0, \; c_{\text{FP}} = 1{,}0 \qquad \text{(10)}$$

### 2.5 Interpretabilitas Model Berbasis Teori Permainan Kooperatif (SHAP & TreeSHAP)

Agar tim reservasi mengetahui alasan spesifik mengapa sebuah pemesanan OTA ditandai berisiko batal, **OkupansiAI** menerapkan nilai **Shapley Additive exPlanations (SHAP)** (Lundberg & Lee, 2017) yang dihitung secara eksak dan cepat pada model pohon melalui algoritma ***TreeSHAP*** (Lundberg et al., 2020):

$$f(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j, \qquad \phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\Big[f_{S \cup \{j\}}(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S)\Big] \qquad \text{(11)}$$

### 2.6 Kajian Naratif Studi Literatur Terdahulu & Matriks Komparasi Riset Perhotelan

Riset manajemen pendapatan jasa dan prediksi pembatalan perhotelan memiliki fondasi ilmiah yang kokoh. Talluri dan van Ryzin (2004) meletakkan landasan teoretis mengenai perdagangan antara risiko kamar kosong tak terjual (*spoilage*) dengan penalti kelebihan pesanan (*overbooking*). Morales dan Wang (2010) kemudian menunjukkan pada industri layanan transportasi dan reservasi bahwa faktor penentu pembatalan berubah dinamis sepanjang horizon waktu sebelum tanggal layanan (*lead time*). Pada ranah perhotelan spesifik, António et al. (2017) mengilustrasikan peran Machine Learning dalam memangkas ketidakpastian *net demand* hotel resor maupun kota, sementara Falk dan Vieru (2018) mengungkap perilaku berbeda antara pemesan kanal OTA, grup, dan tamu berulang.

Selanjutnya, António et al. (2019a, 2019b) memublikasikan dataset standar industri *Hotel Booking Demand* sekaligus mengimplementasikan sistem pendukung keputusan berbasis *AutoML* secara nyata, serta menekankan keharusan membuang kolom bocor `reservation_status`. Sánchez-Medina dan C-Sánchez (2020) membuktikan algoritma *tree ensemble* tetap sangat akurat meski hanya mengandalkan fitur pra-kedatangan ringkas, dan riset terkini oleh Chen et al. (2023) menekankan pentingnya menggabungkan probabilitas terkalibrasi dengan interaksi fitur yang dapat ditafsirkan manusia. Posisi kontribusi **OkupansiAI** terhadap ketujuh karya rujukan tersebut dirangkum dalam **Tabel 2**.

**Tabel 2. Matriks Perbandingan Tujuh Studi Literatur Pembatalan Hotel dan Posisi Kebaruan OkupansiAI**

| Peneliti & Tahun | Domain / Dataset | Metode Utama | Temuan Kunci | Kesenjangan yang Dijawab OkupansiAI |
| :--- | :--- | :--- | :--- | :--- |
| Talluri & van Ryzin (2004) | Monograf *Revenue Management* industri jasa & hotel | Model Probabilistik *Overbooking*, *Spoilage*, & *Capacity Control* | Merumuskan landasan matematis perdagangan antara kerugian kamar kosong vs biaya penolakan tamu. | Menjadi dasar matriks biaya asimetris `4:1` pada proyek ini dengan kalibrasi ML modern. |
| Morales & Wang (2010) | Data *Passenger Name Record (PNR)* industri jasa reservasi | Data Mining Klasifikasi & Estimasi Probabilitas Pembatalan | Menunjukkan prediktor pembatalan berubah dinamis mengikuti *booking horizon* (*lead time*). | Diperluas proyek ini memakai 6 model GBDT + kalibrasi isotonik + XAI lokal. |
| António, de Almeida, & Nunes (2017) | Data PMS hotel resor & kota Portugal | Klasifikasi ML untuk Peramalan *Net Demand* | Pembatalan tak terprediksi menurunkan efisiensi harga dan akurasi okupansi kamar. | Belum membandingkan 6 algoritma, uji ablasi *pre-allocation*, maupun aplikasi prototipe. |
| Falk & Vieru (2018) | Dataset reservasi hotel Eropa multi-segmen | Model Ekonometrika *Probit* & Determinan Perilaku | Mengonfirmasi signifikansi `lead_time`, kanal *Online TA*, serta tarif kamar `ADR`. | Model linier parametrik kurang menangkap interaksi non-linier fitur kategorikal kompleks. |
| António, de Almeida, & Nunes (2019a, 2019b) | Data riil *Hotel Booking Demand* (119.390 baris) | AutoML Decision Support System & Dokumentasi Dataset PMS | Membuktikan sistem ML efektif pada hotel riil serta memperingatkan risiko `reservation_status`. | Tidak menyertakan *threshold* berbasis biaya 4:1 maupun kalkulator *What-If* bagi staf awam. |
| Sánchez-Medina & C-Sánchez (2020) | Reservasi hotel skala besar (fitur pra-kedatangan) | Random Forest, XGBoost, SVM, ANN | Menegaskan model ML tetap akurat tanpa variabel internal pasca-transaksi. | Belum mengintegrasikan kalibrasi isotonik *PAVA* dan analisis *TreeSHAP* terpadu. |
| Chen et al. (2023) | Dataset reservasi perhotelan multi-atribut | Integrasi ML + Model Probabilitas Interaksi Fitur Terinterpretasi | Menekankan pentingnya interaksi fitur (*lead time*, deposit, spesial request) yang transparan. | Belum menyajikan studi ablasi *Pre-Allocation* dan *dashboard* **IDR ↔ EUR** siap pakai. |
| **OkupansiAI (2026)** | **Hotel Booking Demand (87.228 reservasi unik bersih)** | **6 Model + LightGBM Tuned + Isotonic + Cost 4:1 + TreeSHAP** | **ROC-AUC 0,9113, PR-AUC 0,7975, reduksi biaya 73,58%, ablasi Pre-Alloc 0,8920.** | **Menyatukan eliminasi leakage ketat, bukti matematis, XAI, & UI Power BI IDR/EUR.** |

## BAB III — Metodologi Penelitian

### 3.1 Alur dan Desain Metodologi Penelitian End-to-End

Alur metodologi **OkupansiAI** berjalan secara sistematis melalui delapan tahapan tervalidasi: (1) akuisisi data mentah (`119.390` baris, 32 kolom); (2) audit forensik untuk mengidentifikasi serta menghapus total kolom *target leakage* dan fitur ID ber-sparsitas ekstrem; (3) deduplikasi ketat dan penyaringan anomali domain mustahil (0 tamu serta ADR ekstrem/negatif); (4) *Stratified Split* 80:20 (`random_state=42`); (5) rekayasa enam fitur domain perhotelan dan penyusunan `ColumnTransformer` berbasis `OneHotEncoder(max_categories=15)`; (6) *benchmarking* enam algoritma pada *5-Fold Stratified CV*; (7) *tuning*, kalibrasi isotonik, optimasi *threshold* 4:1, serta uji ablasi *Pre-Allocation*; dan (8) penerapan pada *dashboard* **OkupansiAI** bersama uji otomatis `pytest`.

### 3.2 Sumber Data dan Kamus Data Lengkap (Data Dictionary)

Sumber data utama penelitian adalah *Hotel Booking Demand Dataset* (`jessemostipak/hotel-booking-demand`; António et al., 2019b) yang merekam transaksi nyata dua properti hotel di Portugal (*City Hotel* di Lisbon dan *Resort Hotel* di Algarve) sebanyak 119.390 reservasi dengan 32 atribut awal. Seluruh skema fitur asli, perlakuan terhadap atribut bocor, konversi indikator kanal (`has_agent`, `has_company`), serta enam fitur hasil rekayasa diklasifikasikan lengkap pada **Tabel 3**.

**Tabel 3. Kamus Data Lengkap Skema Reservasi Hotel, Atribut Tereliminasi, dan Enam Fitur Rekayasa**

| Nama Atribut / Kelompok | Tipe | Asal | Definisi Domain Perhotelan | Perlakuan Prapemrosesan |
| :--- | :--- | :--- | :--- | :--- |
| `is_canceled` | **Target Biner** | Asli | `0` = Tamu Hadir (72,48% bersih), `1` = Dibatalkan (27,52%). | Target klasifikasi biner terstratifikasi. |
| `reservation_status`, `reservation_status_date` | Kategorikal / Tgl | **Dihapus (Leak)** | Status akhir (`Check-Out`, `Canceled`, `No-Show`) pasca-kejadian. | **Dihapus mutlak** guna mencegah 100% *target leakage*. |
| `arrival_date_year` | Numerik (Int) | **Dihapus** | Tahun kalender historis kedatangan (2015–2017). | Dihapus agar model tidak menghafal artefak tahun lalu. |
| `agent`, `company` → `has_agent`, `has_company` | ID → Biner (0/1) | Rekayasa | ID agensi (13,69% kosong) & korporat (94,31% kosong). | Dikonversi ke indikator biner bermakna; ID mentah dibuang. |
| `hotel` | Kategorikal | Asli | Tipe properti: `City Hotel` (61,07%) vs `Resort Hotel` (38,93%). | `OneHotEncoder(max_categories=15)`. |
| `lead_time` | Numerik (Int) | Asli | Jarak hari antara tanggal pemesanan dan tanggal *check-in*. | Imputasi median + `RobustScaler` khusus Logit. |
| `arrival_date_month` (`_num`), `_week_number`, `_day` | Temporal | Asli/Map | Kalender musiman kedatangan tanpa tahun. | Bulan dipetakan ke angka `1–12` (`arrival_month_num`). |
| `stays_in_weekend_nights`, `stays_in_week_nights` | Numerik (Int) | Asli | Jumlah malam akhir pekan & hari kerja yang dipesan. | Masuk model & membentuk `total_nights`, `weekend_ratio`. |
| `adults`, `children`, `babies` | Numerik | Asli | Komposisi tamu reservasi. | Baris 0 tamu (166 baris) dibuang; membentuk `total_guests`. |
| `meal`, `country`, `market_segment`, `distribution_channel` | Kategorikal | Asli | Paket makan, negara asal (kardinalitas tinggi), & kanal OTA/Direct. | `OneHotEncoder(max_categories=15)` + `Undefined`→`SC`. |
| `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled` | Biner / Int | Asli | Loyalitas dan riwayat keberhasilan/pembatalan tamu. | Membentuk `prior_cancel_ratio` bebas kebocoran. |
| `reserved_room_type`, `assigned_room_type`, `deposit_type` | Kategorikal | Asli | Tipe kamar dipesan vs dialokasikan serta kebijakan deposit. | Dihilangkan pada uji ablasi *Pre-Allocation* (`5.4`). |
| `booking_changes`, `days_in_waiting_list`, `customer_type` | Num / Kat. | Asli | Frekuensi revisi, hari antrean, dan kategori tamu (`Transient`, dll.). | Imputasi fold-isolated & encoding kategorikal. |
| `adr` | Numerik (Float) | Asli | *Average Daily Rate* tarif kamar per malam (EUR). | Nilai `<0` atau `>1.000` (2 baris) dibuang; UI IDR (`×17.000`). |
| `required_car_parking_spaces`, `total_of_special_requests` | Numerik (Int) | Asli | Permintaan parkir mobil dan permintaan khusus tamu. | Dua sinyal komitmen kedatangan fisik terkuat (`r < 0`). |
| `total_nights`, `total_guests`, `estimated_revenue` | Numerik (Float) | Rekayasa | Total malam menginap, total tamu, dan `adr × total_nights`. | Dihitung deterministik per baris di `add_engineered_features()`. |
| `prior_cancel_ratio`, `weekend_ratio`, `is_room_reassigned` | Numerik/Biner | Rekayasa | Rasio pembatalan histori, proporsi weekend, & realokasi kamar. | `is_room_reassigned` memiliki korelasi target terkuat (`-0,2133`). |

### 3.3 Audit Forensik Kualitas Data Mentah, Eliminasi Target Leakage, dan Deduplikasi

Audit forensik melalui `audit_raw_data()` dan `clean_raw_data()` pada `src/data_prep.py` menemukan empat sumber distorsi kritis pada `119.390` baris mentah (prevalensi pembatalan mentah `37,04%`): (1) **duplikat identik masif sebanyak 31,994 baris** (`26,80%` dari data mentah) yang timbul dari pencatatan grup atau blok kamar identik dan wajib dihapus sebelum *train-test split* guna mencegah kebocoran evaluasi; (2) **dua kolom *target leakage* eksplisit** (`reservation_status` dan `reservation_status_date`); (3) **kolom sparsitas tinggi dan temporal non-generalisasi** (`company` 94,31% kosong, `agent` 13,69% kosong, serta `arrival_date_year`); serta (4) **anomali domain fisik**, yakni `180` baris bernilai nol total tamu (166 baris pasca-deduplikasi) dan `2` baris tarif `adr` tidak sah (`< 0` atau `> EUR 1.000`). Ringkasan dampak tiap langkah pembersihan ditampilkan pada **Tabel 4** dan **Gambar 1**.

**Tabel 4. Rekapitulasi Audit Kualitas Data Mentah, Eliminasi Target Leakage, dan Deduplikasi**

| Tahap Audit & Kurasi Data | Jumlah Terdampak | Sisa Baris | Rasional Ilmiah & Dampak Validitas |
| :--- | :--- | :--- | :--- |
| Dataset Mentah Awal (*Raw CSV*, 32 kolom) | — | 119,390 | Catatan mentah (Hadir 62,96% / Batal 37,04%). |
| Eliminasi Kolom *Target Leakage* (2 kolom) | 2 kolom dibuang | 119,390 | Drop mutlak `reservation_status*` agar bebas bocor (Kaufman et al., 2012). |
| Ekstraksi Indikator Kanal & Drop ID/Tahun | `has_agent`, `has_company` | 119,390 | Buang `agent`, `company`, & `arrival_date_year` (3 kolom). |
| Deduplikasi Ketat Baris Kembar Identik | -31,994 | 87,396 | Mencegah baris identik masuk ke data latih sekaligus uji. |
| Penghapusan Reservasi Mustahil 0 Tamu | -166 | 87,230 | Menghapus pesanan tanpa tamu (`adults + children + babies <= 0`). |
| Penghapusan Anomali Tarif `ADR` (`<0` atau `>1000`) | -2 | **87,228** | Dataset unik bersih akhir (Hadir 72,48% / Batal 27,52%). |

![Gambar 1. Perbandingan prevalensi pembatalan mentah vs bersih pasca-deduplikasi serta distribusi nilai hilang pada data mentah.](figures/fig1_raw_data_audit.png)
*Gambar 1. Perbandingan prevalensi pembatalan mentah vs bersih pasca-deduplikasi serta distribusi nilai hilang pada data mentah.*

### 3.4 Exploratory Data Analysis (EDA) Statistik dan Komparasi Antar-Kelas

Terhadap **87,228 reservasi unik bersih**, dihitung statistik deskriptif delapan metrik (`N, Mean, Std, Min, Q1, Median, Q3, Max`) untuk empat belas atribut numerik dan rasio operasional utama pada **Tabel 5**, diikuti komparasi kondisional kelas **Tamu Hadir (`0`)** melawan **Dibatalkan (`1`)** serta koefisien korelasi *Point-Biserial* ($r$) pada **Tabel 6**.

**Tabel 5. Statistik Deskriptif Delapan Metrik Atribut Numerik & Rasio Kunci (N_clean = 87,228)**

| Variabel Numerik | N Valid | Mean | Std. Dev | Min | Q1 | Median | Q3 | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `lead_time` | 87.228 | 79,97 | 86,06 | 0,0 | 11,00 | 49,00 | 125,00 | 737,0 |
| `adr` | 87.228 | 106,46 | 51,88 | 0,0 | 72,25 | 98,20 | 134,10 | 510,0 |
| `stays_in_week_nights` | 87.228 | 2,62 | 2,04 | 0,0 | 1,00 | 2,00 | 4,00 | 50,0 |
| `stays_in_weekend_nights` | 87.228 | 1,00 | 1,03 | 0,0 | 0,0 | 1,00 | 2,00 | 19,0 |
| `total_nights` | 87.228 | 3,63 | 2,74 | 0,0 | 2,00 | 3,00 | 5,00 | 69,0 |
| `total_guests` | 87.228 | 2,03 | 0,790 | 1,0 | 2,00 | 2,00 | 2,00 | 55,0 |
| `estimated_revenue` | 87.228 | 394,90 | 369,06 | 0,0 | 153,00 | 299,20 | 504,00 | 7590,0 |
| `previous_cancellations` | 87.228 | 0,030 | 0,369 | 0,0 | 0,0 | 0,0 | 0,0 | 26,0 |
| `prior_cancel_ratio` | 87.228 | 0,014 | 0,112 | 0,0 | 0,0 | 0,0 | 0,0 | 1,0 |
| `booking_changes` | 87.228 | 0,268 | 0,711 | 0,0 | 0,0 | 0,0 | 0,0 | 18,0 |
| `days_in_waiting_list` | 87.228 | 0,746 | 10,00 | 0,0 | 0,0 | 0,0 | 0,0 | 391,0 |
| `required_car_parking_spaces` | 87.228 | 0,084 | 0,282 | 0,0 | 0,0 | 0,0 | 0,0 | 8,0 |
| `total_of_special_requests` | 87.228 | 0,699 | 0,832 | 0,0 | 0,0 | 0,0 | 1,00 | 5,0 |
| `is_room_reassigned` | 87.228 | 0,149 | 0,356 | 0,0 | 0,0 | 0,0 | 0,0 | 1,0 |

Terlihat pada **Tabel 5** bahwa jarak pemesanan `lead_time` memiliki sebaran sangat menceng kanan (rata-rata `79,97` hari vs median `49,0` hari, maksimum `737` hari), sedangkan tarif kamar `adr` rata-rata berada di angka `EUR 106,46` per malam (setara Rp 1.809.797 dengan kurs Rp 17.000/EUR) dan median `EUR 98,20`.

**Tabel 6. Analisis Komparatif Kelas Hadir (0) vs Batal (1) serta Korelasi Point-Biserial ke Target**

| Variabel Numerik | Mean (0 Hadir) | Median (0) | Mean (1 Batal) | Median (1) | Korelasi (r) | Interpretasi Bisnis |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `lead_time` | 70,18 | 38,00 | 105,74 | 80,00 | +0,1845 | Pemicu Batal |
| `adr` | 102,22 | 94,89 | 117,63 | 109,80 | +0,1327 | Pemicu Batal |
| `stays_in_week_nights` | 2,518 | 2,00 | 2,903 | 2,00 | +0,0842 | Pemicu Batal |
| `stays_in_weekend_nights` | 0,966 | 1,00 | 1,106 | 1,00 | +0,0610 | Moderat / Non-Linier |
| `total_nights` | 3,484 | 3,00 | 4,009 | 3,00 | +0,0855 | Pemicu Batal |
| `total_guests` | 1,981 | 2,00 | 2,156 | 2,00 | +0,0990 | Pemicu Batal |
| `estimated_revenue` | 363,30 | 275,40 | 478,12 | 363,60 | +0,1390 | Pemicu Batal |
| `previous_cancellations` | 0,019 | 0,00 | 0,061 | 0,00 | +0,0515 | Moderat / Non-Linier |
| `prior_cancel_ratio` | 0,002 | 0,00 | 0,045 | 0,00 | +0,1700 | Pemicu Batal |
| `booking_changes` | 0,309 | 0,00 | 0,161 | 0,00 | -0,0932 | Protektif Hadir |
| `days_in_waiting_list` | 0,717 | 0,00 | 0,823 | 0,00 | +0,0047 | Moderat / Non-Linier |
| `required_car_parking_spaces` | 0,116 | 0,00 | 0,000 | 0,00 | -0,1845 | Protektif Hadir |
| `total_of_special_requests` | 0,761 | 1,00 | 0,536 | 0,00 | -0,1208 | Protektif Hadir |
| `is_room_reassigned` | 0,196 | 0,00 | 0,026 | 0,00 | -0,2133 | Protektif Hadir |

**Tabel 6** memperlihatkan pola perilaku tamu yang sangat kontras: (1) median jarak pemesanan `lead_time` pada reservasi yang dibatalkan mencapai **80,0 hari**, lebih dari **2× lipat** dibanding tamu yang benar-benar hadir (median **38,0 hari**, $r = +0{,}1845$); (2) tarif kamar `adr` tamu yang batal lebih tinggi (median `EUR 109,80` vs `EUR 94,89`, $r = +0{,}1327$) disertai rekayasa `estimated_revenue` ($r = +0{,}1390$); (3) fitur komitmen fisik seperti `required_car_parking_spaces` ($r = -0{,}1845$) dan `total_of_special_requests` ($r = -0{,}1208$) berkorelasi negatif kuat—hampir nol persen tamu yang meminta parkir membatalkan pesanan; dan (4) fitur rekayasa `prior_cancel_ratio` ($r = +0{,}1700$) serta `is_room_reassigned` ($r = -0{,}2133$) memberikan sinyal diskriminasi tambahan yang kuat. Segmentasi kategorikal domain dirangkum dalam **Tabel 7** dan **Gambar 2**.

**Tabel 7. Segmentasi Tingkat Pembatalan Berdasarkan Atribut Kategorikal Domain Perhotelan**

| Dimensi Domain | Kategori | N Reservasi | Pangsa | Jumlah Batal | Tingkat Batal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tipe Properti Hotel | `City Hotel` | 53.273 | 61,07% | 16.034 | **30,10%** |
| Tipe Properti Hotel | `Resort Hotel` | 33.955 | 38,93% | 7.974 | **23,48%** |
| Kebijakan Deposit Awal | `No Deposit` | 86.084 | 98,69% | 23.000 | **26,72%** |
| Kebijakan Deposit Awal | `Non Refund` | 1.037 | 1,19% | 982 | **94,70%** |
| Kebijakan Deposit Awal | `Refundable` | 107 | 0,12% | 26 | **24,30%** |
| Segmen Pasar Pemesanan | `Online TA` | 51.553 | 59,10% | 18.242 | **35,38%** |
| Segmen Pasar Pemesanan | `Offline TA/TO` | 13.854 | 15,88% | 2.056 | **14,84%** |
| Segmen Pasar Pemesanan | `Direct` | 11.780 | 13,50% | 1.737 | **14,75%** |
| Segmen Pasar Pemesanan | `Groups` | 4.921 | 5,64% | 1.332 | **27,07%** |
| Segmen Pasar Pemesanan | `Corporate` | 4.200 | 4,81% | 509 | **12,12%** |
| Segmen Pasar Pemesanan | `Complementary` | 692 | 0,79% | 85 | **12,28%** |
| Segmen Pasar Pemesanan | `Aviation` | 226 | 0,26% | 45 | **19,91%** |
| Segmen Pasar Pemesanan | `Undefined` | 2 | 0,00% | 2 | **100,00%** |
| Kategori Tamu | `Transient` | 71.861 | 82,38% | 21.660 | **30,14%** |
| Kategori Tamu | `Transient-Party` | 11.691 | 13,40% | 1.783 | **15,25%** |
| Kategori Tamu | `Contract` | 3.135 | 3,59% | 512 | **16,33%** |
| Kategori Tamu | `Group` | 541 | 0,62% | 53 | **9,80%** |
| Status Tamu Berulang (0/1) | `Tamu Baru (0)` | 83.865 | 96,14% | 23.748 | **28,32%** |
| Status Tamu Berulang (0/1) | `Tamu Berulang (1)` | 3.363 | 3,86% | 260 | **7,73%** |

Tiga pola domain perhotelan mencuat dari **Tabel 7**: Pertama, *City Hotel* (`61,07%` pangsa) menanggung tingkat pembatalan jauh lebih tinggi (**30,10%**) ketimbang *Resort Hotel* (**23,48%**). Kedua, saluran *Online TA / OTA* (`59,10%` volume) mencatat laju pembatalan tertinggi (**35,38%**), hampir 2,5× lipat lebih tinggi daripada pemesanan *Direct* (**14,75%**) dan *Corporate* (**12,12%**). Ketiga, anomali administratif terkenal PMS terlihat pada kategori `Non Refund` (`1,19%` data) yang mencatat tingkat batal 94,70% karena pencatatan *no-show*/batal grup pada sistem lama hotel (António et al., 2019b), dan tamu berulang (`is_repeated_guest = 1`) hanya batal sebesar **7,73%** dibanding tamu baru (**28,32%**).

![Gambar 2. Pola tingkat pembatalan berdasarkan Segmen Pasar, Tipe Hotel, dan Distribusi Lead Time.](figures/fig2_hospitality_patterns.png)
*Gambar 2. Pola tingkat pembatalan berdasarkan Segmen Pasar, Tipe Hotel, dan Distribusi Lead Time.*

### 3.5 Rekayasa Fitur Domain Perhotelan Deterministik (Zero-Leakage Feature Engineering)

Fungsi `add_engineered_features()` dalam `src/data_prep.py` memetakan bulan kedatangan ke nilai numerik `arrival_month_num` (`1–12`) dan menghasilkan enam fitur domain deterministik pada tingkat baris tunggal tanpa membaca statistik populasi target:

1. `total_nights = stays_in_weekend_nights + stays_in_week_nights`: Total durasi lama menginap yang menentukan bobot inventaris malam kamar.
2. `total_guests = adults + children + babies`: Total jumlah tamu rombongan/keluarga per kamar.
3. `estimated_revenue = adr * total_nights`: Estimasi nilai kotor pendapatan reservasi (EUR) yang menjadi basis kalkulasi *Revenue at Risk* pada aplikasi.
4. `prior_cancel_ratio = previous_cancellations / max(previous_cancellations + previous_bookings_not_canceled, 1)`: Proporsi kegagalan kedatangan historis tamu.
5. `weekend_ratio = stays_in_weekend_nights / max(total_nights, 1)`: Membedakan profil perjalanan akhir pekan (*leisure*) dan hari kerja (*business*).
6. `is_room_reassigned = I(reserved_room_type != assigned_room_type)`: Indikator biner terjadinya realokasi tipe kamar oleh staf reservasi.

### 3.6 Strategi Pembagian Data (Stratified 80:20) dan Protokol Validasi Silang (5-Fold Stratified CV)

Seluruh 87,228 reservasi unik dipartisi secara *stratified* 80:20 menggunakan `random_state=42`, memisahkan **69.782 baris latih** dan **17.446 baris uji *hold-out*** dengan prevalensi pembatalan identik **27,52%** (**Tabel 8**). Seleksi algoritma dan optimasi hiperparameter dilakukan memakai **5-Fold Stratified Cross-Validation** semata-mata pada partisi latih.

**Tabel 8. Distribusi Pembagian Data Latih dan Data Uji Terstratifikasi 80:20 (random_state = 42)**

| Partisi Data | Total Reservasi | Kelas 0 (Hadir) | Kelas 1 (Batal) | Prevalensi Batal |
| :--- | :--- | :--- | :--- | :--- |
| Dataset Bersih (*Clean Total*) | 87.228 | 63.220 | 24.008 | 27,52% |
| Himpunan Latih (*Training 80%*) | 69.782 | 50.576 | 19.206 | 27,52% |
| **Himpunan Uji (*Hold-Out 20%*)** | **17.446** | **12.644** | **4.802** | **27,52%** |

## BAB IV — Implementasi dan Eksperimen

### 4.1 Lingkungan Komputasi dan Arsitektur Modular Kode Sumber

Seluruh eksperimen pelatihan skala penuh—mencakup *5-Fold Stratified Cross-Validation* terhadap enam algoritma klasifikasi pada 69.782 baris latih, penyetelan hiperparameter acak (`RandomizedSearchCV`), kalibrasi probabilitas isotonik, uji ablasi *Pre-Allocation*, kalkulasi atribusi *TreeSHAP*, serta pembuatan tujuh grafik diagnostik 300 DPI—dieksekusi di lingkungan **Kaggle Notebook Cloud** (`afrizalilzamunadhif/uas-ml-hotel-cancellation-andi`) memakai Python 3.11, `scikit-learn 1.6.1`, `LightGBM 4.5.0`, `XGBoost`, dan `SHAP`. Struktur repositori lokal dibangun secara modular agar teruji dan mudah dipelihara sebagaimana dirinci pada **Tabel 9**.

**Tabel 9. Arsitektur Modular Kode Sumber dan Artefak Sistem OkupansiAI**

| Direktori / Modul | Komponen Utama | Tanggung Jawab Fungsional & Rekayasa |
| :--- | :--- | :--- |
| `src/config.py` | Konfigurasi & Label Awam | Menetapkan `LEAKAGE_COLS`, `NON_GENERALIZING_COLS`, `DEFAULT_EUR_TO_IDR=17_000`, bobot biaya `4:1`, dan kamus label Indonesia. |
| `src/data_prep.py` | Eliminasi Leakage & Fitur | Menjalankan `audit_raw_data()`, `clean_raw_data()` (drop `reservation_status*`), `add_engineered_features()` (6 fitur), & split 80:20. |
| `src/modeling.py` | Pipeline & Seleksi Model | Menyediakan `build_preprocessor()` (`max_categories=15`), `get_candidate_models()`, `run_cv_benchmark()`, `tune_and_calibrate_hgb()`, dan *thresholding*. |
| `src/explainability.py` | XAI & Simulator Retensi | Mengimplementasikan `classify_booking_risk()`, `explain_single_booking()` (*TreeSHAP* + fallback), serta `generate_retention_recommendations()`. |
| `src/train_pipeline.py` | Sinkronisasi Serving Lokal | Menyimpan `hotel_cancellation_pipeline.joblib` + salinan `.pkl` terkalibrasi (`HistGradientBoostingClassifier`) agar stabil lintas OS. |
| `src/report_engine.py` & `report_hotel_part_*.py` | Generator Laporan 1:1 | Menghasilkan laporan resmi `.md` dan `.docx` berstandar Times New Roman 12 pt dengan paritas penuh tabel, rumus, gambar, & 25 pustaka APA 7th. |
| `app/streamlit_app.py` | Dashboard *Power BI Style* | Antarmuka *Enterprise Hospitality Analytics* bebas emoji (3 workspace tab, **IDR ↔ EUR**, *Risk Zone*, XAI, *What-If*, *Batch CSV*). |
| `tests/test_pipeline.py` | Verifikasi Otomatis (`pytest`) | Menjalankan 4 uji terintegrasi: kepatuhan nol-emoji, eliminasi *target leakage*, integritas *split*/fitur, dan inferensi XAI. |

### 4.2 Implementasi Pipeline ColumnTransformer (`max_categories=15`) & Enam Model Kandidat

Tantangan utama data PMS perhotelan terletak pada fitur `country` yang memiliki lebih dari 170 kode negara unik serta keberadaan nilai kosong minor (`children`, `country`). Fungsi `build_preprocessor()` di `src/modeling.py` merangkai imputasi median numerik dan imputasi modus + `OneHotEncoder(handle_unknown='ignore', max_categories=15, sparse_output=False)` pada sembilan kolom kategorikal di dalam `ColumnTransformer` yang di-fit **secara eksklusif pada data latih masing-masing fold** (Pedregosa et al., 2011; Kaufman et al., 2012). Penskalaan `RobustScaler()` diaktifkan hanya untuk `Logistic Regression`, sementara kelima model pohon beroperasi langsung tanpa penskalaan (`scale_numeric=False`). Spesifikasi parameter awal keenam kandidat tersaji pada **Tabel 10**.

**Tabel 10. Spesifikasi Konfigurasi Hiperparameter Enam Algoritma Klasifikasi Kandidat**

| Algoritma (Keluarga) | Skala Numerik | Konfigurasi Parameter Awal (`src/modeling.py`) | Penanganan Ketimpangan Kelas |
| :--- | :--- | :--- | :--- |
| Logistic Regression (*Linier*) | `RobustScaler` (`True`) | `max_iter=1000, C=1.0, random_state=42` | `class_weight='balanced'` |
| Decision Tree (*CART*) | Tanpa Skala (`False`) | `max_depth=8, min_samples_leaf=30, random_state=42` | `class_weight='balanced'` |
| Random Forest (*Bagging*) | Tanpa Skala (`False`) | `n_estimators=200, max_depth=16, min_samples_leaf=5` | `class_weight='balanced_subsample'` |
| HistGradientBoosting (*GBDT*) | Tanpa Skala (`False`) | `max_iter=300, lr=0.06, max_leaf_nodes=63, min_samples_leaf=25` | `class_weight='balanced'` |
| XGBoost (*GBDT Taylor*) | Tanpa Skala (`False`) | `n_estimators=300, lr=0.06, max_depth=6, subsample=0.85, colsample=0.85` | `scale_pos_weight = neg / pos` |
| **LightGBM (*Leaf-Wise GBDT*)** | Tanpa Skala (`False`) | `n_estimators=300, lr=0.06, num_leaves=63, subsample=0.85, colsample=0.85` | `class_weight='balanced'` |

### 4.3 Ruang Penyetelan Hiperparameter (RandomizedSearchCV) dan Kalibrasi Probabilitas Isotonik

Setelah **LightGBM** keluar sebagai model terbaik di *5-Fold Stratified CV*, dilakukan penyetelan hiperparameter di Kaggle Notebook melalui `RandomizedSearchCV(n_iter=10, scoring='roc_auc', cv=5, random_state=42)` pada himpunan latih ($N = 69.782$). Proses optimasi mengangkat *CV ROC-AUC* dari `0,9034` menjadi **`0,9057`** dengan kombinasi parameter yang lebih mendalam (`n_estimators=600`, `num_leaves=95`, `learning_rate=0.04`, `min_child_samples=35`) sebagaimana dirinci pada **Tabel 11**. Estimator terpilih lalu dibungkus ke dalam `CalibratedClassifierCV(method='isotonic', cv=3)` guna memastikan probabilitas keluaran sejalan secara empiris dengan frekuensi pembatalan aktual dan siap digunakan dalam aturan biaya optimal `4:1` (Niculescu-Mizil & Caruana, 2005; Elkan, 2001).

**Tabel 11. Ruang Pencarian RandomizedSearchCV dan Konfigurasi Optimal LightGBM (CV ROC-AUC = 0,9057)**

| Hiperparameter | Ruang Kandidat Uji | Nilai Terpilih | Peran Pengendalian Bias–Variance |
| :--- | :--- | :--- | :--- |
| `subsample` | `[0.85, 0.95]` | **`0.85`** | Fraksi acak baris tiap iterasi pohon (`0,85`) untuk menekan varians dan *overfitting*. |
| `num_leaves` | `[45, 63, 95]` | **`95`** | Kapasitas simpul daun maksimum per pohon (`95`) pada pertumbuhan *Leaf-Wise LightGBM*. |
| `n_estimators` | `[300, 450, 600]` | **`600`** | Jumlah total iterasi pohon *gradient boosting* sekuensial (`600`). |
| `min_child_samples` | `[20, 35, 50]` | **`35`** | Minimum sampel per daun (`35`) agar pemecahan simpul lebih konservatif pada > 69 ribu baris. |
| `learning_rate` | `[0.04, 0.06, 0.08]` | **`0.04`** | Faktor penyusutan (*shrinkage* `0,04`) tiap pohon guna menjaga kestabilan konvergensi. |
| `colsample_bytree` | `[0.8, 0.9]` | **`0.9`** | Fraksi acak fitur per pohon (`0,90`) guna memperkuat keragaman ansambel. |

### 4.4 Implementasi Dashboard Power BI Style OkupansiAI (Streamlit)

Untuk menjembatani hasil riset agar langsung terpakai oleh petugas resepsionis dan *revenue manager* hotel di Indonesia, model terkalibrasi diintegrasikan ke dalam aplikasi web **OkupansiAI** (`app/streamlit_app.py`) berdesain **Power BI / Enterprise Hospitality Analytics** bebas emoji (**Gambar 3**). Dashboard ini menyatukan tiga ruang kerja operasional utama:

1. **Simulasi Risiko Reservasi (Individu):** Menyediakan formulir berbahasa Indonesia dengan konversi otomatis **IDR ↔ EUR** (`DEFAULT_EUR_TO_IDR = Rp 17.000/EUR`), panel KPI eksposur pendapatan reservasi (*Estimated Revenue at Risk*), *Risk Zone Bar*, penjelasan kontribusi fitur lokal *TreeSHAP*, serta **Simulator Retensi *What-If*** (`generate_retention_recommendations()`) yang menyimulasikan efek penerapan deposit (*Refundable* / *Non Refund*), konfirmasi 2 preferensi khusus tamu, maupun penguncian konfirmasi ulang sebelum H-30.
2. **Analitik Portofolio & Batch CSV:** Memungkinkan tim *front-office* mengunggah daftar kedatangan tamu (*arrival list*) dalam format CSV untuk memperoleh skoring risiko massal, total nilai pendapatan berisiko dalam IDR maupun EUR, penyaringan prioritas tindak lanjut, dan unduhan hasil CSV siap pakai.
3. **Tata Kelola & Performa Model:** Memaparkan tabel komparasi *5-Fold CV* enam algoritma serta galeri visualisasi diagnostik ilmiah 300 DPI (`reports/figures/`).

Untuk kestabilan *deployment* lokal dan kompatibilitas lintas-OS tanpa risiko gangguan DLL eksternal, bundel *serving* (`models/hotel_cancellation_pipeline.joblib` & `.pkl`) disinkronkan menggunakan `HistGradientBoostingClassifier` terkalibrasi dari `scikit-learn` yang menghasilkan performa sangat kompetitif pada data uji (**ROC-AUC lokal 0,9060**, **PR-AUC 0,7861**, **Akurasi 84,18%**, dan **F1 72,32%** pada $\tau = 0,41$).

![Gambar 3. Antarmuka Dashboard OkupansiAI bergaya Power BI (Streamlit) dengan konversi IDR ↔ EUR, XAI, dan Simulator Retensi.](../slides/assets/okupansiai_app_demo.png)
*Gambar 3. Antarmuka Dashboard OkupansiAI bergaya Power BI (Streamlit) dengan konversi IDR ↔ EUR, XAI, dan Simulator Retensi.*

### 4.5 Verifikasi Kualitas Perangkat Lunak (Pytest) & Matriks Kepatuhan Capstone

Kualitas kode *end-to-end* diverifikasi secara otomatis menggunakan empat pengujian terpadu pada `tests/test_pipeline.py` (**`4/4 passed`**), bersama pemetaan bukti pemenuhan seluruh indikator capaian UAS pada **Tabel 12**.

**Tabel 12. Hasil Pengujian Otomatis Pytest (4/4) dan Matriks Kepatuhan Indikator Capaian Capstone**

| Aspek Uji / Indikator Rubrik | Bukti Implementasi & Modul Terkait | Hasil Verifikasi Empiris |
| :--- | :--- | :--- |
| Uji 1: Kebersihan Antarmuka Nol Emoji | `test_zero_emojis_in_app_and_src` (`app/*.py`, `src/*.py`) | **LULUS (`PASSED`)** — Nol karakter emoji terdeteksi di seluruh aplikasi & kode. |
| Uji 2: Eliminasi *Target Leakage* & Audit | `test_raw_audit_leakage_removal_and_cleaning` (`src/data_prep.py`) | **LULUS (`PASSED`)** — `reservation_status*` & `arrival_date_year` terhapus; ADR & tamu valid. |
| Uji 3: Integritas *Split* & 6 Fitur Domain | `test_stratified_split_and_feature_engineering` (`src/data_prep.py`) | **LULUS (`PASSED`)** — Proporsi batal latih vs uji identik (`selisih < 0,5%`); fitur domain valid. |
| Uji 4: Inferensi `.joblib/.pkl`, XAI & *What-If* | `test_serving_model_inference_and_explainability` (`src/explainability.py`) | **LULUS (`PASSED`)** — `p_low < p_high`, 5 faktor XAI tervalidasi, rekomendasi retensi aktif. |
| Komparasi ≥ 2 Algoritma & Landasan Teori | 6 keluarga algoritma di `src/modeling.py` + formulasi matematis BAB II | **Terpenuhi** — Logistic Regression, CART, RF, HistGB, XGBoost, & LightGBM. |
| Luaran Lengkap (Notebook, App, GitHub, Slide, Laporan) | `notebooks/*.ipynb` (output Kaggle), Streamlit UI, GitHub `main`/`dev`, PDF Slide, Laporan MD/DOCX | **Terpenuhi** — Seluruh artefak sinkron dan tervalidasi. |

## BAB V — Hasil, Evaluasi, dan Pembahasan

### 5.1 Analisis Komparatif Enam Algoritma pada 5-Fold Stratified Cross-Validation

Benchmark *5-Fold Stratified Cross-Validation* pada himpunan latih ($N = 69.782$ reservasi) memperlihatkan perbedaan kapasitas pemodelan interaksi non-linier antar keenam algoritma (**Tabel 13** dan **Gambar 4**).

**Tabel 13. Hasil Benchmark 5-Fold Stratified Cross-Validation Enam Algoritma Kandidat (N_train = 69.782)**

| Algoritma | CV ROC-AUC | CV PR-AUC | CV F1 | CV Prec. | CV Rec. | CV Brier | Waktu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LightGBM** | 0,9034 ± 0,0037 | 0,7841 ± 0,0069 | 0,7115 | 0,6227 | 0,8298 | 0,1257 | 16,58 dtk |
| HistGradientBoosting | 0,9012 ± 0,0034 | 0,7786 ± 0,0058 | 0,7063 | 0,6136 | 0,8321 | 0,1284 | 45,46 dtk |
| XGBoost | 0,8988 ± 0,0038 | 0,7750 ± 0,0063 | 0,7032 | 0,6083 | 0,8334 | 0,1314 | 20,19 dtk |
| Random Forest | 0,8871 ± 0,0050 | 0,7508 ± 0,0088 | 0,6765 | 0,5619 | 0,8499 | 0,1398 | 46,43 dtk |
| Decision Tree | 0,8582 ± 0,0047 | 0,6471 ± 0,0087 | 0,6345 | 0,4941 | 0,8865 | 0,1579 | 8,09 dtk |
| Logistic Regression | 0,8440 ± 0,0052 | 0,6768 ± 0,0068 | 0,6328 | 0,5261 | 0,7939 | 0,1648 | 51,77 dtk |

Tiga pola ilmiah menonjol dari **Tabel 13**: (1) **Logistic Regression** tertinggal (CV ROC-AUC `0,8440`; PR-AUC `0,6768`; waktu latih paling lambat `51,77` detik akibat matriks *One-Hot* berdimensi lebar), karena pembatalan hotel dipengaruhi interaksi non-linier antara jarak hari pemesanan, negara asal, segmen pasar, dan tarif ADR (Falk & Vieru, 2018); (2) **Decision Tree** mencapai waktu latih tercepat (`8,09` detik) namun terbatasi PR-AUC `0,6471` karena varians tinggi pohon tunggal, sementara **Random Forest** membaik tajam ke ROC-AUC `0,8871` dan PR-AUC `0,7508` (Breiman, 2001); serta (3) ketiga model **Gradient Boosting** mendominasi papan atas dengan **LightGBM** menempati peringkat pertama pada **seluruh metrik utama** (`ROC-AUC 0,9034 ± 0,0037`; `PR-AUC 0,7841 ± 0,0069`; `F1 0,7115`; `Brier 0,1257`) dalam waktu hanya `16,58` detik—hampir tiga kali lebih cepat daripada `HistGradientBoosting` (`45,46` detik) dan `Logistic Regression` (`51,77` detik) berkat efisiensi teknik *GOSS* dan *EFB* (Ke et al., 2017; Chen et al., 2023).

![Gambar 4. Perbandingan performa 5-Fold Stratified CV ROC-AUC dan PR-AUC antar enam algoritma prediksi pembatalan.](figures/fig3_cv_model_benchmark.png)
*Gambar 4. Perbandingan performa 5-Fold Stratified CV ROC-AUC dan PR-AUC antar enam algoritma prediksi pembatalan.*

### 5.2 Evaluasi Data Uji Hold-Out dan Pembuktian Matematis Lengkap Tiga Skenario Threshold

Pengujian final pada himpunan uji *hold-out* ($N = 17,446$ reservasi unik; `12,644` hadir aktual dan `4,802` batal aktual) mengukuhkan kemampuan generalisasi **LightGBM** terkalibrasi isotonik: **Test ROC-AUC mencapai `0,9113`** (melampaui CV `0,9034`), **PR-AUC `0,7975`**, dan **Brier Score turun menjadi `0,1060`** (Brier, 1950; Niculescu-Mizil & Caruana, 2005). Ikhtisar hasil pada ketiga skenario *threshold* dan *serving* lokal dirangkum pada **Tabel 14**, dilanjutkan pembuktian matematis lengkap setiap metrik klasifikasi.

**Tabel 14. Performa Evaluasi Data Uji Hold-Out (N = 17,446) Lintas Skenario Threshold & Serving Lokal**

| Skenario Pengoperasian | Thr | ROC-AUC | PR-AUC | Brier | Akurasi | Precision | Recall | F1-Score | TN / FP / FN / TP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Default Standar | 0,50 | 0,9113 | 0,7975 | 0,1060 | **84,72%** | **74,80%** | 67,12% | 70,75% | 11,558 / 1,086 / 1,579 / 3,223 |
| **Optimal F1-Score** | **0,40** | **0,9113** | **0,7975** | **0,1060** | 84,51% | 69,96% | 76,63% | **73,15%** | **11,064 / 1,580 / 1,122 / 3,680** |
| **Optimal Biaya (4:1)** | **0,21** | 0,9113 | 0,7975 | 0,1060 | 78,52% | 56,87% | **90,80%** | 69,94% | 9,338 / 3,306 / 442 / 4,360 |
| Local Serving (`HistGB`) | 0,41 | 0,9060 | 0,7861 | 0,1092 | 84,18% | 69,76% | 75,07% | 72,32% | 11.081 / 1.563 / 1.197 / 3.605 |

**Skenario A — Ambang Optimal F1-Score ($\tau = 0,40$):** Menghasilkan kuadran `TN = 11,064`, `FP = 1,580`, `FN = 1,122`, dan `TP = 3,680` pada $N = 17,446$ reservasi uji (`TN + FP = 12,644` tamu hadir aktual; `FN + TP = 4,802` reservasi batal aktual).

$$\text{Accuracy} = \frac{3,680 + 11,064}{17,446} = \frac{14,744}{17,446} = 0,845122 \; (84,51\%) \quad [\text{sklearn: } 84,51\%]$$

$$\text{Precision} = \frac{3,680}{3,680 + 1,580} = \frac{3,680}{5,260} = 0,699620 \; (69,96\%) \quad [\text{sklearn: } 69,96\%]$$

$$\text{Recall} = \frac{3,680}{3,680 + 1,122} = \frac{3,680}{4,802} = 0,766347 \; (76,63\%) \quad [\text{sklearn: } 76,63\%]$$

$$\text{Specificity} = \frac{11,064}{12,644} = 0,875040 \; (87,50\%), \qquad F_1 = \frac{2 \times 0,699620 \times 0,766347}{0,699620 + 0,766347} = 0,731465 \; (73,15\%) \quad [\text{sklearn: } 73,15\%]$$

**Skenario B — Ambang Default Standar ($\tau = 0,50$):** Menghasilkan kuadran `TN = 11,558`, `FP = 1,086`, `FN = 1,579`, dan `TP = 3,223` pada $N = 17,446$ reservasi uji (`TN + FP = 12,644` tamu hadir aktual; `FN + TP = 4,802` reservasi batal aktual).

$$\text{Accuracy} = \frac{3,223 + 11,558}{17,446} = \frac{14,781}{17,446} = 0,847243 \; (84,72\%) \quad [\text{sklearn: } 84,72\%]$$

$$\text{Precision} = \frac{3,223}{3,223 + 1,086} = \frac{3,223}{4,309} = 0,747969 \; (74,80\%) \quad [\text{sklearn: } 74,80\%]$$

$$\text{Recall} = \frac{3,223}{3,223 + 1,579} = \frac{3,223}{4,802} = 0,671179 \; (67,12\%) \quad [\text{sklearn: } 67,12\%]$$

$$\text{Specificity} = \frac{11,558}{12,644} = 0,914109 \; (91,41\%), \qquad F_1 = \frac{2 \times 0,747969 \times 0,671179}{0,747969 + 0,671179} = 0,707496 \; (70,75\%) \quad [\text{sklearn: } 70,75\%]$$

**Skenario C — Ambang Optimal Biaya Bisnis (4:1) ($\tau = 0,21$):** Menghasilkan kuadran `TN = 9,338`, `FP = 3,306`, `FN = 442`, dan `TP = 4,360` pada $N = 17,446$ reservasi uji (`TN + FP = 12,644` tamu hadir aktual; `FN + TP = 4,802` reservasi batal aktual).

$$\text{Accuracy} = \frac{4,360 + 9,338}{17,446} = \frac{13,698}{17,446} = 0,785166 \; (78,52\%) \quad [\text{sklearn: } 78,52\%]$$

$$\text{Precision} = \frac{4,360}{4,360 + 3,306} = \frac{4,360}{7,666} = 0,568745 \; (56,87\%) \quad [\text{sklearn: } 56,87\%]$$

$$\text{Recall} = \frac{4,360}{4,360 + 442} = \frac{4,360}{4,802} = 0,907955 \; (90,80\%) \quad [\text{sklearn: } 90,80\%]$$

$$\text{Specificity} = \frac{9,338}{12,644} = 0,738532 \; (73,85\%), \qquad F_1 = \frac{2 \times 0,568745 \times 0,907955}{0,568745 + 0,907955} = 0,699390 \; (69,94\%) \quad [\text{sklearn: } 69,94\%]$$

Seluruh hasil perhitungan manual pada ketiga ambang batas terbukti **identik 100% (`0,0000` selisih pembulatan)** terhadap keluaran `scikit-learn`. Diagnostik kurva ROC, PR, *Reliability Diagram*, dan *Confusion Matrix* uji ditampilkan pada **Gambar 5**.

![Gambar 5. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix uji.](figures/fig4_test_diagnostics.png)
*Gambar 5. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix uji.*

### 5.3 Analisis Kesalahan (Tipe I vs Tipe II) & Simulasi Dampak Ekonomi Lima Kebijakan Hotel

Dalam operasional *hospitality revenue management*, kesalahan Tipe II (*False Negative* — gagal mendeteksi tamu batal) berujung pada kamar kosong tak terjual dengan kerugian 4× lebih besar ketimbang biaya tindak lanjut konfirmasi/retensi pada *False Positive* (Talluri & van Ryzin, 2004; Elkan, 2001). Pada *threshold* optimal F1 ($\tau = 0,40$), model mencatat `FN = 1.122` reservasi batal yang terlewat (*FNR* `{fmt_pct(cm_f1['fnr'])}`). Ketika ambang digeser sesuai prinsip risiko Bayes ke $\tau^* = 0,21$, model berhasil menangkap **4.360 dari 4.802 pembatalan aktual (*Recall 90,80%*)** dan menekan `FN` secara drastis menjadi hanya **`442` kasus**. Akibatnya, total eksposur biaya kerugian *spoilage* dan retensi menyusut **73,58%** dibandingkan kebijakan pasif tanpa model (**Tabel 15** dan **Gambar 6**).

**Tabel 15. Simulasi Dampak Ekonomi Lima Kebijakan Operasional Hotel pada Data Uji (N = 17,446, FN:FP = 4:1)**

| Kebijakan Operasional | FN (Kamar Hangus) | FP (Alarm Palsu) | Biaya FN (×4) | Biaya FP (×1) | Total Biaya (Unit) | Reduksi vs Pasif |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Pasif Tanpa Model (*No Action*) | 4,802 | 0 | 19,208 | 0 | 19,208 | 0,00% (*Baseline*) |
| 2. Intervensi Semua (*Flag All*) | 0 | 12,644 | 0 | 12,644 | 12,644 | 34,17% |
| 3. ML Standar ($\tau = 0,50$) | 1,579 | 1,086 | 6,316 | 1,086 | 7,402 | 61,46% |
| 4. ML Optimal F1 ($\tau = 0,40$) | 1,122 | 1,580 | 4,488 | 1,580 | 6,068 | 68,41% |
| **5. ML Optimal Biaya ($\tau = 0,21$)** | **442** | 3,306 | 1,768 | 3,306 | **5,074** | **73,58%** |

![Gambar 6. Kurva optimasi ambang keputusan berbasis biaya asimetris (4:1) dan F1-Score.](figures/fig5_threshold_cost_optimization.png)
*Gambar 6. Kurva optimasi ambang keputusan berbasis biaya asimetris (4:1) dan F1-Score.*

### 5.4 Pembahasan Studi Ablasi Pre-Allocation (Tanpa Deposit Type & Assigned Room Type)

Seperti telah dianalisis pada Sub-bab 3.4, variabel internal `deposit_type` (khususnya anomali pencatatan PMS `Non Refund`) serta `assigned_room_type` / `is_room_reassigned` sering kali ditetapkan atau berubah setelah reservasi diproses oleh meja depan (*front-desk allocation*). Untuk menguji ketahanan ilmiah model pada skenario murni ***Pre-Allocation*** saat tamu baru saja mengisi formulir pemesanan daring, dilakukan studi ablasi dengan membuang `deposit_type`, `assigned_room_type`, dan `is_room_reassigned`. Hasil perbandingan pada **Tabel 16** menunjukkan bahwa model tetap mempertahankan **ROC-AUC `0,8920`** (`-0,0193`), **PR-AUC `0,7580`**, dan **Akurasi `83,02%`**, membuktikan bahwa kekuatan prediksi **OkupansiAI** bertumpu kokoh pada atribut perilaku pemesanan (`lead_time`, parkir, permintaan khusus, kanal OTA, histori tamu) dan bukan artifak kebijakan deposit semata (Sánchez-Medina & C-Sánchez, 2020; Chen et al., 2023).

**Tabel 16. Komparasi Studi Ablasi Pre-Allocation vs Model Penuh pada Data Uji (tau = 0,50, N = 17,446)**

| Metrik Evaluasi Uji | Model Penuh (thr=0,50) | Model Pre-Allocation (Tanpa Deposit & Room Assign) | Selisih (Delta) | Interpretasi Operasional |
| :--- | :--- | :--- | :--- | :--- |
| ROC-AUC | 0,9113 | 0,8920 | -0,0193 | Degradasi sangat kecil (`< 0,02`); model tetap tangguh pra-alokasi. |
| PR-AUC | 0,7975 | 0,7580 | -0,0395 | Presisi prediksi kelas batal minoritas tetap kuat. |
| Brier Score | 0,1060 | 0,1171 | +0,0111 | Kalibrasi probabilitas hanya bergeser `0,0111`. |
| Akurasi | 84,72% | 83,02% | -1,70% | Akurasi tetap solid di kisaran 83% sebelum penentuan kamar. |
| Precision | 74,80% | 72,98% | -1,82% | Ketepatan peringatan risiko tetap sangat tinggi (~73%). |
| Recall | 67,12% | 60,85% | -6,27% | Penurunan `6,27%` mencerminkan kontribusi tambahan `is_room_reassigned`. |
| Confusion Matrix | 11,558/1,086/1,579/3,223 | 11,562/1,082/1,880/2,922 | +301 FN | Pengurangan `301 FN` ketika sinyal alokasi kamar tersedia. |

### 5.5 Interpretabilitas Global (TreeSHAP Top-10) dan Evaluasi Detail Tiga Profil Reservasi

Pemeringkatan kontribusi fitur melalui *TreeSHAP* (**Gambar 7** dan **Gambar 8**) menegaskan relevansi operasional prediktor perhotelan (Lundberg & Lee, 2017; Lundberg et al., 2020; Chen et al., 2023). Peringkat pertama ditempati **`required_car_parking_spaces` (`0,85348`)**—tamu yang secara eksplisit meminta slot parkir mobil hampir pasti hadir secara fisik. Posisi berikutnya diisi oleh **`country_PRT` (`0,81970`)**, **`lead_time` (`0,52195`)** (pemesanan berbulan-bulan sebelum kedatangan jauh lebih rentan berubah rencana), **`market_segment_Online TA` (`0,51848`)** (kanal OTA dengan pembatalan gratis), dan **`total_of_special_requests` (`0,42252`)** (makin banyak permintaan khusus menandakan keseriusan menginap). Fitur rekayasa **`is_room_reassigned` (`0,36256`)** dan **`adr` (`0,34026`)** melengkapi tujuh besar determinan global.

![Gambar 7. Peringkat 12 fitur paling berpengaruh secara global pada model LightGBM (Mean Absolute SHAP).](figures/fig6_feature_importance.png)
*Gambar 7. Peringkat 12 fitur paling berpengaruh secara global pada model LightGBM (Mean Absolute SHAP).*

![Gambar 8. SHAP Beeswarm Plot yang memvisualisasikan arah dampak setiap nilai fitur terhadap risiko pembatalan.](figures/fig7_shap_beeswarm.png)
*Gambar 8. SHAP Beeswarm Plot yang memvisualisasikan arah dampak setiap nilai fitur terhadap risiko pembatalan.*

Konsistensi klasifikasi model diuji pada tiga skenario reservasi nyata (disertai ekuivalen Rupiah pada kurs Rp 17.000/EUR) dalam **Tabel 17**.

**Tabel 17. Spesifikasi Parameter, Probabilitas Terkalibrasi, dan Tindakan Retensi Tiga Profil Reservasi**

| Dimensi Reservasi | Kasus 1 — Risiko Rendah | Kasus 2 — Perbatasan (OTA) | Kasus 3 — Risiko Tinggi (Grup) |
| :--- | :--- | :--- | :--- |
| Properti & Bulan Tiba | `Resort Hotel` | Mei (`20`) | `City Hotel` | Agustus (`33`) | `City Hotel` | Juli (`29`) |
| Jarak Pesan (`Lead Time`) | `5 hari` | 3 malam (1 wknd, 2 wkdy) | `95 hari` | 3 malam (1 wknd, 2 wkdy) | `240 hari` | 5 malam (2 wknd, 3 wkdy) |
| Tarif & Nilai Reservasi | EUR 95/mlm (Rp 4.845.000) | EUR 135/mlm (Rp 6.885.000) | EUR 115/mlm (Rp 9.775.000) |
| Segmen, Deposit, & Negara | `Direct` | `No Deposit` | `PRT` | `Online TA` | `No Deposit` | `FRA` | `Groups` | `Non Refund` | `PRT` |
| Loyalitas, Parkir, & Khusus | Repeat `1` (3× sukses) | Parkir `1` | Req `2` | Baru `0` | Parkir `0` | Req `0` | Baru `0` (2× batal) | Parkir `0` | Req `0` |
| **Probabilitas Pembatalan** | **0,00%** | **81,87%** | **100,00%** |
| Rekomendasi Kebijakan Hotel | **Konfirmasi Standar** (*Check-In Aman*) | **Konfirmasi Ulang H-3 / DP Ringan** | **Wajib Jaminan Deposit / Overbooking Buffer** |

### 5.6 Analisis Kritis, Model Card, Etika Non-Discriminatory Retention, & Mitigasi Drift Musiman

Kekuatan utama **OkupansiAI** terletak pada kepatuhan penuh bebas *target leakage*, ketangguhan model pada studi ablasi *Pre-Allocation* (`ROC-AUC 0,8920`), efisiensi pengurangan biaya *spoilage* hingga `73,58%`, serta operasionalisasi langsung ke dalam antarmuka bergaya *Power BI* berbahasa Indonesia. Walaupun demikian, analisis kritis atas aspek etika dan validitas jangka panjang perlu diperhatikan oleh pengelola hotel sebelum penerapan penuh di lapangan (Morales & Wang, 2010; António et al., 2019a):

1. **Etika Retensi Non-Diskriminatif (`country_PRT`):** Karena fitur `country` menduduki peringkat tinggi di *TreeSHAP* akibat karakteristik demografi hotel di Portugal, kebijakan penagihan deposit atau penolakan kamar **tidak boleh** didasarkan secara diskriminatif pada kewarganegaraan tamu semata. Penggunaan skor wajib diarahkan pada intervensi layanan proaktif (misalnya pesan konfirmasi ramah, *upselling* antar-jemput, atau *special-request engagement*).
2. **Batas Validitas & *Domain Shift* Pasar Indonesia:** Data latih berasal dari properti hotel Eropa sebelum era pandemi (denominasi EUR). Pengelola hotel di Indonesia disarankan melakukan pelatihan ulang berkala memakai log PMS lokal minimal per enam bulan agar pola musiman libur nasional serta sensitivitas kurs **IDR ↔ EUR** tetap relevan.
3. **Pemantauan *Seasonal Drift* & Kalibrasi:** Dinamika saluran OTA dapat berubah cepat (misalnya peluncuran promo *pay-at-hotel*). Pemantauan *Population Stability Index (PSI)* pada `lead_time`, `adr`, dan proporsi `Online TA` perlu dijalankan secara bulanan agar kurva kalibrasi isotonik tetap akurat.

## BAB VI — Kesimpulan dan Saran

### 6.1 Kesimpulan

Berdasarkan keseluruhan eksperimen dan verifikasi sistem **OkupansiAI**, dapat ditarik lima kesimpulan inti:

1. Audit forensik dan pembersihan deterministik berhasil memurnikan *Hotel Booking Demand Dataset* dari 119.390 reservasi mentah menjadi **87.228 reservasi unik bersih** (prevalensi pembatalan 27,52%) dengan menghapus total kolom bocor `reservation_status*`, menyingkirkan 31.994 duplikat, mengonversi ID ke `has_agent`/`has_company`, dan merancang enam fitur domain perhotelan bebas kebocoran data.
2. Komparasi enam algoritma melalui *5-Fold Stratified CV* menempatkan **LightGBM** sebagai model terbaik (`CV ROC-AUC 0,9034 ± 0,0037`; `PR-AUC 0,7841`; meningkat ke `CV ROC-AUC 0,9057` pasca-*tuning* `RandomizedSearchCV`), mengungguli *HistGradientBoosting* (`0,9012`), *XGBoost* (`0,8988`), *Random Forest* (`0,8871`), *Decision Tree* (`0,8582`), dan *Logistic Regression* (`0,8440`) dalam waktu komputasi hampir 3× lebih efisien.
3. Pada evaluasi *hold-out* ($N = 17.446$), model terkalibrasi isotonik meraih **ROC-AUC 0,9113**, **PR-AUC 0,7975**, **Brier Score 0,1060**, serta **F1-Score 73,15%** dan **Akurasi 84,51%** pada $\tau = 0,40$, dengan substitusi manual *Confusion Matrix* pada ketiga ambang batas terbukti identik 100% terhadap `scikit-learn`. Optimasi *threshold* berbasis biaya 4:1 ($\tau = 0,21$) menangkap **90,80%** pembatalan dan memangkas eksposur kerugian hingga **73,58%**.
4. Uji ablasi *Pre-Allocation* tanpa `deposit_type` dan `assigned_room_type` tetap mempertahankan **ROC-AUC 0,8920**, sementara analisis *TreeSHAP* mengungkap `required_car_parking_spaces`, `country_PRT`, `lead_time`, dan `market_segment_Online TA` sebagai penentu utama serta memvalidasi ketiga kasus reservasi (`0,00%`, `81,87%`, dan `100,00%`).
5. Seluruh *pipeline* terkalibrasi dan XAI berhasil diwujudkan menjadi dashboard **OkupansiAI** bertema *Power BI* (`IDR ↔ EUR`, simulator *What-If*, *Batch CSV*) serta terverifikasi penuh melalui pengujian otomatis (`pytest 4/4 passed`).

### 6.2 Keterbatasan dan Saran Pengembangan

1. **Jangka Pendek — Adaptasi Data PMS Lokal Indonesia & Pelaporan Musiman:** Melatih ulang model menggunakan catatan transaksi PMS hotel domestik berdenominasi IDR dengan kalender hari libur nasional dan musim liburan sekolah agar prediksi tingkat hunian lebih kontekstual.
2. **Jangka Menengah — Integrasi Model *Dynamic Overbooking* & API PMS Real-Time:** Menghubungkan keluaran probabilitas terkalibrasi **OkupansiAI** ke dalam modul kalkulasi *expected marginal seat/room revenue* guna merekomendasikan batas *safe overbooking* harian secara otomatis (Talluri & van Ryzin, 2004; António et al., 2019a).
3. **Jangka Panjang — Pemodelan Survival & Horizon Waktu Dinamis:** Mengembangkan model *survival analysis* berbasis *time-to-cancellation* untuk memprediksi bukan sekadar apakah reservasi batal, melainkan kapan pembatalan diperkirakan terjadi sepanjang jendela `lead_time` (Morales & Wang, 2010; Chen et al., 2023).

## Daftar Pustaka

1. António, N., de Almeida, A., & Nunes, L. (2017). Predicting hotel booking cancellations to decrease uncertainty and increase revenue. *Tourism & Management Studies*, *13*(2), 25–39.
2. António, N., de Almeida, A., & Nunes, L. (2019a). An automated machine learning based decision support system to predict hotel booking cancellations. *Data Science Journal*, *18*(1), 32.
3. António, N., de Almeida, A., & Nunes, L. (2019b). Hotel booking demand datasets. *Data in Brief*, *22*, 41–49.
4. Bishop, C. M. (2006). *Pattern recognition and machine learning*. Springer.
5. Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5–32.
6. Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). *Classification and regression trees*. Wadsworth.
7. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, *78*(1), 1–3.
8. Chen, S., Ngai, E. W. T., Ku, Y., Xu, Z., Gou, X., & Zhang, C. (2023). Prediction of hotel booking cancellations: Integration of machine learning and probability model based on interpretable feature interaction. *Decision Support Systems*, *170*, 113959. https://doi.org/10.1016/j.dss.2023.113959
9. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
10. Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)*, 973–978.
11. Falk, M., & Vieru, M. (2018). Modelling the cancellation behaviour of hotel guests. *International Journal of Contemporary Hospitality Management*, *30*(10), 3100–3116.
12. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, *27*(8), 861–874.
13. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, *29*(5), 1189–1232.
14. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer.
15. Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). John Wiley & Sons.
16. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, *6*(4), Article 15, 1–21. https://doi.org/10.1145/2382577.2382579
17. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, *30*, 3146–3154.
18. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, *2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
19. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774.
20. Morales, D. R., & Wang, J. (2010). Forecasting cancellation rates for services booking revenue management using data mining. *European Journal of Operational Research*, *202*(2), 554–562. https://doi.org/10.1016/j.ejor.2009.06.006
21. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625–632.
22. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.
23. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, *10*(3), e0118432.
24. Sánchez-Medina, A. J., & C-Sánchez, E. (2020). Using machine learning and big data for efficient forecasting of hotel booking cancellations. *International Journal of Hospitality Management*, *89*, 102546.
25. Talluri, K. T., & van Ryzin, G. J. (2004). *The theory and practice of revenue management*. Springer.
