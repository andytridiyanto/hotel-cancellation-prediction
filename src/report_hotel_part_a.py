"""Part A content builder for OkupansiAI (Cover, Bilingual Abstracts, Exec Summary, BAB I-III)."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    AUTHOR_INFO,
    DEFAULT_EUR_TO_IDR,
    FIGURES_DIR,
    KAGGLE_DATASET_REF,
    KAGGLE_NOTEBOOK_REF,
    PROCESSED_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_prep import add_engineered_features
from src.report_engine import (
    BulletListBlock,
    CoverPageBlock,
    DocBlock,
    EquationBlock,
    FigureBlock,
    HeadingBlock,
    ParagraphBlock,
    TableBlock,
    fmt_eur,
    fmt_idr_from_eur,
    fmt_int,
    fmt_num,
    fmt_pct,
)

KEY_NUMERIC_EDA_COLS = [
    "lead_time",
    "adr",
    "stays_in_week_nights",
    "stays_in_weekend_nights",
    "total_nights",
    "total_guests",
    "estimated_revenue",
    "previous_cancellations",
    "prior_cancel_ratio",
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "is_room_reassigned",
]

CATEGORICAL_AUDIT_COLS = [
    ("hotel", "Tipe Properti Hotel"),
    ("deposit_type", "Kebijakan Deposit Awal"),
    ("market_segment", "Segmen Pasar Pemesanan"),
    ("customer_type", "Kategori Tamu"),
    ("is_repeated_guest", "Status Tamu Berulang (0/1)"),
]


def compute_hotel_empirical_stats() -> Dict[str, Any]:
    """Compute exact descriptive, class-conditional, categorical, and split statistics."""
    clean_csv = PROCESSED_DIR / "hotel_bookings_cleaned.csv"
    if not clean_csv.exists():
        return {"stats_rows": [], "class_comp_rows": [], "cat_rows": [], "split_dist": {}}

    df = pd.read_csv(clean_csv)
    df_feat = add_engineered_features(df)
    cols = [c for c in KEY_NUMERIC_EDA_COLS if c in df_feat.columns]

    desc = df_feat[cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats_rows: List[Dict[str, Any]] = []
    class_comp_rows: List[Dict[str, Any]] = []

    for feat, row in desc.iterrows():
        stats_rows.append(
            {
                "feature": str(feat),
                "count": int(row["count"]),
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "min": float(row["min"]),
                "q1": float(row["25%"]),
                "median": float(row["50%"]),
                "q3": float(row["75%"]),
                "max": float(row["max"]),
            }
        )
        s0 = df_feat.loc[df_feat[TARGET_COL] == 0, str(feat)].dropna()
        s1 = df_feat.loc[df_feat[TARGET_COL] == 1, str(feat)].dropna()
        corr_r = float(df_feat[[str(feat), TARGET_COL]].dropna().corr().iloc[0, 1])
        class_comp_rows.append(
            {
                "feature": str(feat),
                "mean_0": float(s0.mean()),
                "median_0": float(s0.median()),
                "mean_1": float(s1.mean()),
                "median_1": float(s1.median()),
                "corr_r": corr_r,
            }
        )

    cat_rows: List[Dict[str, Any]] = []
    n_total = len(df_feat)
    for col_key, col_label in CATEGORICAL_AUDIT_COLS:
        if col_key not in df_feat.columns:
            continue
        grp = df_feat.groupby(col_key)[TARGET_COL].agg(["count", "sum", "mean"]).sort_values("count", ascending=False)
        for cat_val, r in grp.iterrows():
            cat_label = ("Tamu Baru (0)" if str(cat_val) == "0" else "Tamu Berulang (1)") if col_key == "is_repeated_guest" else str(cat_val)
            cat_rows.append(
                {
                    "group": col_label,
                    "col_key": col_key,
                    "category": cat_label,
                    "count": int(r["count"]),
                    "pct_share": float(r["count"] / n_total),
                    "cancel_count": int(r["sum"]),
                    "cancel_rate": float(r["mean"]),
                }
            )

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    _, _, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    split_dist = {
        "clean_0": int((y == 0).sum()),
        "clean_1": int((y == 1).sum()),
        "clean_pct_1": float((y == 1).mean() * 100.0),
        "train_0": int((y_train == 0).sum()),
        "train_1": int((y_train == 1).sum()),
        "train_pct_1": float((y_train == 1).mean() * 100.0),
        "test_0": int((y_test == 0).sum()),
        "test_1": int((y_test == 1).sum()),
        "test_pct_1": float((y_test == 1).mean() * 100.0),
    }
    return {
        "stats_rows": stats_rows,
        "class_comp_rows": class_comp_rows,
        "cat_rows": cat_rows,
        "split_dist": split_dist,
    }


def _hotel_literature_matrix_rows() -> List[List[str]]:
    """Return 7 verified hospitality/RM literature studies compared against OkupansiAI (Table 2)."""
    return [
        [
            "Talluri & van Ryzin (2004)",
            "Monograf *Revenue Management* industri jasa & hotel",
            "Model Probabilistik *Overbooking*, *Spoilage*, & *Capacity Control*",
            "Merumuskan landasan matematis perdagangan antara kerugian kamar kosong vs biaya penolakan tamu.",
            "Menjadi dasar matriks biaya asimetris `4:1` pada proyek ini dengan kalibrasi ML modern.",
        ],
        [
            "Morales & Wang (2010)",
            "Data *Passenger Name Record (PNR)* industri jasa reservasi",
            "Data Mining Klasifikasi & Estimasi Probabilitas Pembatalan",
            "Menunjukkan prediktor pembatalan berubah dinamis mengikuti *booking horizon* (*lead time*).",
            "Diperluas proyek ini memakai 6 model GBDT + kalibrasi isotonik + XAI lokal.",
        ],
        [
            "António, de Almeida, & Nunes (2017)",
            "Data PMS hotel resor & kota Portugal",
            "Klasifikasi ML untuk Peramalan *Net Demand*",
            "Pembatalan tak terprediksi menurunkan efisiensi harga dan akurasi okupansi kamar.",
            "Belum membandingkan 6 algoritma, uji ablasi *pre-allocation*, maupun aplikasi prototipe.",
        ],
        [
            "Falk & Vieru (2018)",
            "Dataset reservasi hotel Eropa multi-segmen",
            "Model Ekonometrika *Probit* & Determinan Perilaku",
            "Mengonfirmasi signifikansi `lead_time`, kanal *Online TA*, serta tarif kamar `ADR`.",
            "Model linier parametrik kurang menangkap interaksi non-linier fitur kategorikal kompleks.",
        ],
        [
            "António, de Almeida, & Nunes (2019a, 2019b)",
            "Data riil *Hotel Booking Demand* (119.390 baris)",
            "AutoML Decision Support System & Dokumentasi Dataset PMS",
            "Membuktikan sistem ML efektif pada hotel riil serta memperingatkan risiko `reservation_status`.",
            "Tidak menyertakan *threshold* berbasis biaya 4:1 maupun kalkulator *What-If* bagi staf awam.",
        ],
        [
            "Sánchez-Medina & C-Sánchez (2020)",
            "Reservasi hotel skala besar (fitur pra-kedatangan)",
            "Random Forest, XGBoost, SVM, ANN",
            "Menegaskan model ML tetap akurat tanpa variabel internal pasca-transaksi.",
            "Belum mengintegrasikan kalibrasi isotonik *PAVA* dan analisis *TreeSHAP* terpadu.",
        ],
        [
            "Chen et al. (2023)",
            "Dataset reservasi perhotelan multi-atribut",
            "Integrasi ML + Model Probabilitas Interaksi Fitur Terinterpretasi",
            "Menekankan pentingnya interaksi fitur (*lead time*, deposit, spesial request) yang transparan.",
            "Belum menyajikan studi ablasi *Pre-Allocation* dan *dashboard* **IDR ↔ EUR** siap pakai.",
        ],
        [
            "**OkupansiAI (2026)**",
            "**Hotel Booking Demand (87.228 reservasi unik bersih)**",
            "**6 Model + LightGBM Tuned + Isotonic + Cost 4:1 + TreeSHAP**",
            "**ROC-AUC 0,9113, PR-AUC 0,7975, reduksi biaya 73,58%, ablasi Pre-Alloc 0,8920.**",
            "**Menyatukan eliminasi leakage ketat, bukti matematis, XAI, & UI Power BI IDR/EUR.**",
        ],
    ]


def _hotel_data_dictionary_rows() -> List[List[str]]:
    """Concise comprehensive data dictionary grouping raw schema, eliminated leakage, and 6 engineered features."""
    return [
        ["`is_canceled`", "**Target Biner**", "Asli", "`0` = Tamu Hadir (72,48% bersih), `1` = Dibatalkan (27,52%).", "Target klasifikasi biner terstratifikasi."],
        ["`reservation_status`, `reservation_status_date`", "Kategorikal / Tgl", "**Dihapus (Leak)**", "Status akhir (`Check-Out`, `Canceled`, `No-Show`) pasca-kejadian.", "**Dihapus mutlak** guna mencegah 100% *target leakage*."],
        ["`arrival_date_year`", "Numerik (Int)", "**Dihapus**", "Tahun kalender historis kedatangan (2015–2017).", "Dihapus agar model tidak menghafal artefak tahun lalu."],
        ["`agent`, `company` → `has_agent`, `has_company`", "ID → Biner (0/1)", "Rekayasa", "ID agensi (13,69% kosong) & korporat (94,31% kosong).", "Dikonversi ke indikator biner bermakna; ID mentah dibuang."],
        ["`hotel`", "Kategorikal", "Asli", "Tipe properti: `City Hotel` (61,07%) vs `Resort Hotel` (38,93%).", "`OneHotEncoder(max_categories=15)`."],
        ["`lead_time`", "Numerik (Int)", "Asli", "Jarak hari antara tanggal pemesanan dan tanggal *check-in*.", "Imputasi median + `RobustScaler` khusus Logit."],
        ["`arrival_date_month` (`_num`), `_week_number`, `_day`", "Temporal", "Asli/Map", "Kalender musiman kedatangan tanpa tahun.", "Bulan dipetakan ke angka `1–12` (`arrival_month_num`)."],
        ["`stays_in_weekend_nights`, `stays_in_week_nights`", "Numerik (Int)", "Asli", "Jumlah malam akhir pekan & hari kerja yang dipesan.", "Masuk model & membentuk `total_nights`, `weekend_ratio`."],
        ["`adults`, `children`, `babies`", "Numerik", "Asli", "Komposisi tamu reservasi.", "Baris 0 tamu (166 baris) dibuang; membentuk `total_guests`."],
        ["`meal`, `country`, `market_segment`, `distribution_channel`", "Kategorikal", "Asli", "Paket makan, negara asal (kardinalitas tinggi), & kanal OTA/Direct.", "`OneHotEncoder(max_categories=15)` + `Undefined`→`SC`."],
        ["`is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`", "Biner / Int", "Asli", "Loyalitas dan riwayat keberhasilan/pembatalan tamu.", "Membentuk `prior_cancel_ratio` bebas kebocoran."],
        ["`reserved_room_type`, `assigned_room_type`, `deposit_type`", "Kategorikal", "Asli", "Tipe kamar dipesan vs dialokasikan serta kebijakan deposit.", "Dihilangkan pada uji ablasi *Pre-Allocation* (`5.4`)."],
        ["`booking_changes`, `days_in_waiting_list`, `customer_type`", "Num / Kat.", "Asli", "Frekuensi revisi, hari antrean, dan kategori tamu (`Transient`, dll.).", "Imputasi fold-isolated & encoding kategorikal."],
        ["`adr`", "Numerik (Float)", "Asli", "*Average Daily Rate* tarif kamar per malam (EUR).", "Nilai `<0` atau `>1.000` (2 baris) dibuang; UI IDR (`×17.000`)."],
        ["`required_car_parking_spaces`, `total_of_special_requests`", "Numerik (Int)", "Asli", "Permintaan parkir mobil dan permintaan khusus tamu.", "Dua sinyal komitmen kedatangan fisik terkuat (`r < 0`)."],
        ["`total_nights`, `total_guests`, `estimated_revenue`", "Numerik (Float)", "Rekayasa", "Total malam menginap, total tamu, dan `adr × total_nights`.", "Dihitung deterministik per baris di `add_engineered_features()`."],
        ["`prior_cancel_ratio`, `weekend_ratio`, `is_room_reassigned`", "Numerik/Biner", "Rekayasa", "Rasio pembatalan histori, proporsi weekend, & realokasi kamar.", "`is_room_reassigned` memiliki korelasi target terkuat (`-0,2133`)."],
    ]


def build_hotel_part_a_blocks(
    metrics: Dict[str, Any],
    stats_bundle: Dict[str, Any],
) -> List[DocBlock]:
    """Generate Cover, Bilingual Abstracts, Executive Summary, and BAB I-III AST blocks."""
    raw = metrics["raw_audit"]
    clean = metrics["clean_stats"]
    split = metrics["split_sizes"]
    sel = metrics["selected_model"]
    t_f1 = metrics["test_metrics_optimal_f1"]
    t_cost = metrics["test_metrics_optimal_cost"]
    biz = metrics["business_impact"]
    abl_m = metrics["ablation_study"]["test_metrics_at_050"]

    stats_rows = stats_bundle.get("stats_rows", [])
    class_comp_rows = stats_bundle.get("class_comp_rows", [])
    cat_rows = stats_bundle.get("cat_rows", [])
    split_dist = stats_bundle.get("split_dist", {})

    icon_path = PROJECT_ROOT / "app" / "assets" / "okupansiai_icon.png"
    stats_map = {r["feature"]: r for r in stats_rows}

    blocks: List[DocBlock] = []

    # ------------------------------------------------------------------
    # COVER PAGE
    # ------------------------------------------------------------------
    blocks.append(
        CoverPageBlock(
            main_title=(
                "PREDIKSI PEMBATALAN RESERVASI HOTEL BERBASIS MACHINE LEARNING "
                "TERKALIBRASI DAN EXPLAINABLE AI"
            ),
            project_title=(
                "Sistem Proteksi Pendapatan Perhotelan OkupansiAI Berbasis Dashboard Power BI"
            ),
            theme="Business & Hospitality Revenue Management — Prediksi Pembatalan Reservasi Hotel",
            problem_type="Supervised Binary Classification (Klasifikasi Biner Terawasi)",
            author_name=AUTHOR_INFO["name"],
            author_nim=AUTHOR_INFO["nim"],
            course_name=AUTHOR_INFO["course"],
            university_name=AUTHOR_INFO["university"],
            dataset_ref=f"{KAGGLE_DATASET_REF} (N = {raw['n_rows_raw']:,} reservasi)",
            notebook_ref=KAGGLE_NOTEBOOK_REF,
            year_label="2026",
            logo_path=icon_path if icon_path.exists() else None,
        )
    )

    # ------------------------------------------------------------------
    # BILINGUAL ABSTRACTS & EXECUTIVE SUMMARY
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="ABSTRAK"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Tingginya pembatalan reservasi kamar hotel akibat fleksibilitas saluran agen perjalanan daring "
                "(*Online Travel Agencies / OTA*) menimbulkan kerugian kamar kosong tak terjual (*room-night spoilage*) "
                "serta ketidaktepatan kebijakan deposit bagi pengelola properti perhotelan. Penelitian ini merancang "
                "sistem Machine Learning *end-to-end* pada *Hotel Booking Demand Dataset* "
                f"({raw['n_rows_raw']:,} reservasi mentah; 32 atribut) melalui audit forensik ketat yang mengeliminasi "
                "atribut bocor pasca-kejadian (`reservation_status` dan `reservation_status_date`), mengonversi kolom "
                "`agent` dan `company` menjadi indikator kanal biner (`has_agent`, `has_company`), menghapus "
                f"{clean['duplicates_removed']:,} baris duplikat identik, serta menyaring {clean['zero_guest_removed']} "
                "reservasi tanpa tamu dan anomali tarif (`adr`), menghasilkan himpunan bersih berjumlah "
                f"**{clean['rows_clean']:,} reservasi unik** (prevalensi pembatalan 27,52%). Enam fitur operasional "
                "domain perhotelan direkayasa secara deterministik bersama `ColumnTransformer` berisikan penyandian "
                "`OneHotEncoder(max_categories=15)` dan penskalaan `RobustScaler` khusus untuk `Logistic Regression`. "
                "Komparasi enam algoritma via *5-Fold Stratified Cross-Validation* menempatkan **LightGBM** sebagai "
                f"model terbaik (`CV ROC-AUC {fmt_num(sel['best_cv_roc_auc'])}` pasca-*tuning*). Setelah kalibrasi "
                f"probabilitas isotonik, evaluasi *out-of-sample* ($N = {split['test']:,}$) mencapai **ROC-AUC "
                f"{fmt_num(t_f1['roc_auc'])}**, **PR-AUC {fmt_num(t_f1['pr_auc'])}**, **Brier Score "
                f"{fmt_num(t_f1['brier_score'])}**, serta **F1-Score {fmt_pct(t_f1['f1'])}** dan **Akurasi "
                f"{fmt_pct(t_f1['accuracy'])}** pada ambang $\\tau = {fmt_num(t_f1['threshold'], 2)}$. Optimasi "
                "keputusan berbasis biaya asimetris $\\text{FN}:\\text{FP} = 4:1$ ($\\tau = "
                f"{fmt_num(t_cost['threshold'], 2)}$) menangkap **{fmt_pct(t_cost['recall'])}** pembatalan aktual "
                f"dan menekan ekspektasi biaya kerugian sebesar **{fmt_num(biz['cost_reduction_vs_no_action_pct'], 2)}%**, "
                "sementara studi ablasi *Pre-Allocation* tetap meraih **ROC-AUC "
                f"{fmt_num(abl_m['roc_auc'])}**. Seluruh model dan atribusi **TreeSHAP** dikemas menjadi prototipe "
                "*dashboard* **OkupansiAI** bergaya *Power BI* berbahasa Indonesia dengan konversi **IDR ↔ EUR**."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "**Kata Kunci:** Pembatalan Reservasi Hotel, *Revenue Management*, *Target Leakage*, *LightGBM*, "
                "Kalibrasi Isotonik, *Cost-Sensitive Thresholding*, *OkupansiAI*."
            ),
            align="left",
            space_after_pt=10.0,
        )
    )

    blocks.append(HeadingBlock(level=2, text="ABSTRACT"))
    blocks.append(
        ParagraphBlock(
            text=(
                "High hotel booking cancellation rates driven by flexible Online Travel Agency (OTA) policies "
                "cause substantial room-night spoilage and revenue uncertainty across modern hospitality operations. "
                "This study constructs an end-to-end Machine Learning system using the *Hotel Booking Demand* dataset "
                f"({raw['n_rows_raw']:,} raw bookings; 32 columns). Rigorous forensic auditing permanently dropped "
                "post-outcome target leakage features (`reservation_status`, `reservation_status_date`), transformed "
                "sparse identifiers (`agent`, `company`) into binary channel flags (`has_agent`, `has_company`), "
                f"deduplicated {clean['duplicates_removed']:,} identical records, and filtered impossible zero-guest "
                f"or extreme Average Daily Rate (ADR) outliers, leaving **{clean['rows_clean']:,} clean bookings** "
                "(27.52% cancellation rate). Six hospitality domain features were engineered deterministically inside "
                "a leak-free `ColumnTransformer` pairing cardinality-bounded `OneHotEncoder(max_categories=15)` with "
                "selective `RobustScaler` for `Logistic Regression`. Across six classifiers evaluated via 5-Fold "
                f"Stratified Cross-Validation, **LightGBM** achieved the highest performance (tuned CV ROC-AUC "
                f"{fmt_num(sel['best_cv_roc_auc'])}). Following isotonic probability calibration, out-of-sample "
                f"hold-out evaluation ($N = {split['test']:,}$) yielded **ROC-AUC {fmt_num(t_f1['roc_auc'])}**, "
                f"**PR-AUC {fmt_num(t_f1['pr_auc'])}**, **Brier Score {fmt_num(t_f1['brier_score'])}**, and "
                f"**F1-Score {fmt_pct(t_f1['f1'])}** at $\\tau = {fmt_num(t_f1['threshold'], 2)}$. Cost-sensitive "
                "thresholding under a 4:1 spoilage-to-intervention loss ratio ($\\tau = "
                f"{fmt_num(t_cost['threshold'], 2)}$) captured **{fmt_pct(t_cost['recall'])}** of true cancellations "
                f"and reduced simulated expected spoilage cost by **{fmt_num(biz['cost_reduction_vs_no_action_pct'], 2)}%**, "
                f"while a pre-allocation ablation excluding `deposit_type` and `assigned_room_type` retained **ROC-AUC "
                f"{fmt_num(abl_m['roc_auc'])}**. The calibrated pipeline powers the **OkupansiAI** Power BI-styled "
                "Streamlit dashboard with automatic **IDR ↔ EUR** currency conversion and local TreeSHAP explanations."
            ),
            italic=True,
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "**Keywords:** Hotel Cancellation Prediction, Hospitality Revenue Management, Target Leakage, "
                "*LightGBM*, Isotonic Calibration, *TreeSHAP*, *OkupansiAI*."
            ),
            align="left",
            italic=True,
            space_after_pt=10.0,
        )
    )

    blocks.append(HeadingBlock(level=2, text="RINGKASAN EKSEKUTIF"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Tabel ringkasan eksekutif berikut menyajikan ikhtisar pencapaian utama proyek **OkupansiAI** "
                "dari tahap kurasi data pra-kedatangan hingga proteksi pendapatan pada data uji *out-of-sample*."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 1. Ringkasan Eksekutif Indikator Kunci Kinerja dan Dampak Ekonomi OkupansiAI",
            headers=["Dimensi Evaluasi", "Hasil Kuantitatif Terverifikasi", "Keterangan Teknis & Operasional Hotel"],
            rows=[
                [
                    "Kurasi Data Mentah → Bersih",
                    f"{raw['n_rows_raw']:,} → {clean['rows_clean']:,} baris",
                    f"Drop `reservation_status*`, -{clean['duplicates_removed']:,} duplikat, -{clean['zero_guest_removed']} 0-tamu, -{clean['invalid_adr_removed']} ADR anomali.",
                ],
                [
                    "Pembagian Data (*Stratified 80:20*)",
                    f"{split['train']:,} Latih / {split['test']:,} Uji",
                    "Prevalensi pembatalan terjaga identik 27,52% pada partisi latih & uji.",
                ],
                [
                    "Algoritma Terbaik (*Kaggle Benchmark*)",
                    f"{sel['name']} (*Tuned + Isotonic*)",
                    f"5-Fold CV ROC-AUC {fmt_num(sel['best_cv_roc_auc'])} setelah penyetelan `RandomizedSearchCV`.",
                ],
                [
                    "Performa Uji (*Rank & Calibration*)",
                    f"ROC-AUC {fmt_num(t_f1['roc_auc'])} | PR-AUC {fmt_num(t_f1['pr_auc'])}",
                    f"Brier Score {fmt_num(t_f1['brier_score'])} memastikan kalibrasi probabilitas batal akurat.",
                ],
                [
                    f"Performa Uji (Threshold F1 = {fmt_num(t_f1['threshold'], 2)})",
                    f"Akurasi {fmt_pct(t_f1['accuracy'])} | F1 {fmt_pct(t_f1['f1'])}",
                    f"Precision {fmt_pct(t_f1['precision'])}, Recall {fmt_pct(t_f1['recall'])}, Specificity 87,50%.",
                ],
                [
                    f"Proteksi Biaya (Cost 4:1, thr = {fmt_num(t_cost['threshold'], 2)})",
                    f"Biaya Turun {fmt_num(biz['cost_reduction_vs_no_action_pct'], 2)}%",
                    f"Menangkap 90,80% pembatalan; biaya turun dari {biz['naive_no_action_cost']:,.0f} menjadi {biz['ml_optimal_cost']:,.0f} unit.",
                ],
                [
                    "Ketahanan Fitur (*Pre-Allocation*)",
                    f"Ablasi ROC-AUC {fmt_num(abl_m['roc_auc'])}",
                    "Tetap sangat akurat tanpa `deposit_type` maupun `assigned_room_type`.",
                ],
            ],
            col_widths_in=[1.8, 1.85, 2.75],
        )
    )

    # ------------------------------------------------------------------
    # BAB I — PENDAHULUAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB I — Pendahuluan", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="1.1 Latar Belakang dan Urgensi Permasalahan"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Industri perhotelan beroperasi di bawah kendala inventaris yang bersifat mudah hangus (*perishable "
                "inventory*): setiap kamar yang gagal terisi pada suatu malam tidak dapat disimpan untuk dijual "
                "keesokan harinya sehingga nilainya hilang permanen (*room-night spoilage*) (Talluri & van Ryzin, 2004). "
                "Dalam lanskap distribusi pariwisata kontemporer yang didominasi oleh agen perjalanan daring "
                "(*Online Travel Agencies / OTA*) dengan fasilitas pembatalan gratis (*free cancellation*), calon tamu "
                "kerap memesan kamar jauh-jauh hari lalu membatalkan secara sepihak menjelang tanggal kedatangan. "
                "Pada dataset *Hotel Booking Demand*, tingkat pembatalan mentah tercatat mencapai **37,04%** "
                "(atau **27,52%** setelah deduplikasi catatan identik), angka yang sangat menggerus kepastian "
                "arus kas serta stabilitas tingkat hunian (*occupancy rate*)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Tanpa dukungan prediksi berbasis data, manajer pendapatan hotel (*revenue manager*) dan staf "
                "*front-office* menghadapi dilema keputusan asimetris yang serupa dengan manajemen risiko layanan "
                "modern (Morales & Wang, 2010; António et al., 2017). Kesalahan tipe pertama berupa **kegagalan "
                "mengantisipasi pembatalan aktual (*False Negative*)**, yang memicu kamar kosong mendadak di "
                "hari-H, hilangnya pendapatan *Average Daily Rate (ADR)*, dan biaya operasional tenaga kerja yang "
                "sudah disiapkan. Sebaliknya, kesalahan tipe kedua berupa **alarm palsu terhadap tamu loyal yang "
                "sebenarnya hadir (*False Positive*)**, yang dapat menimbulkan friksi layanan akibat penagihan "
                "deposit ketat, konfirmasi berulang, atau risiko *overbooking* berlebih. Karena dampak hilangnya "
                "pendapatan kamar jauh melampaui biaya tindak lanjut administratif konfirmasi, proyek ini "
                "memodelkan rasio kerugian asimetris $\\text{FN} : \\text{FP} = 4 : 1$ (Elkan, 2001)."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Di samping urgensi bisnis, banyak implementasi analitik pembatalan hotel terdahulu terjebak pada "
                "kesalahan metodologis serius berupa masuknya kolom pasca-kejadian (`reservation_status` dan "
                "`reservation_status_date`) ke dalam pelatihan model, yang menghasilkan akurasi semu mendekati "
                "100% di laboratorium tetapi gagal total saat diterapkan pada reservasi baru (António et al., 2019b; "
                "Kaufman et al., 2012). Oleh sebab itu, proyek **OkupansiAI** menekankan audit forensik "
                "*zero-leakage*, *feature engineering* operasional murni pra-kedatangan, kalibrasi probabilitas, "
                "uji ablasi *Pre-Allocation*, serta pengemasan ke dalam *dashboard* bergaya **Power BI** yang "
                "mudah dioperasikan staf hotel awam dengan dukungan konversi **IDR ↔ EUR**."
            )
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.2 Identifikasi Masalah dan Rumusan Masalah"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Permasalahan prediksi pembatalan tamu diformulasikan sebagai tugas ***Supervised Binary "
                "Classification*** (*klasifikasi biner terawasi*) untuk memprediksi peluang terjadinya "
                "pembatalan (`is_canceled = 1`) dibandingkan tamu hadir *check-in* (`is_canceled = 0`) "
                "menggunakan informasi pemesanan sebelum tanggal kedatangan. Secara sistematis, penelitian ini "
                "menjawab lima rumusan masalah berikut:"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "Bagaimana mengidentifikasi serta mengeliminasi sumber *target leakage*, duplikasi massal, dan anomali tarif/tamu pada *Hotel Booking Demand Dataset* ($N = 119.390$), sekaligus merancang fitur domain perhotelan yang sah dipakai sebelum *check-in*?",
                "Algoritma klasifikasi mana di antara enam kandidat (*Logistic Regression*, *Decision Tree*, *Random Forest*, *HistGradientBoosting*, *XGBoost*, dan *LightGBM*) yang menghasilkan daya diskriminasi (*ROC-AUC*, *PR-AUC*), kalibrasi (*Brier Score*), serta efisiensi terbaik pada *5-Fold Stratified CV*?",
                "Bagaimana pembuktian matematis akurasi, *precision*, *recall*, *specificity*, dan *F1-Score* pada data uji *hold-out* ($N = 17.446$), serta berapa besar penghematan biaya *spoilage* melalui optimasi ambang keputusan berbasis rasio biaya $\\text{FN}:\\text{FP} = 4:1$?",
                "Seberapa tangguh akurasi model pada skenario *Pre-Allocation* ketika atribut kebijakan `deposit_type` dan alokasi kamar aktual `assigned_room_type` dihilangkan sepenuhnya?",
                "Bagaimana menyajikan probabilitas terkalibrasi, atribusi lokal *TreeSHAP*, konversi mata uang **IDR ↔ EUR**, dan simulator kebijakan retensi *What-If* dalam aplikasi prototipe **OkupansiAI** bagi staf hotel?",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.3 Batasan Masalah dan Asumsi Ekonomi Revenue Management"))
    blocks.append(
        BulletListBlock(
            ordered=False,
            items=[
                f"**Sumber & Lingkup Data:** Menggunakan dataset publik *Hotel Booking Demand* (`{KAGGLE_DATASET_REF}`; António et al., 2019b) berisi {raw['n_rows_raw']:,} reservasi historis dari dua properti (*City Hotel* dan *Resort Hotel*) dengan satuan tarif harian `ADR` asli dalam Euro (EUR).",
                f"**Konversi Mata Uang Prototipe:** Antarmuka **OkupansiAI** menggunakan kurs referensi default Rp {DEFAULT_EUR_TO_IDR:,} per EUR (`DEFAULT_EUR_TO_IDR = 17_000`) untuk menampilkan eksposur pendapatan reservasi dalam Rupiah bagi staf operasional di Indonesia.",
                "**Asumsi Matriks Biaya 4:1:** Setiap *False Negative* (kamar batal mendadak tak terjual) dibebankan biaya relatif $c_{\\text{FN}} = 4{,}0$ unit, sedangkan *False Positive* (upaya konfirmasi/retensi terhadap tamu yang memang hadir) dibebankan $c_{\\text{FP}} = 1{,}0$ unit.",
                "**Sinkronisasi Runtime Lintas-Platform:** Benchmark 6 algoritma, tuning, dan evaluasi resmi dijalankan di Kaggle Cloud (`LightGBM`, `CV ROC-AUC 0,9057`), sementara model *serving* lokal disinkronkan menggunakan `HistGradientBoostingClassifier` terkalibrasi dalam format `.joblib` & `.pkl` (`ROC-AUC lokal 0,9060`) guna menjamin keandalan eksekusi lintas sistem operasi.",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.4 Tujuan Penelitian"))
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "Menyusun *pipeline* kurasi data perhotelan yang bersih dari *target leakage* dan duplikat, dilengkapi enam fitur rekayasa domain serta `OneHotEncoder(max_categories=15)` untuk fitur negara berdimensi tinggi.",
                "Membandingkan performa enam algoritma klasifikasi pada *5-Fold Stratified CV*, melakukan penyetelan hiperparameter serta kalibrasi probabilitas isotonik.",
                "Membuktikan seluruh metrik klasifikasi uji secara matematis pada tiga skenario *threshold*, memvalidasi penghematan kerugian *spoilage* 4:1, dan menguji ketahanan ablasi *Pre-Allocation*.",
                "Membangun *dashboard* interaktif **OkupansiAI** bergaya *Power BI* berbahasa Indonesia tanpa emoji yang mencakup skoring tunggal, simulator retensi *What-If*, serta analitik *batch arrival list*.",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.5 Manfaat Teoretis dan Praktis"))
    blocks.append(
        ParagraphBlock(
            text=(
                "**Manfaat Teoretis:** Memberikan kajian empiris terdokumentasi tentang deteksi serta eliminasi "
                "*post-event target leakage* pada data sistem manajemen properti (PMS) hotel, strategi penanganan "
                "kardinalitas tinggi (`country`), kalibrasi probabilistik, dan penggeseran ambang risiko Bayes "
                "di domain perhotelan (Falk & Vieru, 2018; Sánchez-Medina & C-Sánchez, 2020). **Manfaat Praktis:** "
                "Menghadirkan prototipe siap demo bagi tim *revenue management* dan resepsionis hotel untuk "
                "memprioritaskan panggilan konfirmasi, meninjau permintaan deposit secara selektif, serta melindungi "
                "pendapatan harian kamar (*ADR*) berbasis bukti probabilistik."
            )
        )
    )

    blocks.append(HeadingBlock(level=3, text="1.6 Sistematika Penulisan Laporan"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Sistematika laporan disusun menjadi enam bab utuh: **BAB I Pendahuluan** merumuskan urgensi bisnis "
                "*hospitality revenue management* dan batasan sistem; **BAB II Landasan Teori dan Studi Literatur** "
                "membedah teori klasifikasi, taksonomi *target leakage*, penurunan matematis enam algoritma, kalibrasi, "
                "*TreeSHAP*, dan matriks tujuh riset perhotelan terdahulu; **BAB III Metodologi Penelitian** mengulas "
                "kamus data lengkap, audit penghapusan kebocoran dan duplikat, EDA komparatif antar-kelas, rekayasa "
                "enam fitur domain, serta pemisahan *stratified 80:20*; **BAB IV Implementasi dan Eksperimen** "
                "menjabarkan arsitektur kode modular, konfigurasi parameter, tuning, *dashboard* Power BI *OkupansiAI*, "
                "serta pengujian `pytest`; **BAB V Hasil, Evaluasi, dan Pembahasan** memaparkan bukti matematis "
                "tiga *threshold*, simulasi lima kebijakan biaya, ablasi *Pre-Allocation*, narasi SHAP, tiga kasus "
                "reservasi, dan tata kelola etika *Responsible AI*; serta **BAB VI Kesimpulan dan Saran** menutup "
                "dengan sintesis temuan dan peta jalan pengembangan operasional hotel."
            )
        )
    )

    # ------------------------------------------------------------------
    # BAB II — LANDASAN TEORI DAN STUDI LITERATUR
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB II — Landasan Teori dan Studi Literatur", page_break_before=True))

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.1 Kerangka Supervised Binary Classification, Empirical Risk Minimization, dan Bias–Variance Tradeoff",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Prediksi pembatalan kamar hotel dirumuskan dalam kerangka pembelajaran terawasi pada himpunan "
                "observasi historis berlabel $\\mathcal{D} = \\{(\\mathbf{x}_i, y_i)\\}_{i=1}^{N}$, dengan "
                "$\\mathbf{x}_i \\in \\mathbb{R}^{d}$ mewakili karakteristik pemesanan sebelum kedatangan dan "
                "$y_i \\in \\{0, 1\\}$ menyatakan status akhir reservasi (`0` = tamu hadir menginap, `1` = reservasi "
                "dibatalkan). Model klasifikasi mempelajari pemetaan probabilistik posterior "
                "$h_\\theta(\\mathbf{x}) \\approx P(y = 1 \\mid \\mathbf{x})$ dengan meminimalkan prinsip "
                "***Regularized Empirical Risk Minimization (ERM)*** (Bishop, 2006; Hastie et al., 2009):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\min_{\theta} \; \frac{1}{N} \sum_{i=1}^{N} \ell\!\big(y_i, h_\theta(\mathbf{x}_i)\big) + \Omega(\theta)",
            docx_text="min_θ [ (1/N) Σ_{i=1..N} l(y_i, h_θ(x_i)) + Ω(θ) ]",
            label="(1)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Fungsi kerugian $\\ell(\\cdot)$ mengukur deviasi prediksi terhadap status pembatalan aktual, "
                "sementara suku penalti $\\Omega(\\theta)$ mengendalikan kompleksitas struktural model untuk menjaga "
                "***bias–variance tradeoff***. Pada data reservasi yang kaya fitur kategorikal dan musiman, "
                "model berkapasitas rendah menderita *underfitting* (gagal menangkap interaksi antara jarak pemesanan "
                "dan kanal OTA), sedangkan pohon tanpa pembatasan kedalaman berisiko menghafal *noise* musiman "
                "di bulan atau negara tertentu (*overfitting*) (Hastie et al., 2009)."
            )
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.2 Taksonomi Post-Event Target Leakage dan Prapemrosesan Data Reservasi Kardinalitas Tinggi",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Menurut Kaufman et al. (2012), kebocoran target (*target leakage*) merupakan ancaman validitas "
                "terbesar dalam proyek *data mining* bisnis. Pada dataset PMS perhotelan, kolom `reservation_status` "
                "(yang bernilai `Check-Out`, `Canceled`, atau `No-Show`) beserta `reservation_status_date` "
                "merupakan catatan status final pasca-kejadian yang memiliki korelasi deterministik 100% terhadap "
                "variabel target `is_canceled` (António et al., 2019b). Menyertakan fitur tersebut akan "
                "menghasilkan akurasi evaluasi palsu mendekati sempurna namun tidak berguna secara operasional "
                "karena pada saat reservasi dibuat, status final tersebut belum terjadi."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Selain eliminasi *target leakage* dan pembersihan baris duplikat identik sebelum pemisahan "
                "latih–uji (*train–test contamination control*), data reservasi menghadirkan dua tantangan teknis: "
                "(1) atribut berkardinalitas sangat tinggi seperti `country` (> 170 kode negara) serta ID `agent`/"
                "`company` yang sangat jarang (*sparse*), dan (2) distribusi condong kanan (*right-skewed*) pada "
                "`lead_time`, `adr`, dan `days_in_waiting_list`. Untuk membatasi ledakan dimensi matriks, penyandi "
                "`OneHotEncoder` dikonfigurasi dengan `max_categories=15` dan `handle_unknown='ignore'` (Pedregosa "
                "et al., 2011), sementara ID `agent` dan `company` diringkas terlebih dahulu menjadi indikator biner "
                "`has_agent` dan `has_company`. Bagi model linier `Logistic Regression`, fitur numerik dinormalisasi "
                "memakai **`RobustScaler`** berbasis median dan rentang antarkuartil (*IQR*):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"x'_{ij} = \frac{x_{ij} - Q_2(\mathbf{x}_{\cdot j})}{Q_3(\mathbf{x}_{\cdot j}) - Q_1(\mathbf{x}_{\cdot j})}",
            docx_text="x'_ij = (x_ij − Q₂(x_·j)) / (Q₃(x_·j) − Q₁(x_·j))",
            label="(2)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Sebaliknya, kelima algoritma berbasis pohon keputusan tidak menggunakan `RobustScaler` "
                "(`scale_numeric=False`) karena pencarian titik pemisah pohon bersifat invarian terhadap transformasi "
                "skala monotonik, dan seluruh imputasi dijalankan di dalam `Pipeline` khusus fold latih."
            )
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.3 Landasan Matematis Enam Keluarga Algoritma Klasifikasi",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Mengacu literatur komparasi algoritma prediksi pembatalan hotel (António et al., 2017; "
                "Sánchez-Medina & C-Sánchez, 2020), enam model kandidat dari tiga paradigma utama dievaluasi "
                "secara konsisten:"
            )
        )
    )

    # 2.3.1 Logistic Regression
    blocks.append(ParagraphBlock(text="**2.3.1 Regresi Logistik (*Logistic Regression*)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Memodelkan *log-odds* pembatalan sebagai kombinasi linier fitur $\\eta(\\mathbf{x}) = "
                "\\mathbf{w}^T\\mathbf{x} + b$ yang dipetakan melalui fungsi **Sigmoid** ke rentang $(0, 1)$ "
                "(Hosmer et al., 2013), dengan estimasi parameter meminimalkan **Binary Cross-Entropy** berpenalti "
                "$L_2$ dan pembobotan kelas seimbang (Bishop, 2006):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\hat{p}(\mathbf{x}) = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}",
            docx_text="p̂(x) = σ(wᵀx + b) = 1 / (1 + exp(−(wᵀx + b)))",
            label="(3)",
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\mathcal{L}_{\text{BCE}}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^{N} w_{y_i} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i) \Big] + \frac{1}{2C}\|\mathbf{w}\|_2^2",
            docx_text="L_BCE(w, b) = −(1/N) Σ w_yi [y_i ln(p̂_i) + (1−y_i) ln(1−p̂_i)] + (1 / 2C) ||w||₂²",
            label="(4)",
        )
    )

    # 2.3.2 CART
    blocks.append(ParagraphBlock(text="**2.3.2 Pohon Keputusan (*Decision Tree / CART*)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Algoritma *CART* membagi ruang reservasi secara rekursif berdasarkan kriteria penurunan impuritas "
                "maksimum memakai **Gini Impurity** pada tiap simpul $t$ (Breiman et al., 1984):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\text{Gini}(t) = 1 - \sum_{c \in \{0,1\}} p_{t,c}^2, \qquad \Delta\text{Gini}(t, f, s) = \text{Gini}(t) - \left(\frac{N_L}{N_t}\text{Gini}(t_L) + \frac{N_R}{N_t}\text{Gini}(t_R)\right)",
            docx_text="Gini(t) = 1 − Σ p_{t,c}²,    ΔGini(t, f, s) = Gini(t) − [(N_L/N_t)Gini(t_L) + (N_R/N_t)Gini(t_R)]",
            label="(5)",
        )
    )

    # 2.3.3 Random Forest
    blocks.append(ParagraphBlock(text="**2.3.3 Random Forest (*Bagging Ensemble*)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Menggabungkan $B$ pohon independen melalui **Bootstrap Aggregating** dan pengacakan sub-ruang "
                "fitur ($m \\approx \\sqrt{d}$ fitur kandidat di setiap cabang) sehingga varians gabungan menurun "
                "signifikan sebagai fungsi korelasi antar-pohon $\\rho$ (Breiman, 2001):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\text{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} h_b(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2",
            docx_text="Var( (1/B) Σ h_b(x) ) = ρσ² + ((1 − ρ) / B)σ²",
            label="(6)",
        )
    )

    # 2.3.4 - 2.3.6 Boosting Trio
    blocks.append(ParagraphBlock(text="**2.3.4 Histogram-Based Gradient Boosting (`HistGradientBoosting`)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Melatih pohon secara aditif sekuensial $F_m(\\mathbf{x}) = F_{m-1}(\\mathbf{x}) + \\nu \\cdot h_m(\\mathbf{x})$ "
                "untuk menghampiri gradien negatif fungsi kerugian (Friedman, 2001), dengan diskretisasi "
                "*histogram binning* ($\\le 255$ bins) milik `scikit-learn` yang cepat secara komputasi dan tahan "
                "lintas sistem operasi (Pedregosa et al., 2011)."
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu \cdot h_m(\mathbf{x}), \qquad 0 < \nu \le 1",
            docx_text="F_m(x) = F_{m-1}(x) + ν · h_m(x),    0 < ν ≤ 1",
            label="(7)",
        )
    )

    blocks.append(ParagraphBlock(text="**2.3.5 Extreme Gradient Boosting (`XGBoost`)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Mengoptimalkan objektif terregularisasi melalui pendekatan **ekspansi Taylor orde kedua** berbasis "
                "gradien $g_i$ dan Hessian $h_i$ serta penalti kompleksitas struktur pohon $\\gamma T$ dan bobot "
                "daun $\\lambda$ (Chen & Guestrin, 2016):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2, \qquad w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}",
            docx_text="L̃^(t) ≈ Σ [g_i f_t(x_i) + ½ h_i f_t²(x_i)] + γT + ½λ Σ w_j²,    w_j* = −(Σ_{i∈I_j} g_i) / (Σ_{i∈I_j} h_i + λ)",
            label="(8)",
        )
    )

    blocks.append(ParagraphBlock(text="**2.3.6 Light Gradient Boosting Machine (`LightGBM`)**", align="left", space_after_pt=3.0))
    blocks.append(
        ParagraphBlock(
            text=(
                "Dikembangkan oleh Ke et al. (2017) dengan mengintegrasikan pertumbuhan pohon ***Leaf-Wise (Best-First)***, "
                "teknik ***Gradient-based One-Side Sampling (GOSS)***, serta ***Exclusive Feature Bundling (EFB)*** "
                "yang sangat efektif mengompresi ratusan kolom jarang hasil *One-Hot Encoding* segmen pasar "
                "dan negara asal tamu pada hampir tujuh puluh ribu baris data latih perhotelan."
            )
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.4 Evaluasi Imbalanced, Kalibrasi Isotonik, dan Bayes Revenue Protection Thresholding",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Dengan prevalensi pembatalan sebesar 27,52% pada data bersih, ketergantungan semata pada akurasi "
                "dapat menutupi kegagalan deteksi pembatalan. Oleh karena itu evaluasi disusun memadukan **ROC-AUC** "
                "(Fawcett, 2006) dan **PR-AUC (*Precision-Recall AUC*)** (Saito & Rehmsmeier, 2015). Untuk menjamin "
                "probabilitas pembatalan yang tampil di *dashboard* resepsionis sejalan dengan peluang aktual "
                "terjadinya *cancellation*, dilakukan **Kalibrasi Isotonik (*PAVA*)** yang meminimalkan **Brier Score** "
                "(Brier, 1950; Niculescu-Mizil & Caruana, 2005):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \min_{m} \sum_{i=1}^{N} \big(y_i - m(f_i)\big)^2 \;\; \text{s.t.}\;\; m(f_i) \le m(f_j) \;\forall\, f_i \le f_j",
            docx_text="BS = (1/N) Σ (p̂_i − y_i)²,    min_m Σ (y_i − m(f_i))²  dengan syarat  m(f_i) ≤ m(f_j)",
            label="(9)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Mengintegrasikan kerangka manajemen pendapatan perhotelan (Talluri & van Ryzin, 2004) dan teori "
                "keputusan Bayes *cost-sensitive* (Elkan, 2001), ambang keputusan optimal $\\tau^*$ diturunkan "
                "langsung dari minimasi total ekspektasi kerugian *spoilage* dan friksi operasional:"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"\tau^* = \arg\min_{\tau \in (0, 1)} \Big[ c_{\text{FN}} \cdot \text{FN}(\tau) + c_{\text{FP}} \cdot \text{FP}(\tau) \Big], \qquad c_{\text{FN}} = 4{,}0, \; c_{\text{FP}} = 1{,}0",
            docx_text="τ* = argmin_{τ∈(0,1)} [ c_FN · FN(τ) + c_FP · FP(τ) ],    c_FN = 4,0 ; c_FP = 1,0",
            label="(10)",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.5 Interpretabilitas Model Berbasis Teori Permainan Kooperatif (SHAP & TreeSHAP)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Agar tim reservasi mengetahui alasan spesifik mengapa sebuah pemesanan OTA ditandai berisiko "
                "batal, **OkupansiAI** menerapkan nilai **Shapley Additive exPlanations (SHAP)** (Lundberg & Lee, 2017) "
                "yang dihitung secara eksak dan cepat pada model pohon melalui algoritma ***TreeSHAP*** "
                "(Lundberg et al., 2020):"
            )
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=r"f(\mathbf{x}) = \phi_0 + \sum_{j=1}^{M} \phi_j, \qquad \phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\Big[f_{S \cup \{j\}}(\mathbf{x}_{S \cup \{j\}}) - f_S(\mathbf{x}_S)\Big]",
            docx_text="f(x) = φ₀ + Σ_{j=1..M} φ_j,    φ_j = Σ_{S⊆F\\{j}} [|S|!(|F|−|S|−1)! / |F|!] [f_{S∪{j}}(x) − f_S(x)]",
            label="(11)",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="2.6 Kajian Naratif Studi Literatur Terdahulu & Matriks Komparasi Riset Perhotelan",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Riset manajemen pendapatan jasa dan prediksi pembatalan perhotelan memiliki fondasi ilmiah yang "
                "kokoh. Talluri dan van Ryzin (2004) meletakkan landasan teoretis mengenai perdagangan antara risiko "
                "kamar kosong tak terjual (*spoilage*) dengan penalti kelebihan pesanan (*overbooking*). Morales dan "
                "Wang (2010) kemudian menunjukkan pada industri layanan transportasi dan reservasi bahwa faktor "
                "penentu pembatalan berubah dinamis sepanjang horizon waktu sebelum tanggal layanan (*lead time*). "
                "Pada ranah perhotelan spesifik, António et al. (2017) mengilustrasikan peran Machine Learning "
                "dalam memangkas ketidakpastian *net demand* hotel resor maupun kota, sementara Falk dan Vieru (2018) "
                "mengungkap perilaku berbeda antara pemesan kanal OTA, grup, dan tamu berulang."
            )
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Selanjutnya, António et al. (2019a, 2019b) memublikasikan dataset standar industri *Hotel Booking "
                "Demand* sekaligus mengimplementasikan sistem pendukung keputusan berbasis *AutoML* secara nyata, "
                "serta menekankan keharusan membuang kolom bocor `reservation_status`. Sánchez-Medina dan C-Sánchez "
                "(2020) membuktikan algoritma *tree ensemble* tetap sangat akurat meski hanya mengandalkan fitur "
                "pra-kedatangan ringkas, dan riset terkini oleh Chen et al. (2023) menekankan pentingnya "
                "menggabungkan probabilitas terkalibrasi dengan interaksi fitur yang dapat ditafsirkan manusia. "
                "Posisi kontribusi **OkupansiAI** terhadap ketujuh karya rujukan tersebut dirangkum dalam **Tabel 2**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 2. Matriks Perbandingan Tujuh Studi Literatur Pembatalan Hotel dan Posisi Kebaruan OkupansiAI",
            headers=["Peneliti & Tahun", "Domain / Dataset", "Metode Utama", "Temuan Kunci", "Kesenjangan yang Dijawab OkupansiAI"],
            rows=_hotel_literature_matrix_rows(),
            col_widths_in=[1.15, 1.25, 1.25, 1.45, 1.3],
            font_size_pt=8.5,
        )
    )

    # ------------------------------------------------------------------
    # BAB III — METODOLOGI PENELITIAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB III — Metodologi Penelitian", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="3.1 Alur dan Desain Metodologi Penelitian End-to-End"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Alur metodologi **OkupansiAI** berjalan secara sistematis melalui delapan tahapan tervalidasi: "
                "(1) akuisisi data mentah (`119.390` baris, 32 kolom); (2) audit forensik untuk mengidentifikasi serta "
                "menghapus total kolom *target leakage* dan fitur ID ber-sparsitas ekstrem; (3) deduplikasi ketat "
                "dan penyaringan anomali domain mustahil (0 tamu serta ADR ekstrem/negatif); (4) *Stratified Split* "
                "80:20 (`random_state=42`); (5) rekayasa enam fitur domain perhotelan dan penyusunan `ColumnTransformer` "
                "berbasis `OneHotEncoder(max_categories=15)`; (6) *benchmarking* enam algoritma pada *5-Fold "
                "Stratified CV*; (7) *tuning*, kalibrasi isotonik, optimasi *threshold* 4:1, serta uji ablasi "
                "*Pre-Allocation*; dan (8) penerapan pada *dashboard* **OkupansiAI** bersama uji otomatis `pytest`."
            )
        )
    )

    blocks.append(HeadingBlock(level=3, text="3.2 Sumber Data dan Kamus Data Lengkap (Data Dictionary)"))
    blocks.append(
        ParagraphBlock(
            text=(
                f"Sumber data utama penelitian adalah *Hotel Booking Demand Dataset* (`{KAGGLE_DATASET_REF}`; "
                "António et al., 2019b) yang merekam transaksi nyata dua properti hotel di Portugal (*City Hotel* "
                "di Lisbon dan *Resort Hotel* di Algarve) sebanyak 119.390 reservasi dengan 32 atribut awal. "
                "Seluruh skema fitur asli, perlakuan terhadap atribut bocor, konversi indikator kanal (`has_agent`, "
                "`has_company`), serta enam fitur hasil rekayasa diklasifikasikan lengkap pada **Tabel 3**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 3. Kamus Data Lengkap Skema Reservasi Hotel, Atribut Tereliminasi, dan Enam Fitur Rekayasa",
            headers=["Nama Atribut / Kelompok", "Tipe", "Asal", "Definisi Domain Perhotelan", "Perlakuan Prapemrosesan"],
            rows=_hotel_data_dictionary_rows(),
            col_widths_in=[1.55, 0.78, 0.72, 1.75, 1.6],
            font_size_pt=8.2,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.3 Audit Forensik Kualitas Data Mentah, Eliminasi Target Leakage, dan Deduplikasi",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Audit forensik melalui `audit_raw_data()` dan `clean_raw_data()` pada `src/data_prep.py` "
                "menemukan empat sumber distorsi kritis pada `119.390` baris mentah (prevalensi pembatalan mentah "
                f"`{fmt_num(raw['cancel_rate_pct'], 2)}%`): (1) **duplikat identik masif sebanyak "
                f"{raw['n_duplicates']:,} baris** (`26,80%` dari data mentah) yang timbul dari pencatatan grup "
                "atau blok kamar identik dan wajib dihapus sebelum *train-test split* guna mencegah kebocoran "
                "evaluasi; (2) **dua kolom *target leakage* eksplisit** (`reservation_status` dan "
                "`reservation_status_date`); (3) **kolom sparsitas tinggi dan temporal non-generalisasi** "
                "(`company` 94,31% kosong, `agent` 13,69% kosong, serta `arrival_date_year`); serta (4) **anomali "
                f"domain fisik**, yakni `{raw['zero_guest_rows']}` baris bernilai nol total tamu (166 baris pasca-"
                "deduplikasi) dan `2` baris tarif `adr` tidak sah (`< 0` atau `> EUR 1.000`). Ringkasan dampak "
                "tiap langkah pembersihan ditampilkan pada **Tabel 4** dan **Gambar 1**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 4. Rekapitulasi Audit Kualitas Data Mentah, Eliminasi Target Leakage, dan Deduplikasi",
            headers=["Tahap Audit & Kurasi Data", "Jumlah Terdampak", "Sisa Baris", "Rasional Ilmiah & Dampak Validitas"],
            rows=[
                ["Dataset Mentah Awal (*Raw CSV*, 32 kolom)", "—", f"{raw['n_rows_raw']:,}", "Catatan mentah (Hadir 62,96% / Batal 37,04%)."],
                ["Eliminasi Kolom *Target Leakage* (2 kolom)", "2 kolom dibuang", f"{raw['n_rows_raw']:,}", "Drop mutlak `reservation_status*` agar bebas bocor (Kaufman et al., 2012)."],
                ["Ekstraksi Indikator Kanal & Drop ID/Tahun", "`has_agent`, `has_company`", f"{raw['n_rows_raw']:,}", "Buang `agent`, `company`, & `arrival_date_year` (3 kolom)."],
                ["Deduplikasi Ketat Baris Kembar Identik", f"-{clean['duplicates_removed']:,}", f"{raw['n_rows_raw'] - clean['duplicates_removed']:,}", "Mencegah baris identik masuk ke data latih sekaligus uji."],
                ["Penghapusan Reservasi Mustahil 0 Tamu", f"-{clean['zero_guest_removed']}", f"{raw['n_rows_raw'] - clean['duplicates_removed'] - clean['zero_guest_removed']:,}", "Menghapus pesanan tanpa tamu (`adults + children + babies <= 0`)."],
                ["Penghapusan Anomali Tarif `ADR` (`<0` atau `>1000`)", f"-{clean['invalid_adr_removed']}", f"**{clean['rows_clean']:,}**", "Dataset unik bersih akhir (Hadir 72,48% / Batal 27,52%)."],
            ],
            col_widths_in=[2.05, 1.15, 0.9, 2.3],
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig1_raw_data_audit.png",
            md_rel_path="figures/fig1_raw_data_audit.png",
            caption="Gambar 1. Perbandingan prevalensi pembatalan mentah vs bersih pasca-deduplikasi serta distribusi nilai hilang pada data mentah.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.4 Exploratory Data Analysis (EDA) Statistik dan Komparasi Antar-Kelas",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                f"Terhadap **{clean['rows_clean']:,} reservasi unik bersih**, dihitung statistik deskriptif "
                "delapan metrik (`N, Mean, Std, Min, Q1, Median, Q3, Max`) untuk empat belas atribut numerik "
                "dan rasio operasional utama pada **Tabel 5**, diikuti komparasi kondisional kelas **Tamu Hadir "
                "(`0`)** melawan **Dibatalkan (`1`)** serta koefisien korelasi *Point-Biserial* ($r$) pada **Tabel 6**."
            )
        )
    )
    if stats_rows:
        blocks.append(
            TableBlock(
                caption=f"Tabel 5. Statistik Deskriptif Delapan Metrik Atribut Numerik & Rasio Kunci (N_clean = {clean['rows_clean']:,})",
                headers=["Variabel Numerik", "N Valid", "Mean", "Std. Dev", "Min", "Q1", "Median", "Q3", "Max"],
                rows=[
                    [
                        f"`{r['feature']}`",
                        fmt_int(r["count"]),
                        fmt_num(r["mean"], 2 if abs(r["mean"]) > 1 else 3),
                        fmt_num(r["std"], 2 if abs(r["std"]) > 1 else 3),
                        fmt_num(r["min"], 1),
                        fmt_num(r["q1"], 2 if r["q1"] > 0 else 1),
                        fmt_num(r["median"], 2 if r["median"] > 0 else 1),
                        fmt_num(r["q3"], 2 if r["q3"] > 0 else 1),
                        fmt_num(r["max"], 1),
                    ]
                    for r in stats_rows
                ],
                col_widths_in=[1.62, 0.56, 0.58, 0.62, 0.45, 0.56, 0.58, 0.58, 0.58],
                font_size_pt=7.8,
            )
        )
    lt_s = stats_map.get("lead_time", {})
    adr_s = stats_map.get("adr", {})
    blocks.append(
        ParagraphBlock(
            text=(
                f"Terlihat pada **Tabel 5** bahwa jarak pemesanan `lead_time` memiliki sebaran sangat menceng kanan "
                f"(rata-rata `{fmt_num(lt_s.get('mean', 79.97), 2)}` hari vs median `{fmt_num(lt_s.get('median', 49.0), 1)}` "
                f"hari, maksimum `{fmt_num(lt_s.get('max', 737.0), 0)}` hari), sedangkan tarif kamar `adr` rata-rata "
                f"berada di angka `{fmt_eur(adr_s.get('mean', 106.46))}` per malam (setara "
                f"{fmt_idr_from_eur(adr_s.get('mean', 106.46), DEFAULT_EUR_TO_IDR)} dengan kurs Rp 17.000/EUR) dan "
                f"median `{fmt_eur(adr_s.get('median', 98.20))}`."
            )
        )
    )
    if class_comp_rows:
        blocks.append(
            TableBlock(
                caption="Tabel 6. Analisis Komparatif Kelas Hadir (0) vs Batal (1) serta Korelasi Point-Biserial ke Target",
                headers=["Variabel Numerik", "Mean (0 Hadir)", "Median (0)", "Mean (1 Batal)", "Median (1)", "Korelasi (r)", "Interpretasi Bisnis"],
                rows=[
                    [
                        f"`{r['feature']}`",
                        fmt_num(r["mean_0"], 3 if abs(r["mean_0"]) < 10 else 2),
                        fmt_num(r["median_0"], 2),
                        fmt_num(r["mean_1"], 3 if abs(r["mean_1"]) < 10 else 2),
                        fmt_num(r["median_1"], 2),
                        f"{'+' if r['corr_r'] >= 0 else ''}{fmt_num(r['corr_r'], 4)}",
                        "Pemicu Batal" if r["corr_r"] > 0.08 else ("Protektif Hadir" if r["corr_r"] < -0.08 else "Moderat / Non-Linier"),
                    ]
                    for r in class_comp_rows
                ],
                col_widths_in=[1.6, 0.78, 0.72, 0.78, 0.72, 0.72, 1.08],
                font_size_pt=8.0,
            )
        )

    blocks.append(
        ParagraphBlock(
            text=(
                "**Tabel 6** memperlihatkan pola perilaku tamu yang sangat kontras: (1) median jarak pemesanan "
                "`lead_time` pada reservasi yang dibatalkan mencapai **80,0 hari**, lebih dari **2× lipat** "
                "dibanding tamu yang benar-benar hadir (median **38,0 hari**, $r = +0{,}1845$); (2) tarif kamar "
                "`adr` tamu yang batal lebih tinggi (median `EUR 109,80` vs `EUR 94,89`, $r = +0{,}1327$) disertai "
                "rekayasa `estimated_revenue` ($r = +0{,}1390$); (3) fitur komitmen fisik seperti "
                "`required_car_parking_spaces` ($r = -0{,}1845$) dan `total_of_special_requests` ($r = -0{,}1208$) "
                "berkorelasi negatif kuat—hampir nol persen tamu yang meminta parkir membatalkan pesanan; dan "
                "(4) fitur rekayasa `prior_cancel_ratio` ($r = +0{,}1700$) serta `is_room_reassigned` ($r = -0{,}2133$) "
                "memberikan sinyal diskriminasi tambahan yang kuat. Segmentasi kategorikal domain dirangkum "
                "dalam **Tabel 7** dan **Gambar 2**."
            )
        )
    )
    if cat_rows:
        blocks.append(
            TableBlock(
                caption="Tabel 7. Segmentasi Tingkat Pembatalan Berdasarkan Atribut Kategorikal Domain Perhotelan",
                headers=["Dimensi Domain", "Kategori", "N Reservasi", "Pangsa", "Jumlah Batal", "Tingkat Batal"],
                rows=[
                    [
                        r["group"],
                        f"`{r['category']}`",
                        fmt_int(r["count"]),
                        fmt_pct(r["pct_share"]),
                        fmt_int(r["cancel_count"]),
                        f"**{fmt_pct(r['cancel_rate'])}**",
                    ]
                    for r in cat_rows
                ],
                col_widths_in=[1.55, 1.35, 0.85, 0.78, 0.9, 0.97],
                font_size_pt=8.2,
            )
        )
    blocks.append(
        ParagraphBlock(
            text=(
                "Tiga pola domain perhotelan mencuat dari **Tabel 7**: Pertama, *City Hotel* (`61,07%` pangsa) "
                "menanggung tingkat pembatalan jauh lebih tinggi (**30,10%**) ketimbang *Resort Hotel* (**23,48%**). "
                "Kedua, saluran *Online TA / OTA* (`59,10%` volume) mencatat laju pembatalan tertinggi (**35,38%**), "
                "hampir 2,5× lipat lebih tinggi daripada pemesanan *Direct* (**14,75%**) dan *Corporate* (**12,12%**). "
                "Ketiga, anomali administratif terkenal PMS terlihat pada kategori `Non Refund` (`1,19%` data) "
                "yang mencatat tingkat batal 94,70% karena pencatatan *no-show*/batal grup pada sistem lama hotel "
                "(António et al., 2019b), dan tamu berulang (`is_repeated_guest = 1`) hanya batal sebesar **7,73%** "
                "dibanding tamu baru (**28,32%**)."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig2_hospitality_patterns.png",
            md_rel_path="figures/fig2_hospitality_patterns.png",
            caption="Gambar 2. Pola tingkat pembatalan berdasarkan Segmen Pasar, Tipe Hotel, dan Distribusi Lead Time.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.5 Rekayasa Fitur Domain Perhotelan Deterministik (Zero-Leakage Feature Engineering)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Fungsi `add_engineered_features()` dalam `src/data_prep.py` memetakan bulan kedatangan ke nilai "
                "numerik `arrival_month_num` (`1–12`) dan menghasilkan enam fitur domain deterministik pada tingkat "
                "baris tunggal tanpa membaca statistik populasi target:"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "`total_nights = stays_in_weekend_nights + stays_in_week_nights`: Total durasi lama menginap yang menentukan bobot inventaris malam kamar.",
                "`total_guests = adults + children + babies`: Total jumlah tamu rombongan/keluarga per kamar.",
                "`estimated_revenue = adr * total_nights`: Estimasi nilai kotor pendapatan reservasi (EUR) yang menjadi basis kalkulasi *Revenue at Risk* pada aplikasi.",
                "`prior_cancel_ratio = previous_cancellations / max(previous_cancellations + previous_bookings_not_canceled, 1)`: Proporsi kegagalan kedatangan historis tamu.",
                "`weekend_ratio = stays_in_weekend_nights / max(total_nights, 1)`: Membedakan profil perjalanan akhir pekan (*leisure*) dan hari kerja (*business*).",
                "`is_room_reassigned = I(reserved_room_type != assigned_room_type)`: Indikator biner terjadinya realokasi tipe kamar oleh staf reservasi.",
            ],
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="3.6 Strategi Pembagian Data (Stratified 80:20) dan Protokol Validasi Silang (5-Fold Stratified CV)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                f"Seluruh {clean['rows_clean']:,} reservasi unik dipartisi secara *stratified* 80:20 menggunakan "
                "`random_state=42`, memisahkan **69.782 baris latih** dan **17.446 baris uji *hold-out*** "
                "dengan prevalensi pembatalan identik **27,52%** (**Tabel 8**). Seleksi algoritma dan optimasi "
                "hiperparameter dilakukan memakai **5-Fold Stratified Cross-Validation** semata-mata pada partisi latih."
            )
        )
    )
    if split_dist:
        blocks.append(
            TableBlock(
                caption="Tabel 8. Distribusi Pembagian Data Latih dan Data Uji Terstratifikasi 80:20 (random_state = 42)",
                headers=["Partisi Data", "Total Reservasi", "Kelas 0 (Hadir)", "Kelas 1 (Batal)", "Prevalensi Batal"],
                rows=[
                    [
                        "Dataset Bersih (*Clean Total*)",
                        fmt_int(clean["rows_clean"]),
                        fmt_int(split_dist["clean_0"]),
                        fmt_int(split_dist["clean_1"]),
                        f"{fmt_num(split_dist['clean_pct_1'], 2)}%",
                    ],
                    [
                        "Himpunan Latih (*Training 80%*)",
                        fmt_int(split["train"]),
                        fmt_int(split_dist["train_0"]),
                        fmt_int(split_dist["train_1"]),
                        f"{fmt_num(split_dist['train_pct_1'], 2)}%",
                    ],
                    [
                        "**Himpunan Uji (*Hold-Out 20%*)**",
                        f"**{fmt_int(split['test'])}**",
                        f"**{fmt_int(split_dist['test_0'])}**",
                        f"**{fmt_int(split_dist['test_1'])}**",
                        f"**{fmt_num(split_dist['test_pct_1'], 2)}%**",
                    ],
                ],
                col_widths_in=[1.85, 1.15, 1.15, 1.2, 1.05],
            )
        )

    return blocks
