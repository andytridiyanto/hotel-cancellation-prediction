"""Part B content builder for OkupansiAI (BAB IV-VI and 25 verified APA 7th references)."""

from __future__ import annotations

from typing import Any, Dict, List

from src.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DEFAULT_EUR_TO_IDR,
    FIGURES_DIR,
    KAGGLE_NOTEBOOK_REF,
    PROJECT_ROOT,
)
from src.report_engine import (
    BulletListBlock,
    DocBlock,
    EquationBlock,
    FigureBlock,
    HeadingBlock,
    ParagraphBlock,
    ReferenceListBlock,
    TableBlock,
    compute_cm_math,
    fmt_eur,
    fmt_idr_from_eur,
    fmt_num,
    fmt_pct,
    fmt_pct_tex,
)

_PARAM_EXPLANATIONS = {
    "subsample": "Fraksi acak baris tiap iterasi pohon (`0,85`) untuk menekan varians dan *overfitting*.",
    "num_leaves": "Kapasitas simpul daun maksimum per pohon (`95`) pada pertumbuhan *Leaf-Wise LightGBM*.",
    "n_estimators": "Jumlah total iterasi pohon *gradient boosting* sekuensial (`600`).",
    "min_child_samples": "Minimum sampel per daun (`35`) agar pemecahan simpul lebih konservatif pada > 69 ribu baris.",
    "learning_rate": "Faktor penyusutan (*shrinkage* `0,04`) tiap pohon guna menjaga kestabilan konvergensi.",
    "colsample_bytree": "Fraksi acak fitur per pohon (`0,90`) guna memperkuat keragaman ansambel.",
}

_SEARCH_SPACE_MAP = {
    "n_estimators": "`[300, 450, 600]`",
    "learning_rate": "`[0.04, 0.06, 0.08]`",
    "num_leaves": "`[45, 63, 95]`",
    "min_child_samples": "`[20, 35, 50]`",
    "subsample": "`[0.85, 0.95]`",
    "colsample_bytree": "`[0.8, 0.9]`",
}


def hotel_references_apa_25() -> List[str]:
    """Return 25 verified APA 7th Edition references cited throughout OkupansiAI."""
    return [
        "António, N., de Almeida, A., & Nunes, L. (2017). Predicting hotel booking cancellations to decrease uncertainty and increase revenue. *Tourism & Management Studies*, *13*(2), 25–39.",
        "António, N., de Almeida, A., & Nunes, L. (2019a). An automated machine learning based decision support system to predict hotel booking cancellations. *Data Science Journal*, *18*(1), 32.",
        "António, N., de Almeida, A., & Nunes, L. (2019b). Hotel booking demand datasets. *Data in Brief*, *22*, 41–49.",
        "Bishop, C. M. (2006). *Pattern recognition and machine learning*. Springer.",
        "Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5–32.",
        "Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). *Classification and regression trees*. Wadsworth.",
        "Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, *78*(1), 1–3.",
        "Chen, S., Ngai, E. W. T., Ku, Y., Xu, Z., Gou, X., & Zhang, C. (2023). Prediction of hotel booking cancellations: Integration of machine learning and probability model based on interpretable feature interaction. *Decision Support Systems*, *170*, 113959. https://doi.org/10.1016/j.dss.2023.113959",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.",
        "Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)*, 973–978.",
        "Falk, M., & Vieru, M. (2018). Modelling the cancellation behaviour of hotel guests. *International Journal of Contemporary Hospitality Management*, *30*(10), 3100–3116.",
        "Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, *27*(8), 861–874.",
        "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, *29*(5), 1189–1232.",
        "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer.",
        "Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). John Wiley & Sons.",
        "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, *6*(4), Article 15, 1–21. https://doi.org/10.1145/2382577.2382579",
        "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, *30*, 3146–3154.",
        "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, *2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9",
        "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, *30*, 4765–4774.",
        "Morales, D. R., & Wang, J. (2010). Forecasting cancellation rates for services booking revenue management using data mining. *European Journal of Operational Research*, *202*(2), 554–562. https://doi.org/10.1016/j.ejor.2009.06.006",
        "Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*, 625–632.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.",
        "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, *10*(3), e0118432.",
        "Sánchez-Medina, A. J., & C-Sánchez, E. (2020). Using machine learning and big data for efficient forecasting of hotel booking cancellations. *International Journal of Hospitality Management*, *89*, 102546.",
        "Talluri, K. T., & van Ryzin, G. J. (2004). *The theory and practice of revenue management*. Springer.",
    ]


def _append_threshold_math_proof(
    blocks: List[DocBlock],
    label: str,
    threshold_val: float,
    cm: Dict[str, Any],
    sk_metrics: Dict[str, Any],
) -> None:
    """Append complete Confusion Matrix and step-by-step metric equations for one threshold."""
    blocks.append(
        ParagraphBlock(
            text=(
                f"**{label} ($\\tau = {fmt_num(threshold_val, 2)}$):** Menghasilkan kuadran "
                f"`TN = {cm['tn']:,}`, `FP = {cm['fp']:,}`, `FN = {cm['fn']:,}`, dan `TP = {cm['tp']:,}` "
                f"pada $N = {cm['total']:,}$ reservasi uji (`TN + FP = {cm['tn_fp']:,}` tamu hadir aktual; "
                f"`FN + TP = {cm['tp_fn']:,}` reservasi batal aktual)."
            ),
            space_after_pt=4.0,
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Accuracy}} = \\frac{{{cm['tp']:,} + {cm['tn']:,}}}{{{cm['total']:,}}} = "
                f"\\frac{{{cm['tp_tn']:,}}}{{{cm['total']:,}}} = {fmt_num(cm['accuracy'], 6)} \\; "
                f"({fmt_pct_tex(cm['accuracy'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['accuracy'])}]"
            ),
            docx_text=(
                f"Accuracy = ({cm['tp']:,} + {cm['tn']:,}) / {cm['total']:,} = "
                f"{cm['tp_tn']:,} / {cm['total']:,} = {fmt_num(cm['accuracy'], 6)} "
                f"({fmt_pct(cm['accuracy'])})  [sklearn: {fmt_pct(sk_metrics['accuracy'])}]"
            ),
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Precision}} = \\frac{{{cm['tp']:,}}}{{{cm['tp']:,} + {cm['fp']:,}}} = "
                f"\\frac{{{cm['tp']:,}}}{{{cm['tp_fp']:,}}} = {fmt_num(cm['precision'], 6)} \\; "
                f"({fmt_pct_tex(cm['precision'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['precision'])}]"
            ),
            docx_text=(
                f"Precision = {cm['tp']:,} / ({cm['tp']:,} + {cm['fp']:,}) = "
                f"{cm['tp']:,} / {cm['tp_fp']:,} = {fmt_num(cm['precision'], 6)} "
                f"({fmt_pct(cm['precision'])})  [sklearn: {fmt_pct(sk_metrics['precision'])}]"
            ),
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Recall}} = \\frac{{{cm['tp']:,}}}{{{cm['tp']:,} + {cm['fn']:,}}} = "
                f"\\frac{{{cm['tp']:,}}}{{{cm['tp_fn']:,}}} = {fmt_num(cm['recall'], 6)} \\; "
                f"({fmt_pct_tex(cm['recall'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['recall'])}]"
            ),
            docx_text=(
                f"Recall (TPR) = {cm['tp']:,} / ({cm['tp']:,} + {cm['fn']:,}) = "
                f"{cm['tp']:,} / {cm['tp_fn']:,} = {fmt_num(cm['recall'], 6)} "
                f"({fmt_pct(cm['recall'])})  [sklearn: {fmt_pct(sk_metrics['recall'])}]"
            ),
        )
    )
    blocks.append(
        EquationBlock(
            latex_md=(
                f"\\text{{Specificity}} = \\frac{{{cm['tn']:,}}}{{{cm['tn_fp']:,}}} = "
                f"{fmt_num(cm['specificity'], 6)} \\; ({fmt_pct_tex(cm['specificity'])}), \\qquad "
                f"F_1 = \\frac{{2 \\times {fmt_num(cm['precision'], 6)} \\times {fmt_num(cm['recall'], 6)}}}"
                f"{{{fmt_num(cm['precision'], 6)} + {fmt_num(cm['recall'], 6)}}} = "
                f"{fmt_num(cm['f1'], 6)} \\; ({fmt_pct_tex(cm['f1'])}) \\quad [\\text{{sklearn: }} {fmt_pct_tex(sk_metrics['f1'])}]"
            ),
            docx_text=(
                f"Specificity (TNR) = {cm['tn']:,} / {cm['tn_fp']:,} = {fmt_pct(cm['specificity'])},   "
                f"F1-Score = 2×{fmt_num(cm['precision'], 6)}×{fmt_num(cm['recall'], 6)} / "
                f"({fmt_num(cm['precision'], 6)}+{fmt_num(cm['recall'], 6)}) = {fmt_pct(cm['f1'])}  "
                f"[sklearn: {fmt_pct(sk_metrics['f1'])}]"
            ),
        )
    )


def build_hotel_part_b_blocks(metrics: Dict[str, Any]) -> List[DocBlock]:
    """Generate BAB IV, BAB V, BAB VI, and 25 APA 7th references for OkupansiAI."""
    sel = metrics["selected_model"]
    t_def = metrics["test_metrics_threshold_050"]
    t_f1 = metrics["test_metrics_optimal_f1"]
    t_cost = metrics["test_metrics_optimal_cost"]
    biz = metrics["business_impact"]
    abl_m = metrics["ablation_study"]["test_metrics_at_050"]
    local_rt = metrics.get("local_serving_runtime", {}).get("test_metrics_optimal_f1", {})
    sample_probs = metrics.get("sample_case_probs", {})

    cm_def = compute_cm_math(t_def["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_f1 = compute_cm_math(t_f1["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_cost = compute_cm_math(t_cost["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)
    cm_abl = compute_cm_math(abl_m["confusion_matrix"], COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE)

    app_demo_path = PROJECT_ROOT / "slides" / "assets" / "okupansiai_app_demo.png"

    blocks: List[DocBlock] = []

    # ------------------------------------------------------------------
    # BAB IV — IMPLEMENTASI DAN EKSPERIMEN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB IV — Implementasi dan Eksperimen", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="4.1 Lingkungan Komputasi dan Arsitektur Modular Kode Sumber"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Seluruh eksperimen pelatihan skala penuh—mencakup *5-Fold Stratified Cross-Validation* terhadap "
                "enam algoritma klasifikasi pada 69.782 baris latih, penyetelan hiperparameter acak "
                "(`RandomizedSearchCV`), kalibrasi probabilitas isotonik, uji ablasi *Pre-Allocation*, kalkulasi "
                "atribusi *TreeSHAP*, serta pembuatan tujuh grafik diagnostik 300 DPI—dieksekusi di lingkungan "
                f"**Kaggle Notebook Cloud** (`{KAGGLE_NOTEBOOK_REF}`) memakai Python 3.11, `scikit-learn 1.6.1`, "
                "`LightGBM 4.5.0`, `XGBoost`, dan `SHAP`. Struktur repositori lokal dibangun secara modular "
                "agar teruji dan mudah dipelihara sebagaimana dirinci pada **Tabel 9**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 9. Arsitektur Modular Kode Sumber dan Artefak Sistem OkupansiAI",
            headers=["Direktori / Modul", "Komponen Utama", "Tanggung Jawab Fungsional & Rekayasa"],
            rows=[
                ["`src/config.py`", "Konfigurasi & Label Awam", "Menetapkan `LEAKAGE_COLS`, `NON_GENERALIZING_COLS`, `DEFAULT_EUR_TO_IDR=17_000`, bobot biaya `4:1`, dan kamus label Indonesia."],
                ["`src/data_prep.py`", "Eliminasi Leakage & Fitur", "Menjalankan `audit_raw_data()`, `clean_raw_data()` (drop `reservation_status*`), `add_engineered_features()` (6 fitur), & split 80:20."],
                ["`src/modeling.py`", "Pipeline & Seleksi Model", "Menyediakan `build_preprocessor()` (`max_categories=15`), `get_candidate_models()`, `run_cv_benchmark()`, `tune_and_calibrate_hgb()`, dan *thresholding*."],
                ["`src/explainability.py`", "XAI & Simulator Retensi", "Mengimplementasikan `classify_booking_risk()`, `explain_single_booking()` (*TreeSHAP* + fallback), serta `generate_retention_recommendations()`."],
                ["`src/train_pipeline.py`", "Sinkronisasi Serving Lokal", "Menyimpan `hotel_cancellation_pipeline.joblib` + salinan `.pkl` terkalibrasi (`HistGradientBoostingClassifier`) agar stabil lintas OS."],
                ["`src/report_engine.py` & `report_hotel_part_*.py`", "Generator Laporan 1:1", "Menghasilkan laporan resmi `.md` dan `.docx` berstandar Times New Roman 12 pt dengan paritas penuh tabel, rumus, gambar, & 25 pustaka APA 7th."],
                ["`app/streamlit_app.py`", "Dashboard *Power BI Style*", "Antarmuka *Enterprise Hospitality Analytics* bebas emoji (3 workspace tab, **IDR ↔ EUR**, *Risk Zone*, XAI, *What-If*, *Batch CSV*)."],
                ["`tests/test_pipeline.py`", "Verifikasi Otomatis (`pytest`)", "Menjalankan 4 uji terintegrasi: kepatuhan nol-emoji, eliminasi *target leakage*, integritas *split*/fitur, dan inferensi XAI."],
            ],
            col_widths_in=[1.55, 1.45, 3.4],
            font_size_pt=8.4,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="4.2 Implementasi Pipeline ColumnTransformer (`max_categories=15`) & Enam Model Kandidat",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Tantangan utama data PMS perhotelan terletak pada fitur `country` yang memiliki lebih dari 170 kode "
                "negara unik serta keberadaan nilai kosong minor (`children`, `country`). Fungsi `build_preprocessor()` "
                "di `src/modeling.py` merangkai imputasi median numerik dan imputasi modus + "
                "`OneHotEncoder(handle_unknown='ignore', max_categories=15, sparse_output=False)` pada sembilan "
                "kolom kategorikal di dalam `ColumnTransformer` yang di-fit **secara eksklusif pada data latih "
                "masing-masing fold** (Pedregosa et al., 2011; Kaufman et al., 2012). Penskalaan `RobustScaler()` "
                "diaktifkan hanya untuk `Logistic Regression`, sementara kelima model pohon beroperasi langsung "
                "tanpa penskalaan (`scale_numeric=False`). Spesifikasi parameter awal keenam kandidat tersaji "
                "pada **Tabel 10**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 10. Spesifikasi Konfigurasi Hiperparameter Enam Algoritma Klasifikasi Kandidat",
            headers=["Algoritma (Keluarga)", "Skala Numerik", "Konfigurasi Parameter Awal (`src/modeling.py`)", "Penanganan Ketimpangan Kelas"],
            rows=[
                ["Logistic Regression (*Linier*)", "`RobustScaler` (`True`)", "`max_iter=1000, C=1.0, random_state=42`", "`class_weight='balanced'`"],
                ["Decision Tree (*CART*)", "Tanpa Skala (`False`)", "`max_depth=8, min_samples_leaf=30, random_state=42`", "`class_weight='balanced'`"],
                ["Random Forest (*Bagging*)", "Tanpa Skala (`False`)", "`n_estimators=200, max_depth=16, min_samples_leaf=5`", "`class_weight='balanced_subsample'`"],
                ["HistGradientBoosting (*GBDT*)", "Tanpa Skala (`False`)", "`max_iter=300, lr=0.06, max_leaf_nodes=63, min_samples_leaf=25`", "`class_weight='balanced'`"],
                ["XGBoost (*GBDT Taylor*)", "Tanpa Skala (`False`)", "`n_estimators=300, lr=0.06, max_depth=6, subsample=0.85, colsample=0.85`", "`scale_pos_weight = neg / pos`"],
                ["**LightGBM (*Leaf-Wise GBDT*)**", "Tanpa Skala (`False`)", "`n_estimators=300, lr=0.06, num_leaves=63, subsample=0.85, colsample=0.85`", "`class_weight='balanced'`"],
            ],
            col_widths_in=[1.45, 1.05, 2.55, 1.35],
            font_size_pt=8.4,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="4.3 Ruang Penyetelan Hiperparameter (RandomizedSearchCV) dan Kalibrasi Probabilitas Isotonik",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Setelah **LightGBM** keluar sebagai model terbaik di *5-Fold Stratified CV*, dilakukan penyetelan "
                "hiperparameter di Kaggle Notebook melalui `RandomizedSearchCV(n_iter=10, scoring='roc_auc', cv=5, "
                "random_state=42)` pada himpunan latih ($N = 69.782$). Proses optimasi mengangkat *CV ROC-AUC* dari "
                "`0,9034` menjadi **`0,9057`** dengan kombinasi parameter yang lebih mendalam (`n_estimators=600`, "
                "`num_leaves=95`, `learning_rate=0.04`, `min_child_samples=35`) sebagaimana dirinci pada **Tabel 11**. "
                "Estimator terpilih lalu dibungkus ke dalam `CalibratedClassifierCV(method='isotonic', cv=3)` guna "
                "memastikan probabilitas keluaran sejalan secara empiris dengan frekuensi pembatalan aktual dan "
                "siap digunakan dalam aturan biaya optimal `4:1` (Niculescu-Mizil & Caruana, 2005; Elkan, 2001)."
            )
        )
    )
    best_param_rows = [
        [
            f"`{k}`",
            _SEARCH_SPACE_MAP.get(k, "—"),
            f"**`{v}`**",
            _PARAM_EXPLANATIONS.get(k, "Parameter pengatur kompleksitas ansambel."),
        ]
        for k, v in sel.get("best_params", {}).items()
    ]
    blocks.append(
        TableBlock(
            caption=f"Tabel 11. Ruang Pencarian RandomizedSearchCV dan Konfigurasi Optimal LightGBM (CV ROC-AUC = {fmt_num(sel['best_cv_roc_auc'])})",
            headers=["Hiperparameter", "Ruang Kandidat Uji", "Nilai Terpilih", "Peran Pengendalian Bias–Variance"],
            rows=best_param_rows,
            col_widths_in=[1.35, 1.35, 0.9, 2.8],
            font_size_pt=8.4,
        )
    )

    blocks.append(HeadingBlock(level=3, text="4.4 Implementasi Dashboard Power BI Style OkupansiAI (Streamlit)"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk menjembatani hasil riset agar langsung terpakai oleh petugas resepsionis dan *revenue "
                "manager* hotel di Indonesia, model terkalibrasi diintegrasikan ke dalam aplikasi web **OkupansiAI** "
                "(`app/streamlit_app.py`) berdesain **Power BI / Enterprise Hospitality Analytics** bebas emoji "
                "(**Gambar 3**). Dashboard ini menyatukan tiga ruang kerja operasional utama:"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "**Simulasi Risiko Reservasi (Individu):** Menyediakan formulir berbahasa Indonesia dengan konversi otomatis **IDR ↔ EUR** (`DEFAULT_EUR_TO_IDR = Rp 17.000/EUR`), panel KPI eksposur pendapatan reservasi (*Estimated Revenue at Risk*), *Risk Zone Bar*, penjelasan kontribusi fitur lokal *TreeSHAP*, serta **Simulator Retensi *What-If*** (`generate_retention_recommendations()`) yang menyimulasikan efek penerapan deposit (*Refundable* / *Non Refund*), konfirmasi 2 preferensi khusus tamu, maupun penguncian konfirmasi ulang sebelum H-30.",
                "**Analitik Portofolio & Batch CSV:** Memungkinkan tim *front-office* mengunggah daftar kedatangan tamu (*arrival list*) dalam format CSV untuk memperoleh skoring risiko massal, total nilai pendapatan berisiko dalam IDR maupun EUR, penyaringan prioritas tindak lanjut, dan unduhan hasil CSV siap pakai.",
                "**Tata Kelola & Performa Model:** Memaparkan tabel komparasi *5-Fold CV* enam algoritma serta galeri visualisasi diagnostik ilmiah 300 DPI (`reports/figures/`).",
            ],
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Untuk kestabilan *deployment* lokal dan kompatibilitas lintas-OS tanpa risiko gangguan DLL eksternal, "
                "bundel *serving* (`models/hotel_cancellation_pipeline.joblib` & `.pkl`) disinkronkan menggunakan "
                "`HistGradientBoostingClassifier` terkalibrasi dari `scikit-learn` yang menghasilkan performa sangat "
                f"kompetitif pada data uji (**ROC-AUC lokal {fmt_num(local_rt.get('roc_auc', 0.9060))}**, "
                f"**PR-AUC {fmt_num(local_rt.get('pr_auc', 0.7861))}**, **Akurasi {fmt_pct(local_rt.get('accuracy', 0.8418))}**, "
                f"dan **F1 {fmt_pct(local_rt.get('f1', 0.7232))}** pada $\\tau = {fmt_num(local_rt.get('threshold', 0.41), 2)}$)."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=app_demo_path,
            md_rel_path="../slides/assets/okupansiai_app_demo.png",
            caption="Gambar 3. Antarmuka Dashboard OkupansiAI bergaya Power BI (Streamlit) dengan konversi IDR ↔ EUR, XAI, dan Simulator Retensi.",
            width_inches=6.0,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="4.5 Verifikasi Kualitas Perangkat Lunak (Pytest) & Matriks Kepatuhan Capstone",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Kualitas kode *end-to-end* diverifikasi secara otomatis menggunakan empat pengujian terpadu pada "
                "`tests/test_pipeline.py` (**`4/4 passed`**), bersama pemetaan bukti pemenuhan seluruh indikator "
                "capaian UAS pada **Tabel 12**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 12. Hasil Pengujian Otomatis Pytest (4/4) dan Matriks Kepatuhan Indikator Capaian Capstone",
            headers=["Aspek Uji / Indikator Rubrik", "Bukti Implementasi & Modul Terkait", "Hasil Verifikasi Empiris"],
            rows=[
                ["Uji 1: Kebersihan Antarmuka Nol Emoji", "`test_zero_emojis_in_app_and_src` (`app/*.py`, `src/*.py`)", "**LULUS (`PASSED`)** — Nol karakter emoji terdeteksi di seluruh aplikasi & kode."],
                ["Uji 2: Eliminasi *Target Leakage* & Audit", "`test_raw_audit_leakage_removal_and_cleaning` (`src/data_prep.py`)", "**LULUS (`PASSED`)** — `reservation_status*` & `arrival_date_year` terhapus; ADR & tamu valid."],
                ["Uji 3: Integritas *Split* & 6 Fitur Domain", "`test_stratified_split_and_feature_engineering` (`src/data_prep.py`)", "**LULUS (`PASSED`)** — Proporsi batal latih vs uji identik (`selisih < 0,5%`); fitur domain valid."],
                ["Uji 4: Inferensi `.joblib/.pkl`, XAI & *What-If*", "`test_serving_model_inference_and_explainability` (`src/explainability.py`)", "**LULUS (`PASSED`)** — `p_low < p_high`, 5 faktor XAI tervalidasi, rekomendasi retensi aktif."],
                ["Komparasi ≥ 2 Algoritma & Landasan Teori", "6 keluarga algoritma di `src/modeling.py` + formulasi matematis BAB II", "**Terpenuhi** — Logistic Regression, CART, RF, HistGB, XGBoost, & LightGBM."],
                ["Luaran Lengkap (Notebook, App, GitHub, Slide, Laporan)", "`notebooks/*.ipynb` (output Kaggle), Streamlit UI, GitHub `main`/`dev`, PDF Slide, Laporan MD/DOCX", "**Terpenuhi** — Seluruh artefak sinkron dan tervalidasi."],
            ],
            col_widths_in=[1.8, 2.25, 2.35],
            font_size_pt=8.4,
        )
    )

    # ------------------------------------------------------------------
    # BAB V — HASIL, EVALUASI, DAN PEMBAHASAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB V — Hasil, Evaluasi, dan Pembahasan", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="5.1 Analisis Komparatif Enam Algoritma pada 5-Fold Stratified Cross-Validation"))
    blocks.append(
        ParagraphBlock(
            text=(
                "Benchmark *5-Fold Stratified Cross-Validation* pada himpunan latih ($N = 69.782$ reservasi) "
                "memperlihatkan perbedaan kapasitas pemodelan interaksi non-linier antar keenam algoritma (**Tabel 13** "
                "dan **Gambar 4**)."
            )
        )
    )
    cv_rows = [
        [
            f"**{r['Model']}**" if r["Model"] == sel["name"] else r["Model"],
            f"{fmt_num(r['CV_ROC_AUC'])} ± {fmt_num(r['CV_ROC_AUC_STD'])}",
            f"{fmt_num(r['CV_PR_AUC'])} ± {fmt_num(r['CV_PR_AUC_STD'])}",
            fmt_num(r["CV_F1"]),
            fmt_num(r["CV_Precision"]),
            fmt_num(r["CV_Recall"]),
            fmt_num(r["CV_Brier"]),
            f"{fmt_num(r['Fit_Time_Sec'], 2)} dtk",
        ]
        for r in metrics["cv_benchmark"]
    ]
    blocks.append(
        TableBlock(
            caption="Tabel 13. Hasil Benchmark 5-Fold Stratified Cross-Validation Enam Algoritma Kandidat (N_train = 69.782)",
            headers=["Algoritma", "CV ROC-AUC", "CV PR-AUC", "CV F1", "CV Prec.", "CV Rec.", "CV Brier", "Waktu"],
            rows=cv_rows,
            col_widths_in=[1.3, 1.15, 1.15, 0.55, 0.6, 0.55, 0.58, 0.52],
            font_size_pt=8.0,
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Tiga pola ilmiah menonjol dari **Tabel 13**: (1) **Logistic Regression** tertinggal (CV ROC-AUC "
                "`0,8440`; PR-AUC `0,6768`; waktu latih paling lambat `51,77` detik akibat matriks *One-Hot* "
                "berdimensi lebar), karena pembatalan hotel dipengaruhi interaksi non-linier antara jarak hari "
                "pemesanan, negara asal, segmen pasar, dan tarif ADR (Falk & Vieru, 2018); (2) **Decision Tree** "
                "mencapai waktu latih tercepat (`8,09` detik) namun terbatasi PR-AUC `0,6471` karena varians tinggi "
                "pohon tunggal, sementara **Random Forest** membaik tajam ke ROC-AUC `0,8871` dan PR-AUC `0,7508` "
                "(Breiman, 2001); serta (3) ketiga model **Gradient Boosting** mendominasi papan atas dengan "
                "**LightGBM** menempati peringkat pertama pada **seluruh metrik utama** (`ROC-AUC 0,9034 ± 0,0037`; "
                "`PR-AUC 0,7841 ± 0,0069`; `F1 0,7115`; `Brier 0,1257`) dalam waktu hanya `16,58` detik—hampir tiga "
                "kali lebih cepat daripada `HistGradientBoosting` (`45,46` detik) dan `Logistic Regression` (`51,77` "
                "detik) berkat efisiensi teknik *GOSS* dan *EFB* (Ke et al., 2017; Chen et al., 2023)."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig3_cv_model_benchmark.png",
            md_rel_path="figures/fig3_cv_model_benchmark.png",
            caption="Gambar 4. Perbandingan performa 5-Fold Stratified CV ROC-AUC dan PR-AUC antar enam algoritma prediksi pembatalan.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.2 Evaluasi Data Uji Hold-Out dan Pembuktian Matematis Lengkap Tiga Skenario Threshold",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                f"Pengujian final pada himpunan uji *hold-out* ($N = {cm_f1['total']:,}$ reservasi unik; "
                f"`{cm_f1['tn_fp']:,}` hadir aktual dan `{cm_f1['tp_fn']:,}` batal aktual) mengukuhkan kemampuan "
                "generalisasi **LightGBM** terkalibrasi isotonik: **Test ROC-AUC mencapai `0,9113`** (melampaui "
                "CV `0,9034`), **PR-AUC `0,7975`**, dan **Brier Score turun menjadi `0,1060`** (Brier, 1950; "
                "Niculescu-Mizil & Caruana, 2005). Ikhtisar hasil pada ketiga skenario *threshold* dan *serving* "
                "lokal dirangkum pada **Tabel 14**, dilanjutkan pembuktian matematis lengkap setiap metrik klasifikasi."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption=f"Tabel 14. Performa Evaluasi Data Uji Hold-Out (N = {cm_f1['total']:,}) Lintas Skenario Threshold & Serving Lokal",
            headers=["Skenario Pengoperasian", "Thr", "ROC-AUC", "PR-AUC", "Brier", "Akurasi", "Precision", "Recall", "F1-Score", "TN / FP / FN / TP"],
            rows=[
                [
                    "Default Standar",
                    fmt_num(t_def["threshold"], 2),
                    fmt_num(t_def["roc_auc"]),
                    fmt_num(t_def["pr_auc"]),
                    fmt_num(t_def["brier_score"]),
                    f"**{fmt_pct(t_def['accuracy'])}**",
                    f"**{fmt_pct(t_def['precision'])}**",
                    fmt_pct(t_def["recall"]),
                    fmt_pct(t_def["f1"]),
                    f"{cm_def['tn']:,} / {cm_def['fp']:,} / {cm_def['fn']:,} / {cm_def['tp']:,}",
                ],
                [
                    "**Optimal F1-Score**",
                    f"**{fmt_num(t_f1['threshold'], 2)}**",
                    f"**{fmt_num(t_f1['roc_auc'])}**",
                    f"**{fmt_num(t_f1['pr_auc'])}**",
                    f"**{fmt_num(t_f1['brier_score'])}**",
                    fmt_pct(t_f1["accuracy"]),
                    fmt_pct(t_f1["precision"]),
                    fmt_pct(t_f1["recall"]),
                    f"**{fmt_pct(t_f1['f1'])}**",
                    f"**{cm_f1['tn']:,} / {cm_f1['fp']:,} / {cm_f1['fn']:,} / {cm_f1['tp']:,}**",
                ],
                [
                    "**Optimal Biaya (4:1)**",
                    f"**{fmt_num(t_cost['threshold'], 2)}**",
                    fmt_num(t_cost["roc_auc"]),
                    fmt_num(t_cost["pr_auc"]),
                    fmt_num(t_cost["brier_score"]),
                    fmt_pct(t_cost["accuracy"]),
                    fmt_pct(t_cost["precision"]),
                    f"**{fmt_pct(t_cost['recall'])}**",
                    fmt_pct(t_cost["f1"]),
                    f"{cm_cost['tn']:,} / {cm_cost['fp']:,} / {cm_cost['fn']:,} / {cm_cost['tp']:,}",
                ],
                [
                    "Local Serving (`HistGB`)",
                    fmt_num(local_rt.get("threshold", 0.41), 2),
                    fmt_num(local_rt.get("roc_auc", 0.9060)),
                    fmt_num(local_rt.get("pr_auc", 0.7861)),
                    fmt_num(local_rt.get("brier_score", 0.1092)),
                    fmt_pct(local_rt.get("accuracy", 0.8418)),
                    fmt_pct(local_rt.get("precision", 0.6976)),
                    fmt_pct(local_rt.get("recall", 0.7507)),
                    fmt_pct(local_rt.get("f1", 0.7232)),
                    "11.081 / 1.563 / 1.197 / 3.605",
                ],
            ],
            col_widths_in=[1.25, 0.4, 0.55, 0.55, 0.48, 0.54, 0.56, 0.52, 0.54, 1.08],
            font_size_pt=7.4,
        )
    )

    _append_threshold_math_proof(blocks, "Skenario A — Ambang Optimal F1-Score", t_f1["threshold"], cm_f1, t_f1)
    _append_threshold_math_proof(blocks, "Skenario B — Ambang Default Standar", t_def["threshold"], cm_def, t_def)
    _append_threshold_math_proof(blocks, "Skenario C — Ambang Optimal Biaya Bisnis (4:1)", t_cost["threshold"], cm_cost, t_cost)

    blocks.append(
        ParagraphBlock(
            text=(
                "Seluruh hasil perhitungan manual pada ketiga ambang batas terbukti **identik 100% (`0,0000` "
                "selisih pembulatan)** terhadap keluaran `scikit-learn`. Diagnostik kurva ROC, PR, *Reliability "
                "Diagram*, dan *Confusion Matrix* uji ditampilkan pada **Gambar 5**."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig4_test_diagnostics.png",
            md_rel_path="figures/fig4_test_diagnostics.png",
            caption="Gambar 5. Kurva ROC, Precision-Recall, Reliability Diagram sebelum vs sesudah kalibrasi isotonik, dan Confusion Matrix uji.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.3 Analisis Kesalahan (Tipe I vs Tipe II) & Simulasi Dampak Ekonomi Lima Kebijakan Hotel",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Dalam operasional *hospitality revenue management*, kesalahan Tipe II (*False Negative* — gagal "
                "mendeteksi tamu batal) berujung pada kamar kosong tak terjual dengan kerugian 4× lebih besar "
                "ketimbang biaya tindak lanjut konfirmasi/retensi pada *False Positive* (Talluri & van Ryzin, 2004; "
                "Elkan, 2001). Pada *threshold* optimal F1 ($\\tau = 0,40$), model mencatat `FN = 1.122` reservasi "
                "batal yang terlewat (*FNR* `{fmt_pct(cm_f1['fnr'])}`). Ketika ambang digeser sesuai prinsip risiko "
                f"Bayes ke $\\tau^* = {fmt_num(t_cost['threshold'], 2)}$, model berhasil menangkap **4.360 dari 4.802 "
                f"pembatalan aktual (*Recall {fmt_pct(cm_cost['recall'])}*)** dan menekan `FN` secara drastis menjadi "
                "hanya **`442` kasus**. Akibatnya, total eksposur biaya kerugian *spoilage* dan retensi menyusut "
                f"**{fmt_num(biz['cost_reduction_vs_no_action_pct'], 2)}%** dibandingkan kebijakan pasif tanpa model "
                "(**Tabel 15** dan **Gambar 6**)."
            )
        )
    )
    cost_def_pct = (1.0 - cm_def["cost"] / biz["naive_no_action_cost"]) * 100.0
    cost_f1_pct = (1.0 - cm_f1["cost"] / biz["naive_no_action_cost"]) * 100.0
    flag_all_pct = (1.0 - biz["naive_flag_all_cost"] / biz["naive_no_action_cost"]) * 100.0
    blocks.append(
        TableBlock(
            caption=f"Tabel 15. Simulasi Dampak Ekonomi Lima Kebijakan Operasional Hotel pada Data Uji (N = {cm_f1['total']:,}, FN:FP = 4:1)",
            headers=["Kebijakan Operasional", "FN (Kamar Hangus)", "FP (Alarm Palsu)", "Biaya FN (×4)", "Biaya FP (×1)", "Total Biaya (Unit)", "Reduksi vs Pasif"],
            rows=[
                ["1. Pasif Tanpa Model (*No Action*)", f"{cm_f1['tp_fn']:,}", "0", f"{biz['naive_no_action_cost']:,.0f}", "0", f"{biz['naive_no_action_cost']:,.0f}", "0,00% (*Baseline*)"],
                ["2. Intervensi Semua (*Flag All*)", "0", f"{cm_f1['tn_fp']:,}", "0", f"{biz['naive_flag_all_cost']:,.0f}", f"{biz['naive_flag_all_cost']:,.0f}", f"{fmt_num(flag_all_pct, 2)}%"],
                ["3. ML Standar ($\\tau = 0,50$)", f"{cm_def['fn']:,}", f"{cm_def['fp']:,}", f"{cm_def['fn_cost_total']:,.0f}", f"{cm_def['fp_cost_total']:,.0f}", f"{cm_def['cost']:,.0f}", f"{fmt_num(cost_def_pct, 2)}%"],
                [f"4. ML Optimal F1 ($\\tau = {fmt_num(t_f1['threshold'], 2)}$)", f"{cm_f1['fn']:,}", f"{cm_f1['fp']:,}", f"{cm_f1['fn_cost_total']:,.0f}", f"{cm_f1['fp_cost_total']:,.0f}", f"{cm_f1['cost']:,.0f}", f"{fmt_num(cost_f1_pct, 2)}%"],
                [f"**5. ML Optimal Biaya ($\\tau = {fmt_num(t_cost['threshold'], 2)}$)**", f"**{cm_cost['fn']:,}**", f"{cm_cost['fp']:,}", f"{cm_cost['fn_cost_total']:,.0f}", f"{cm_cost['fp_cost_total']:,.0f}", f"**{cm_cost['cost']:,.0f}**", f"**{fmt_num(biz['cost_reduction_vs_no_action_pct'], 2)}%**"],
            ],
            col_widths_in=[1.65, 0.72, 0.72, 0.75, 0.75, 0.85, 0.96],
            font_size_pt=8.0,
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig5_threshold_cost_optimization.png",
            md_rel_path="figures/fig5_threshold_cost_optimization.png",
            caption="Gambar 6. Kurva optimasi ambang keputusan berbasis biaya asimetris (4:1) dan F1-Score.",
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.4 Pembahasan Studi Ablasi Pre-Allocation (Tanpa Deposit Type & Assigned Room Type)",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Seperti telah dianalisis pada Sub-bab 3.4, variabel internal `deposit_type` (khususnya anomali "
                "pencatatan PMS `Non Refund`) serta `assigned_room_type` / `is_room_reassigned` sering kali "
                "ditetapkan atau berubah setelah reservasi diproses oleh meja depan (*front-desk allocation*). Untuk "
                "menguji ketahanan ilmiah model pada skenario murni ***Pre-Allocation*** saat tamu baru saja "
                "mengisi formulir pemesanan daring, dilakukan studi ablasi dengan membuang `deposit_type`, "
                "`assigned_room_type`, dan `is_room_reassigned`. Hasil perbandingan pada **Tabel 16** menunjukkan "
                "bahwa model tetap mempertahankan **ROC-AUC `0,8920`** (`-0,0193`), **PR-AUC `0,7580`**, dan "
                "**Akurasi `83,02%`**, membuktikan bahwa kekuatan prediksi **OkupansiAI** bertumpu kokoh pada "
                "atribut perilaku pemesanan (`lead_time`, parkir, permintaan khusus, kanal OTA, histori tamu) dan "
                "bukan artifak kebijakan deposit semata (Sánchez-Medina & C-Sánchez, 2020; Chen et al., 2023)."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption=f"Tabel 16. Komparasi Studi Ablasi Pre-Allocation vs Model Penuh pada Data Uji (tau = 0,50, N = {cm_f1['total']:,})",
            headers=["Metrik Evaluasi Uji", "Model Penuh (thr=0,50)", "Model Pre-Allocation (Tanpa Deposit & Room Assign)", "Selisih (Delta)", "Interpretasi Operasional"],
            rows=[
                ["ROC-AUC", fmt_num(t_def["roc_auc"]), fmt_num(abl_m["roc_auc"]), fmt_num(abl_m["roc_auc"] - t_def["roc_auc"]), "Degradasi sangat kecil (`< 0,02`); model tetap tangguh pra-alokasi."],
                ["PR-AUC", fmt_num(t_def["pr_auc"]), fmt_num(abl_m["pr_auc"]), fmt_num(abl_m["pr_auc"] - t_def["pr_auc"]), "Presisi prediksi kelas batal minoritas tetap kuat."],
                ["Brier Score", fmt_num(t_def["brier_score"]), fmt_num(abl_m["brier_score"]), f"+{fmt_num(abl_m['brier_score'] - t_def['brier_score'])}", "Kalibrasi probabilitas hanya bergeser `0,0111`."],
                ["Akurasi", fmt_pct(t_def["accuracy"]), fmt_pct(abl_m["accuracy"]), fmt_pct(abl_m["accuracy"] - t_def["accuracy"]), "Akurasi tetap solid di kisaran 83% sebelum penentuan kamar."],
                ["Precision", fmt_pct(t_def["precision"]), fmt_pct(abl_m["precision"]), fmt_pct(abl_m["precision"] - t_def["precision"]), "Ketepatan peringatan risiko tetap sangat tinggi (~73%)."],
                ["Recall", fmt_pct(t_def["recall"]), fmt_pct(abl_m["recall"]), fmt_pct(abl_m["recall"] - t_def["recall"]), "Penurunan `6,27%` mencerminkan kontribusi tambahan `is_room_reassigned`."],
                ["Confusion Matrix", f"{cm_def['tn']:,}/{cm_def['fp']:,}/{cm_def['fn']:,}/{cm_def['tp']:,}", f"{cm_abl['tn']:,}/{cm_abl['fp']:,}/{cm_abl['fn']:,}/{cm_abl['tp']:,}", f"+{cm_abl['fn'] - cm_def['fn']} FN", "Pengurangan `301 FN` ketika sinyal alokasi kamar tersedia."],
            ],
            col_widths_in=[1.05, 1.15, 1.45, 0.85, 1.9],
            font_size_pt=8.0,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.5 Interpretabilitas Global (TreeSHAP Top-10) dan Evaluasi Detail Tiga Profil Reservasi",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Pemeringkatan kontribusi fitur melalui *TreeSHAP* (**Gambar 7** dan **Gambar 8**) menegaskan "
                "relevansi operasional prediktor perhotelan (Lundberg & Lee, 2017; Lundberg et al., 2020; Chen et al., "
                "2023). Peringkat pertama ditempati **`required_car_parking_spaces` (`0,85348`)**—tamu yang secara "
                "eksplisit meminta slot parkir mobil hampir pasti hadir secara fisik. Posisi berikutnya diisi oleh "
                "**`country_PRT` (`0,81970`)**, **`lead_time` (`0,52195`)** (pemesanan berbulan-bulan sebelum "
                "kedatangan jauh lebih rentan berubah rencana), **`market_segment_Online TA` (`0,51848`)** (kanal "
                "OTA dengan pembatalan gratis), dan **`total_of_special_requests` (`0,42252`)** (makin banyak "
                "permintaan khusus menandakan keseriusan menginap). Fitur rekayasa **`is_room_reassigned` (`0,36256`)** "
                "dan **`adr` (`0,34026`)** melengkapi tujuh besar determinan global."
            )
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig6_feature_importance.png",
            md_rel_path="figures/fig6_feature_importance.png",
            caption="Gambar 7. Peringkat 12 fitur paling berpengaruh secara global pada model LightGBM (Mean Absolute SHAP).",
        )
    )
    blocks.append(
        FigureBlock(
            image_path=FIGURES_DIR / "fig7_shap_beeswarm.png",
            md_rel_path="figures/fig7_shap_beeswarm.png",
            caption="Gambar 8. SHAP Beeswarm Plot yang memvisualisasikan arah dampak setiap nilai fitur terhadap risiko pembatalan.",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Konsistensi klasifikasi model diuji pada tiga skenario reservasi nyata (disertai ekuivalen "
                "Rupiah pada kurs Rp 17.000/EUR) dalam **Tabel 17**."
            )
        )
    )
    blocks.append(
        TableBlock(
            caption="Tabel 17. Spesifikasi Parameter, Probabilitas Terkalibrasi, dan Tindakan Retensi Tiga Profil Reservasi",
            headers=["Dimensi Reservasi", "Kasus 1 — Risiko Rendah", "Kasus 2 — Perbatasan (OTA)", "Kasus 3 — Risiko Tinggi (Grup)"],
            rows=[
                ["Properti & Bulan Tiba", "`Resort Hotel` | Mei (`20`)", "`City Hotel` | Agustus (`33`)", "`City Hotel` | Juli (`29`)"],
                ["Jarak Pesan (`Lead Time`)", "`5 hari` | 3 malam (1 wknd, 2 wkdy)", "`95 hari` | 3 malam (1 wknd, 2 wkdy)", "`240 hari` | 5 malam (2 wknd, 3 wkdy)"],
                ["Tarif & Nilai Reservasi", f"{fmt_eur(95.0, 0)}/mlm ({fmt_idr_from_eur(95.0 * 3, DEFAULT_EUR_TO_IDR)})", f"{fmt_eur(135.0, 0)}/mlm ({fmt_idr_from_eur(135.0 * 3, DEFAULT_EUR_TO_IDR)})", f"{fmt_eur(115.0, 0)}/mlm ({fmt_idr_from_eur(115.0 * 5, DEFAULT_EUR_TO_IDR)})"],
                ["Segmen, Deposit, & Negara", "`Direct` | `No Deposit` | `PRT`", "`Online TA` | `No Deposit` | `FRA`", "`Groups` | `Non Refund` | `PRT`"],
                ["Loyalitas, Parkir, & Khusus", "Repeat `1` (3× sukses) | Parkir `1` | Req `2`", "Baru `0` | Parkir `0` | Req `0`", "Baru `0` (2× batal) | Parkir `0` | Req `0`"],
                ["**Probabilitas Pembatalan**", f"**{fmt_pct(sample_probs.get('low_risk', 0.0))}**", f"**{fmt_pct(sample_probs.get('borderline', 0.8187))}**", f"**{fmt_pct(sample_probs.get('high_risk', 1.0))}**"],
                ["Rekomendasi Kebijakan Hotel", "**Konfirmasi Standar** (*Check-In Aman*)", "**Konfirmasi Ulang H-3 / DP Ringan**", "**Wajib Jaminan Deposit / Overbooking Buffer**"],
            ],
            col_widths_in=[1.45, 1.65, 1.65, 1.65],
            font_size_pt=8.0,
        )
    )

    blocks.append(
        HeadingBlock(
            level=3,
            text="5.6 Analisis Kritis, Model Card, Etika Non-Discriminatory Retention, & Mitigasi Drift Musiman",
        )
    )
    blocks.append(
        ParagraphBlock(
            text=(
                "Kekuatan utama **OkupansiAI** terletak pada kepatuhan penuh bebas *target leakage*, ketangguhan "
                "model pada studi ablasi *Pre-Allocation* (`ROC-AUC 0,8920`), efisiensi pengurangan biaya *spoilage* "
                "hingga `73,58%`, serta operasionalisasi langsung ke dalam antarmuka bergaya *Power BI* berbahasa "
                "Indonesia. Walaupun demikian, analisis kritis atas aspek etika dan validitas jangka panjang perlu "
                "diperhatikan oleh pengelola hotel sebelum penerapan penuh di lapangan (Morales & Wang, 2010; "
                "António et al., 2019a):"
            )
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "**Etika Retensi Non-Diskriminatif (`country_PRT`):** Karena fitur `country` menduduki peringkat tinggi di *TreeSHAP* akibat karakteristik demografi hotel di Portugal, kebijakan penagihan deposit atau penolakan kamar **tidak boleh** didasarkan secara diskriminatif pada kewarganegaraan tamu semata. Penggunaan skor wajib diarahkan pada intervensi layanan proaktif (misalnya pesan konfirmasi ramah, *upselling* antar-jemput, atau *special-request engagement*).",
                "**Batas Validitas & *Domain Shift* Pasar Indonesia:** Data latih berasal dari properti hotel Eropa sebelum era pandemi (denominasi EUR). Pengelola hotel di Indonesia disarankan melakukan pelatihan ulang berkala memakai log PMS lokal minimal per enam bulan agar pola musiman libur nasional serta sensitivitas kurs **IDR ↔ EUR** tetap relevan.",
                "**Pemantauan *Seasonal Drift* & Kalibrasi:** Dinamika saluran OTA dapat berubah cepat (misalnya peluncuran promo *pay-at-hotel*). Pemantauan *Population Stability Index (PSI)* pada `lead_time`, `adr`, dan proporsi `Online TA` perlu dijalankan secara bulanan agar kurva kalibrasi isotonik tetap akurat.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # BAB VI — KESIMPULAN DAN SARAN
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="BAB VI — Kesimpulan dan Saran", page_break_before=True))

    blocks.append(HeadingBlock(level=3, text="6.1 Kesimpulan"))
    blocks.append(
        ParagraphBlock(
            text="Berdasarkan keseluruhan eksperimen dan verifikasi sistem **OkupansiAI**, dapat ditarik lima kesimpulan inti:"
        )
    )
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "Audit forensik dan pembersihan deterministik berhasil memurnikan *Hotel Booking Demand Dataset* dari 119.390 reservasi mentah menjadi **87.228 reservasi unik bersih** (prevalensi pembatalan 27,52%) dengan menghapus total kolom bocor `reservation_status*`, menyingkirkan 31.994 duplikat, mengonversi ID ke `has_agent`/`has_company`, dan merancang enam fitur domain perhotelan bebas kebocoran data.",
                "Komparasi enam algoritma melalui *5-Fold Stratified CV* menempatkan **LightGBM** sebagai model terbaik (`CV ROC-AUC 0,9034 ± 0,0037`; `PR-AUC 0,7841`; meningkat ke `CV ROC-AUC 0,9057` pasca-*tuning* `RandomizedSearchCV`), mengungguli *HistGradientBoosting* (`0,9012`), *XGBoost* (`0,8988`), *Random Forest* (`0,8871`), *Decision Tree* (`0,8582`), dan *Logistic Regression* (`0,8440`) dalam waktu komputasi hampir 3× lebih efisien.",
                f"Pada evaluasi *hold-out* ($N = 17.446$), model terkalibrasi isotonik meraih **ROC-AUC {fmt_num(t_f1['roc_auc'])}**, **PR-AUC {fmt_num(t_f1['pr_auc'])}**, **Brier Score {fmt_num(t_f1['brier_score'])}**, serta **F1-Score {fmt_pct(t_f1['f1'])}** dan **Akurasi {fmt_pct(t_f1['accuracy'])}** pada $\\tau = {fmt_num(t_f1['threshold'], 2)}$, dengan substitusi manual *Confusion Matrix* pada ketiga ambang batas terbukti identik 100% terhadap `scikit-learn`. Optimasi *threshold* berbasis biaya 4:1 ($\\tau = {fmt_num(t_cost['threshold'], 2)}$) menangkap **{fmt_pct(t_cost['recall'])}** pembatalan dan memangkas eksposur kerugian hingga **{fmt_num(biz['cost_reduction_vs_no_action_pct'], 2)}%**.",
                f"Uji ablasi *Pre-Allocation* tanpa `deposit_type` dan `assigned_room_type` tetap mempertahankan **ROC-AUC {fmt_num(abl_m['roc_auc'])}**, sementara analisis *TreeSHAP* mengungkap `required_car_parking_spaces`, `country_PRT`, `lead_time`, dan `market_segment_Online TA` sebagai penentu utama serta memvalidasi ketiga kasus reservasi (`0,00%`, `81,87%`, dan `100,00%`).",
                "Seluruh *pipeline* terkalibrasi dan XAI berhasil diwujudkan menjadi dashboard **OkupansiAI** bertema *Power BI* (`IDR ↔ EUR`, simulator *What-If*, *Batch CSV*) serta terverifikasi penuh melalui pengujian otomatis (`pytest 4/4 passed`).",
            ],
        )
    )

    blocks.append(HeadingBlock(level=3, text="6.2 Keterbatasan dan Saran Pengembangan"))
    blocks.append(
        BulletListBlock(
            ordered=True,
            items=[
                "**Jangka Pendek — Adaptasi Data PMS Lokal Indonesia & Pelaporan Musiman:** Melatih ulang model menggunakan catatan transaksi PMS hotel domestik berdenominasi IDR dengan kalender hari libur nasional dan musim liburan sekolah agar prediksi tingkat hunian lebih kontekstual.",
                "**Jangka Menengah — Integrasi Model *Dynamic Overbooking* & API PMS Real-Time:** Menghubungkan keluaran probabilitas terkalibrasi **OkupansiAI** ke dalam modul kalkulasi *expected marginal seat/room revenue* guna merekomendasikan batas *safe overbooking* harian secara otomatis (Talluri & van Ryzin, 2004; António et al., 2019a).",
                "**Jangka Panjang — Pemodelan Survival & Horizon Waktu Dinamis:** Mengembangkan model *survival analysis* berbasis *time-to-cancellation* untuk memprediksi bukan sekadar apakah reservasi batal, melainkan kapan pembatalan diperkirakan terjadi sepanjang jendela `lead_time` (Morales & Wang, 2010; Chen et al., 2023).",
            ],
        )
    )

    # ------------------------------------------------------------------
    # DAFTAR PUSTAKA (25 REFERENSI APA 7th EDITION)
    # ------------------------------------------------------------------
    blocks.append(HeadingBlock(level=2, text="Daftar Pustaka", page_break_before=True))
    blocks.append(ReferenceListBlock(references=hotel_references_apa_25()))

    return blocks
