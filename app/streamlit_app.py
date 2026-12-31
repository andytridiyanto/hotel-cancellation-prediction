"""OkupansiAI — Enterprise Hospitality Cancellation & Revenue Protection Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    AUTHOR_INFO,
    CUSTOMER_TYPE_LABELS,
    DEFAULT_EUR_TO_IDR,
    DEPOSIT_TYPE_LABELS,
    DISTRIBUTION_CHANNEL_LABELS,
    FIGURES_DIR,
    HOTEL_TYPE_LABELS,
    MARKET_SEGMENT_LABELS,
    MEAL_LABELS,
    METRICS_PATH,
    MODEL_PATH,
    MONTH_MAP,
    PROCESSED_DIR,
    RAW_BOOKING_INPUT_COLS,
)
from src.data_prep import add_engineered_features, validate_single_input
from src.explainability import (
    classify_booking_risk,
    explain_single_booking,
    generate_retention_recommendations,
    predict_cancellation_probability,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_SVG_PATH = ASSETS_DIR / "okupansiai_logo.svg"
ICON_PNG_PATH = ASSETS_DIR / "okupansiai_icon.png"

st.set_page_config(
    page_title="OkupansiAI | Hospitality Risk Intelligence",
    page_icon=str(ICON_PNG_PATH) if ICON_PNG_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Power BI / Enterprise Analytics Styling (Zero Emojis)
st.markdown(
    """
<style>
header[data-testid="stHeader"] {
    background-color: rgba(243, 245, 248, 0.92);
    backdrop-filter: blur(6px);
}
.block-container {
    padding-top: 3.6rem !important;
    padding-bottom: 2rem;
    max-width: 1440px;
}

section[data-testid="stSidebar"] {
    background-color: #0F172A;
    color: #F8FAFC;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] .stMarkdown {
    color: #E2E8F0 !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background-color: #1E293B;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    font-size: 0.84rem;
    font-weight: 500;
    text-align: left;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #0F4C81;
    border-color: #38BDF8;
    color: #FFFFFF;
}
section[data-testid="stSidebar"] input {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #334155 !important;
}

.exec-header {
    background: linear-gradient(90deg, #0F172A 0%, #0F4C81 100%);
    color: #FFFFFF;
    padding: 1rem 1.35rem;
    border-radius: 8px;
    margin-bottom: 0.9rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12);
}
.exec-title {
    font-size: 1.18rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin: 0;
    color: #FFFFFF;
}
.exec-subtitle {
    font-size: 0.82rem;
    color: #CBD5E1;
    margin: 0.2rem 0 0 0;
}
.exec-badges {
    display: flex;
    gap: 0.45rem;
    flex-wrap: wrap;
}
.exec-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #F8FAFC;
    padding: 0.26rem 0.6rem;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    white-space: nowrap;
}

.kpi-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F4C81;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.75rem;
}
.kpi-card.accent-success { border-top-color: #0D9488; }
.kpi-card.accent-warning { border-top-color: #D97706; }
.kpi-card.accent-danger  { border-top-color: #DC2626; }
.kpi-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.25rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-value {
    font-size: clamp(1.08rem, 1.32vw, 1.38rem);
    font-weight: 700;
    color: #0F172A;
    line-height: 1.25;
    white-space: nowrap;
}
.kpi-sub {
    font-size: 0.75rem;
    color: #475569;
    margin-top: 0.2rem;
}

.section-hdr {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F4C81;
    border-radius: 5px;
    padding: 0.5rem 0.85rem;
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #0F172A;
    margin-bottom: 0.65rem;
    margin-top: 0.2rem;
}

.status-banner {
    padding: 0.85rem 1.1rem;
    border-radius: 6px;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #0F4C81;
    background-color: #FFFFFF;
    margin-bottom: 0.85rem;
}
.status-banner.success { border-left-color: #0D9488; background-color: #F0FDFA; }
.status-banner.warning { border-left-color: #D97706; background-color: #FFFBEB; }
.status-banner.danger  { border-left-color: #DC2626; background-color: #FEF2F2; }
.status-tag {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 0.15rem 0.5rem;
    border-radius: 3px;
    margin-bottom: 0.3rem;
}
.status-tag.success { background-color: #CCFBF1; color: #0F766E; }
.status-tag.warning { background-color: #FEF3C7; color: #B45309; }
.status-tag.danger  { background-color: #FEE2E2; color: #B91C1C; }

.factor-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.42rem 0.6rem;
    border-bottom: 1px solid #F1F5F9;
    font-size: 0.84rem;
}
.factor-up   { color: #B91C1C; font-weight: 600; }
.factor-down { color: #0F766E; font-weight: 600; }

button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding-top: 0.6rem !important;
    padding-bottom: 0.6rem !important;
}

.exec-footer {
    margin-top: 1.75rem;
    padding: 0.85rem 1.1rem;
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F4C81;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.8rem;
    color: #475569;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle() -> Dict[str, Any]:
    if not MODEL_PATH.exists():
        st.error(
            f"Model belum ditemukan di `{MODEL_PATH}`. Jalankan `python -m src.train_pipeline` terlebih dahulu."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics_json() -> Dict[str, Any]:
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_logo_svg() -> str:
    if LOGO_SVG_PATH.exists():
        return LOGO_SVG_PATH.read_text(encoding="utf-8")
    return ""


def format_idr(amount_eur: float, rate: float) -> str:
    idr_val = round(amount_eur * rate)
    return f"Rp {idr_val:,.0f}".replace(",", ".")


def format_idr_compact(amount_eur: float, rate: float) -> str:
    idr_val = amount_eur * rate
    if idr_val >= 1_000_000_000:
        return f"Rp {idr_val / 1_000_000_000:.2f} M".replace(".", ",")
    if idr_val >= 1_000_000:
        return f"Rp {idr_val / 1_000_000:.1f} Jt".replace(".", ",")
    return f"Rp {round(idr_val):,}".replace(",", ".")


def format_currency(amount_eur: float, use_idr: bool, rate: float) -> str:
    if use_idr:
        return f"{format_idr(amount_eur, rate)} (EUR {amount_eur:,.0f})"
    return f"EUR {amount_eur:,.0f} ({format_idr(amount_eur, rate)})"


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "") -> str:
    accent_cls = f"accent-{accent}" if accent else ""
    return (
        f'<div class="kpi-card {accent_cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtitle}</div>'
        f"</div>"
    )


def plot_risk_bullet_gauge(prob: float, threshold: float) -> plt.Figure:
    low_cut = max(0.15, round(threshold * 0.65, 2))
    fig, ax = plt.subplots(figsize=(6.8, 1.55), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.barh([0], [low_cut * 100], height=0.45, color="#CCFBF1", edgecolor="none")
    ax.barh([0], [(threshold - low_cut) * 100], left=[low_cut * 100], height=0.45, color="#FEF3C7", edgecolor="none")
    ax.barh([0], [(1.0 - threshold) * 100], left=[threshold * 100], height=0.45, color="#FEE2E2", edgecolor="none")

    bar_color = "#0D9488" if prob < low_cut else "#D97706" if prob < threshold else "#DC2626"
    ax.barh([0], [prob * 100], height=0.18, color=bar_color, zorder=4)

    ax.axvline(threshold * 100, color="#0F172A", linestyle="--", linewidth=1.6, zorder=5)
    ax.text(
        threshold * 100,
        0.34,
        f"Batas Toleransi ({threshold*100:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color="#0F172A",
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 0.55)
    ax.set_yticks([])
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8, color="#475569")
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    plt.tight_layout(pad=0.3)
    return fig


PRESET_BOOKINGS = {
    "Tamu Langsung (Risiko Rendah)": {
        "hotel": "Resort Hotel",
        "lead_time": 5,
        "arrival_date_month": "May",
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "meal": "BB",
        "market_segment": "Direct",
        "distribution_channel": "Direct",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "adr_eur": 95.0,
        "is_repeated_guest": 1,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 3,
        "booking_changes": 1,
        "total_of_special_requests": 2,
        "required_car_parking_spaces": 1,
        "has_agent": 0,
    },
    "Reservasi OTA (Perbatasan)": {
        "hotel": "Resort Hotel",
        "lead_time": 2,
        "arrival_date_month": "July",
        "stays_in_weekend_nights": 2,
        "stays_in_week_nights": 2,
        "adults": 1,
        "children": 0,
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "adr_eur": 122.0,
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "booking_changes": 0,
        "total_of_special_requests": 0,
        "required_car_parking_spaces": 0,
        "has_agent": 1,
    },
    "Lead-Time Panjang (Risiko Tinggi)": {
        "hotel": "City Hotel",
        "lead_time": 95,
        "arrival_date_month": "August",
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "deposit_type": "No Deposit",
        "customer_type": "Transient",
        "adr_eur": 135.0,
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "booking_changes": 0,
        "total_of_special_requests": 0,
        "required_car_parking_spaces": 0,
        "has_agent": 1,
    },
}


def init_session_defaults() -> None:
    if "booking_state" not in st.session_state:
        st.session_state["booking_state"] = PRESET_BOOKINGS["Reservasi OTA (Perbatasan)"].copy()
    if "preset_rev" not in st.session_state:
        st.session_state["preset_rev"] = 0


def main() -> None:
    init_session_defaults()
    bundle = load_model_bundle()
    metrics = load_metrics_json()
    logo_svg = load_logo_svg()
    default_thr = float(bundle.get("optimal_f1_threshold", 0.45))

    # =========================================================================
    # SIDEBAR FILTER PANE
    # =========================================================================
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:0.65rem; padding-bottom:0.25rem;">
                <div style="width:36px; height:36px; flex-shrink:0;">{logo_svg}</div>
                <div>
                    <div style="font-size:1.1rem; font-weight:700; color:#F8FAFC; line-height:1.15;">OKUPANSIAI</div>
                    <div style="font-size:0.72rem; color:#94A3B8;">Hospitality Risk &amp; Revenue Suite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("**PENGATURAN MATA UANG**")
        currency_choice = st.radio(
            "Satuan Tarif Kamar (ADR)",
            options=["Rupiah (IDR) - Default", "Euro (EUR)"],
            index=0,
            help="Dataset asli menggunakan tarif EUR/malam. Mode Rupiah otomatis mengonversi ke skala model.",
        )
        use_idr = currency_choice.startswith("Rupiah")
        eur_to_idr = float(
            st.number_input(
                "Kurs Referensi (IDR / 1 EUR)",
                min_value=12000,
                max_value=25000,
                value=DEFAULT_EUR_TO_IDR,
                step=250,
            )
        )

        st.divider()
        st.markdown("**SKENARIO SAMPEL CEPAT**")
        for preset_name, preset_vals in PRESET_BOOKINGS.items():
            if st.button(preset_name, use_container_width=True):
                st.session_state["booking_state"] = preset_vals.copy()
                st.session_state["preset_rev"] += 1
                st.rerun()

        st.divider()
        st.markdown("**KEBIJAKAN AMBANG RISIKO**")
        active_threshold = st.slider(
            "Batas Toleransi Risiko Batal",
            min_value=0.15,
            max_value=0.75,
            value=round(default_thr, 2),
            step=0.05,
            help="Reservasi dengan probabilitas pembatalan >= batas ini memerlukan jaminan deposit.",
        )

    # =========================================================================
    # EXECUTIVE HEADER BAR
    # =========================================================================
    bench_auc = metrics.get("test_metrics_optimal_f1", {}).get("roc_auc", 0.90)
    st.markdown(
        f"""
        <div class="exec-header">
            <div style="display:flex; align-items:center; gap:0.9rem;">
                <div style="width:44px; height:44px; flex-shrink:0;">{logo_svg}</div>
                <div>
                    <div class="exec-title">OKUPANSIAI | HOSPITALITY CANCELLATION &amp; REVENUE INTELLIGENCE</div>
                    <div class="exec-subtitle">Sistem Prediksi Pembatalan Reservasi Hotel &amp; Rekomendasi Kebijakan Deposit Berbasis Machine Learning</div>
                </div>
            </div>
            <div class="exec-badges">
                <span class="exec-pill">MATA UANG: {'IDR (KURS ' + f'{int(eur_to_idr):,}'.replace(',', '.') + ')' if use_idr else 'EUR'}</span>
                <span class="exec-pill">AMBANG RISIKO: {active_threshold*100:.0f}%</span>
                <span class="exec-pill">BENCHMARK AUC: {bench_auc:.4f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Simulasi Risiko Reservasi (Individu)",
            "Analitik Portofolio & Batch CSV",
            "Tata Kelola & Performa Model",
        ]
    )

    # =========================================================================
    # TAB 1: INDIVIDUAL RESERVATION RISK SIMULATION
    # =========================================================================
    with tab1:
        b = st.session_state["booking_state"]
        rev = st.session_state["preset_rev"]
        kpi_placeholder = st.container()
        col_form, col_dash = st.columns([0.95, 1.35], gap="large")

        with col_form:
            st.markdown('<div class="section-hdr">Parameter Reservasi &amp; Profil Tamu</div>', unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            hotel_keys = list(HOTEL_TYPE_LABELS.keys())
            hotel = c1.selectbox(
                "Tipe Properti Hotel",
                options=hotel_keys,
                index=hotel_keys.index(b["hotel"]),
                format_func=lambda k: HOTEL_TYPE_LABELS[k],
                key=f"hotel_{rev}",
            )
            month_keys = list(MONTH_MAP.keys())
            arrival_month = c2.selectbox(
                "Bulan Kedatangan",
                options=month_keys,
                index=month_keys.index(b["arrival_date_month"]),
                key=f"month_{rev}",
            )

            c3, c4, c5 = st.columns(3)
            lead_time = c3.number_input(
                "Lead Time (Hari)",
                min_value=0,
                max_value=700,
                value=int(b["lead_time"]),
                key=f"lead_{rev}",
                help="Jarak hari antara pemesanan dan tanggal check-in.",
            )
            stays_wknd = c4.number_input(
                "Malam Akhir Pekan",
                min_value=0,
                max_value=20,
                value=int(b["stays_in_weekend_nights"]),
                key=f"wknd_{rev}",
            )
            stays_wkdy = c5.number_input(
                "Malam Hari Kerja",
                min_value=0,
                max_value=40,
                value=int(b["stays_in_week_nights"]),
                key=f"wkdy_{rev}",
            )

            if use_idr:
                adr_idr_default = round(b["adr_eur"] * eur_to_idr / 50_000) * 50_000
                adr_idr = st.number_input(
                    "Tarif Kamar per Malam / ADR (Rp)",
                    min_value=100_000,
                    max_value=20_000_000,
                    value=int(max(100_000, adr_idr_default)),
                    step=50_000,
                    key=f"adr_idr_{rev}",
                )
                adr_eur = adr_idr / eur_to_idr
                st.caption(f"Setara Skala Model: EUR {adr_eur:,.1f} / malam")
            else:
                adr_eur = float(
                    st.number_input(
                        "Average Daily Rate / ADR (EUR)",
                        min_value=10.0,
                        max_value=950.0,
                        value=float(b["adr_eur"]),
                        step=5.0,
                        key=f"adr_eur_{rev}",
                    )
                )
                st.caption(f"Ekuivalen Rupiah: {format_idr(adr_eur, eur_to_idr)} / malam")

            c6, c7 = st.columns(2)
            seg_keys = list(MARKET_SEGMENT_LABELS.keys())
            market_segment = c6.selectbox(
                "Segmen Pasar",
                options=seg_keys,
                index=seg_keys.index(b["market_segment"]),
                format_func=lambda k: MARKET_SEGMENT_LABELS[k],
                key=f"seg_{rev}",
            )
            dep_keys = list(DEPOSIT_TYPE_LABELS.keys())
            deposit_type = c7.selectbox(
                "Kebijakan Deposit",
                options=dep_keys,
                index=dep_keys.index(b["deposit_type"]),
                format_func=lambda k: DEPOSIT_TYPE_LABELS[k],
                key=f"dep_{rev}",
            )

            c8, c9 = st.columns(2)
            cust_keys = list(CUSTOMER_TYPE_LABELS.keys())
            customer_type = c8.selectbox(
                "Kategori Tamu",
                options=cust_keys,
                index=cust_keys.index(b["customer_type"]),
                format_func=lambda k: CUSTOMER_TYPE_LABELS[k],
                key=f"cust_{rev}",
            )
            meal_keys = list(MEAL_LABELS.keys())
            meal = c9.selectbox(
                "Paket Makan",
                options=meal_keys,
                index=meal_keys.index(b["meal"]),
                format_func=lambda k: MEAL_LABELS[k],
                key=f"meal_{rev}",
            )

            c10, c11, c12 = st.columns(3)
            adults = c10.number_input("Tamu Dewasa", min_value=1, max_value=10, value=int(b["adults"]), key=f"ad_{rev}")
            prev_cancels = c11.number_input(
                "Riwayat Batal",
                min_value=0,
                max_value=20,
                value=int(b["previous_cancellations"]),
                key=f"pc_{rev}",
            )
            special_reqs = c12.number_input(
                "Permintaan Khusus",
                min_value=0,
                max_value=5,
                value=int(b["total_of_special_requests"]),
                key=f"sr_{rev}",
            )

            c13, c14 = st.columns(2)
            repeat_guest = c13.selectbox(
                "Tamu Berulang?",
                options=[0, 1],
                index=int(b["is_repeated_guest"]),
                format_func=lambda x: "Ya (Repeat Guest)" if x == 1 else "Tidak (Tamu Baru)",
                key=f"rep_{rev}",
            )
            parking_spaces = c14.number_input(
                "Kebutuhan Parkir",
                min_value=0,
                max_value=5,
                value=int(b["required_car_parking_spaces"]),
                key=f"pk_{rev}",
            )

        total_nights = max(1, int(stays_wknd + stays_wkdy))
        est_rev_eur = adr_eur * total_nights
        month_num = MONTH_MAP.get(arrival_month, 6)
        payload = {
            "hotel": hotel,
            "lead_time": lead_time,
            "arrival_date_month": arrival_month,
            "arrival_date_week_number": min(52, max(1, month_num * 4)),
            "arrival_date_day_of_month": 15,
            "stays_in_weekend_nights": stays_wknd,
            "stays_in_week_nights": stays_wkdy,
            "adults": adults,
            "children": float(b["children"]),
            "babies": 0,
            "meal": meal,
            "country": "PRT",
            "market_segment": market_segment,
            "distribution_channel": b["distribution_channel"],
            "is_repeated_guest": repeat_guest,
            "previous_cancellations": prev_cancels,
            "previous_bookings_not_canceled": int(b["previous_bookings_not_canceled"]),
            "reserved_room_type": "A",
            "assigned_room_type": "A",
            "booking_changes": int(b["booking_changes"]),
            "deposit_type": deposit_type,
            "days_in_waiting_list": 0,
            "customer_type": customer_type,
            "adr": adr_eur,
            "required_car_parking_spaces": parking_spaces,
            "total_of_special_requests": special_reqs,
            "has_agent": int(b["has_agent"]),
            "has_company": 0,
        }
        df_booking = validate_single_input(payload)
        prob_cancel = float(predict_cancellation_probability(bundle, df_booking)[0])
        tier_info = classify_booking_risk(prob_cancel, active_threshold)
        accent = tier_info["badge_color"]
        rev_at_risk_eur = est_rev_eur * prob_cancel

        with kpi_placeholder:
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                render_kpi_card(
                    "Risiko Pembatalan",
                    f"{prob_cancel * 100:.1f}%",
                    f"Batas Toleransi: {active_threshold * 100:.0f}%",
                    accent=accent,
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                render_kpi_card(
                    "Nilai Total Reservasi",
                    format_idr_compact(est_rev_eur, eur_to_idr) if use_idr else f"EUR {est_rev_eur:,.0f}",
                    f"{total_nights} malam ({format_idr(adr_eur, eur_to_idr)}/mlm)" if use_idr else f"{total_nights} malam (EUR {adr_eur:,.0f}/mlm)",
                    accent="",
                ),
                unsafe_allow_html=True,
            )
            k3.markdown(
                render_kpi_card(
                    "Pendapatan Berisiko",
                    format_idr_compact(rev_at_risk_eur, eur_to_idr) if use_idr else f"EUR {rev_at_risk_eur:,.0f}",
                    "Ekspektasi kerugian (Nilai x Prob.)",
                    accent=accent,
                ),
                unsafe_allow_html=True,
            )
            k4.markdown(
                render_kpi_card(
                    "Status Kebijakan",
                    tier_info["tier"],
                    tier_info["status"],
                    accent=accent,
                ),
                unsafe_allow_html=True,
            )

        with col_dash:
            st.markdown(
                f"""
                <div class="status-banner {accent}">
                    <span class="status-tag {accent}">{tier_info['tier']}</span>
                    <div style="font-size:1.15rem; font-weight:700; color:#0F172A;">
                        Rekomendasi Tindakan: {tier_info['status']}
                    </div>
                    <div style="font-size:0.84rem; color:#334155; margin-top:0.2rem;">
                        {tier_info['summary']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="section-hdr">Posisi Skor Risiko Terhadap Zona Keputusan</div>',
                unsafe_allow_html=True,
            )
            gauge_fig = plot_risk_bullet_gauge(prob_cancel, active_threshold)
            st.pyplot(gauge_fig, use_container_width=True)
            plt.close(gauge_fig)

            st.markdown(
                '<div class="section-hdr">Analisis Faktor Penentu Risiko (Explainable AI)</div>',
                unsafe_allow_html=True,
            )
            explanations = explain_single_booking(bundle, df_booking, top_k=6)
            exp_df = pd.DataFrame(explanations)

            fig, ax = plt.subplots(figsize=(6.8, 2.9), dpi=150)
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            exp_plot = exp_df.sort_values("impact", ascending=True)
            colors = ["#DC2626" if v > 0 else "#0D9488" for v in exp_plot["impact"]]
            bars = ax.barh(exp_plot["label"], exp_plot["impact"], color=colors, height=0.58)
            ax.axvline(0, color="#64748B", linewidth=1.0)
            for bar, val in zip(bars, exp_plot["impact"]):
                offset = 0.02 if val >= 0 else -0.02
                ha = "left" if val >= 0 else "right"
                ax.text(
                    val + offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:+.3f}",
                    va="center",
                    ha=ha,
                    fontsize=8,
                    fontweight="bold",
                    color="#0F172A",
                )
            ax.set_title("Kontribusi Fitur (+) Menaikkan Risiko | (-) Menurunkan Risiko", fontsize=9.5, fontweight="bold", color="#0F172A")
            ax.tick_params(axis="both", labelsize=8, colors="#334155")
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            ax.spines["left"].set_color("#CBD5E1")
            ax.spines["bottom"].set_color("#CBD5E1")
            xlim_pad = max(0.3, float(np.max(np.abs(exp_plot["impact"])) * 1.28))
            ax.set_xlim(-xlim_pad, xlim_pad)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            rows_html = ""
            for item in explanations[:5]:
                cls_dir = "factor-up" if item["impact"] > 0 else "factor-down"
                rows_html += (
                    f'<div class="factor-row">'
                    f'<span><strong>{item["label"]}</strong> (nilai: {item["value"]})</span>'
                    f'<span class="{cls_dir}">{item["direction"]} ({item["impact"]:+.3f})</span>'
                    f"</div>"
                )
            st.markdown(rows_html, unsafe_allow_html=True)

            st.markdown(
                '<div class="section-hdr">Simulator Kebijakan Retensi (What-If Analysis)</div>',
                unsafe_allow_html=True,
            )
            recs = generate_retention_recommendations(bundle, df_booking, active_threshold)
            if prob_cancel < active_threshold:
                st.info(
                    "Reservasi berada di bawah ambang risiko tinggi. Proses konfirmasi standar dapat dijalankan."
                )
            elif recs:
                rec_rows = [
                    {
                        "Skenario Intervensi": r["action"],
                        "Risiko Baru": f"{r['new_prob']*100:.1f}%",
                        "Perubahan Risiko": f"{r['delta_prob']*100:+.1f}%",
                        "Status Target": "MEMENUHI BATAS" if r["meets_threshold"] else "MENURUNKAN RISIKO",
                    }
                    for r in recs
                ]
                st.dataframe(pd.DataFrame(rec_rows), use_container_width=True, hide_index=True)
            else:
                st.warning(
                    "Profil memiliki faktor risiko historis tinggi; terapkan jaminan pembayaran penuh di muka."
                )

    # =========================================================================
    # TAB 2: PORTFOLIO ANALYTICS & BATCH CSV
    # =========================================================================
    with tab2:
        st.markdown('<div class="section-hdr">Penilaian Portofolio Reservasi Massal (Batch CSV)</div>', unsafe_allow_html=True)

        cleaned_csv = PROCESSED_DIR / "hotel_bookings_cleaned.csv"
        c_dl, c_demo = st.columns([1, 1.5])
        if cleaned_csv.exists():
            template_df = pd.read_csv(cleaned_csv).drop(columns=["is_canceled"], errors="ignore").head(5)
        else:
            template_df = pd.DataFrame([payload])
        c_dl.download_button(
            "Unduh Template CSV Reservasi",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="template_reservasi_hotel.csv",
            mime="text/csv",
        )
        use_sample_batch = c_demo.checkbox(
            "Gunakan sampel portofolio (25 reservasi uji bersih)", value=True
        )

        uploaded = st.file_uploader("Unggah file CSV daftar reservasi hotel (skema standar)", type=["csv"])
        df_batch = None
        if uploaded is not None:
            df_batch = pd.read_csv(uploaded)
        elif use_sample_batch and cleaned_csv.exists():
            df_batch = pd.read_csv(cleaned_csv).drop(columns=["is_canceled"], errors="ignore").head(25)

        if df_batch is not None:
            df_ready = add_engineered_features(df_batch)
            probs = predict_cancellation_probability(bundle, df_ready)
            decisions = [classify_booking_risk(float(pr), active_threshold) for pr in probs]

            df_out = df_batch.copy()
            df_out["prob_pembatalan_pct"] = (probs * 100).round(2)
            df_out["tingkat_risiko"] = [d["tier"] for d in decisions]
            df_out["rekomendasi_tindakan"] = [d["status"] for d in decisions]
            df_out["nilai_reservasi_eur"] = df_ready["estimated_revenue"].round(2)
            df_out["pendapatan_berisiko_eur"] = (df_ready["estimated_revenue"] * probs).round(2)

            n_total = len(df_out)
            n_low = int((df_out["tingkat_risiko"] == "RISIKO RENDAH").sum())
            n_med = int((df_out["tingkat_risiko"] == "RISIKO SEDANG").sum())
            n_high = int((df_out["tingkat_risiko"] == "RISIKO TINGGI").sum())
            total_rev_eur = float(df_out["nilai_reservasi_eur"].sum())
            risk_rev_eur = float(df_out["pendapatan_berisiko_eur"].sum())

            b1, b2, b3, b4 = st.columns(4)
            b1.markdown(
                render_kpi_card(
                    "Total Reservasi",
                    f"{n_total}",
                    f"Proyeksi Nilai: {format_idr_compact(total_rev_eur, eur_to_idr) if use_idr else f'EUR {total_rev_eur:,.0f}'}",
                ),
                unsafe_allow_html=True,
            )
            b2.markdown(
                render_kpi_card("Risiko Rendah", f"{n_low}", f"{n_low/max(n_total,1)*100:.1f}% portofolio", accent="success"),
                unsafe_allow_html=True,
            )
            b3.markdown(
                render_kpi_card("Risiko Sedang", f"{n_med}", f"{n_med/max(n_total,1)*100:.1f}% portofolio", accent="warning"),
                unsafe_allow_html=True,
            )
            b4.markdown(
                render_kpi_card(
                    "Risiko Tinggi",
                    f"{n_high}",
                    f"Berisiko: {format_idr_compact(risk_rev_eur, eur_to_idr) if use_idr else f'EUR {risk_rev_eur:,.0f}'}",
                    accent="danger",
                ),
                unsafe_allow_html=True,
            )

            ch1, ch2 = st.columns(2, gap="medium")
            with ch1:
                st.markdown('<div class="section-hdr">Komposisi Tingkat Risiko Portofolio</div>', unsafe_allow_html=True)
                fig_c1, ax_c1 = plt.subplots(figsize=(5.5, 2.8), dpi=150)
                fig_c1.patch.set_facecolor("#FFFFFF")
                ax_c1.set_facecolor("#FFFFFF")
                tier_vals = [n_low, n_med, n_high]
                bars = ax_c1.bar(["Rendah", "Sedang", "Tinggi"], tier_vals, color=["#0D9488", "#D97706", "#DC2626"], width=0.52)
                for bar, v in zip(bars, tier_vals):
                    ax_c1.text(bar.get_x() + bar.get_width() / 2, v + 0.3, str(v), ha="center", fontweight="bold", fontsize=9, color="#0F172A")
                ax_c1.set_ylim(0, max(tier_vals + [1]) * 1.22)
                for sp in ["top", "right"]:
                    ax_c1.spines[sp].set_visible(False)
                ax_c1.spines["left"].set_color("#CBD5E1")
                ax_c1.spines["bottom"].set_color("#CBD5E1")
                plt.tight_layout()
                st.pyplot(fig_c1, use_container_width=True)
                plt.close(fig_c1)

            with ch2:
                st.markdown('<div class="section-hdr">Rata-rata Risiko (%) per Segmen Pasar</div>', unsafe_allow_html=True)
                fig_c2, ax_c2 = plt.subplots(figsize=(5.5, 2.8), dpi=150)
                fig_c2.patch.set_facecolor("#FFFFFF")
                ax_c2.set_facecolor("#FFFFFF")
                seg_avg = df_out.groupby("market_segment")["prob_pembatalan_pct"].mean().sort_values(ascending=True)
                bars2 = ax_c2.barh(seg_avg.index, seg_avg.values, color="#0F4C81", height=0.58)
                for bar, v in zip(bars2, seg_avg.values):
                    ax_c2.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8, fontweight="bold", color="#0F172A")
                ax_c2.set_xlim(0, max(float(seg_avg.max()), 10.0) * 1.2)
                ax_c2.tick_params(axis="both", labelsize=8)
                for sp in ["top", "right"]:
                    ax_c2.spines[sp].set_visible(False)
                ax_c2.spines["left"].set_color("#CBD5E1")
                ax_c2.spines["bottom"].set_color("#CBD5E1")
                plt.tight_layout()
                st.pyplot(fig_c2, use_container_width=True)
                plt.close(fig_c2)

            filter_tier = st.selectbox(
                "Filter Tabel Hasil Berdasarkan Kategori Risiko",
                options=["Semua", "RISIKO RENDAH", "RISIKO SEDANG", "RISIKO TINGGI"],
            )
            df_view = df_out if filter_tier == "Semua" else df_out[df_out["tingkat_risiko"] == filter_tier]
            st.dataframe(df_view, use_container_width=True)
            st.download_button(
                "Ekspor Hasil Penilaian Portofolio (CSV)",
                data=df_out.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_pembatalan_hotel.csv",
                mime="text/csv",
            )

    # =========================================================================
    # TAB 3: MODEL GOVERNANCE & BENCHMARK
    # =========================================================================
    with tab3:
        if metrics:
            sel = metrics.get("selected_model", {})
            test_m = metrics.get("test_metrics_optimal_f1", {})
            biz = metrics.get("business_impact", {})
            abl = metrics.get("ablation_study", {}).get("test_metrics_at_050", {})

            g1, g2, g3, g4 = st.columns(4)
            g1.markdown(
                render_kpi_card("Algoritma Champion", str(sel.get("name", "LightGBM")), f"CV ROC-AUC: {sel.get('best_cv_roc_auc', 0):.4f}"),
                unsafe_allow_html=True,
            )
            g2.markdown(
                render_kpi_card("Performa Diskriminasi Uji", f"AUC {test_m.get('roc_auc', 0):.4f}", f"PR-AUC: {test_m.get('pr_auc', 0):.4f}", accent="success"),
                unsafe_allow_html=True,
            )
            g3.markdown(
                render_kpi_card("Akurasi & F1 Uji", f"{test_m.get('accuracy', 0)*100:.2f}%", f"F1-Score: {test_m.get('f1', 0)*100:.2f}% | Brier: {test_m.get('brier_score', 0):.4f}"),
                unsafe_allow_html=True,
            )
            g4.markdown(
                render_kpi_card("Efisiensi Biaya Risiko", f"-{biz.get('cost_reduction_vs_no_action_pct', 0):.1f}%", f"Ablasi Pre-Allocation AUC: {abl.get('roc_auc', 0):.4f}", accent="success"),
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-hdr">Benchmark 6 Algoritma (5-Fold Stratified Cross-Validation di Kaggle Cloud)</div>', unsafe_allow_html=True)
            cv_table = pd.DataFrame(metrics.get("cv_benchmark", []))
            if not cv_table.empty:
                st.dataframe(cv_table, use_container_width=True, hide_index=True)

            v1, v2 = st.columns(2, gap="medium")
            with v1:
                f3 = FIGURES_DIR / "fig3_cv_model_benchmark.png"
                if f3.exists():
                    st.image(str(f3), caption="Perbandingan 5-Fold CV ROC-AUC dan PR-AUC", use_container_width=True)
                f6 = FIGURES_DIR / "fig6_feature_importance.png"
                if f6.exists():
                    st.image(str(f6), caption="12 Fitur Paling Dominan (Global SHAP)", use_container_width=True)
            with v2:
                f4 = FIGURES_DIR / "fig4_test_diagnostics.png"
                if f4.exists():
                    st.image(str(f4), caption="Kurva ROC, PR, Kalibrasi Isotonik, dan Confusion Matrix", use_container_width=True)
                f7 = FIGURES_DIR / "fig7_shap_beeswarm.png"
                if f7.exists():
                    st.image(str(f7), caption="SHAP Beeswarm Plot", use_container_width=True)

        st.info(
            "Tata Kelola AI (Human-in-the-Loop): OkupansiAI adalah sistem pendukung keputusan (Decision Support System) untuk manajemen pendapatan hotel. Penerapan deposit atau penolakan reservasi harus selaras dengan kebijakan layanan pelanggan dan kontrak saluran OTA."
        )

    st.markdown(
        f"""
        <div class="exec-footer">
            <span><strong>INFORMASI AKADEMIK</strong> &nbsp;|&nbsp; Peneliti: <strong>{AUTHOR_INFO['name']}</strong> &nbsp;|&nbsp; NIM: <strong>{AUTHOR_INFO['nim']}</strong> &nbsp;|&nbsp; Mata Kuliah: {AUTHOR_INFO['course']} &nbsp;|&nbsp; <strong>{AUTHOR_INFO['university']}</strong></span>
            <span>OkupansiAI &mdash; Hospitality Risk &amp; Revenue Prototype</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
