"""Centralized configuration, hospitality domain mappings, and business cost matrix."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "hotel_bookings.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "hotel_cancellation_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

KAGGLE_DATASET_REF = "jessemostipak/hotel-booking-demand"
KAGGLE_NOTEBOOK_REF = "afrizalilzamunadhif/uas-ml-hotel-cancellation-andi"
TARGET_COL = "is_canceled"

# Currency settings for Indonesian hospitality layperson prototype (dataset ADR is in EUR)
DEFAULT_EUR_TO_IDR = 17_000

# Columns explicitly excluded to prevent target leakage or non-generalizing temporal artifacts
LEAKAGE_COLS = ["reservation_status", "reservation_status_date"]
NON_GENERALIZING_COLS = ["arrival_date_year", "agent", "company"]

MONTH_MAP = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

# Raw user-facing booking input schema (free of target leakage)
RAW_BOOKING_INPUT_COLS = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "assigned_room_type",
    "booking_changes",
    "deposit_type",
    "days_in_waiting_list",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "has_agent",
    "has_company",
]

NUMERIC_FEATURE_COLS = [
    "lead_time",
    "arrival_month_num",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "has_agent",
    "has_company",
    "total_nights",
    "total_guests",
    "estimated_revenue",
    "prior_cancel_ratio",
    "weekend_ratio",
    "is_room_reassigned",
]

CATEGORICAL_FEATURE_COLS = [
    "hotel",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "customer_type",
]

# Pre-allocation ablation feature set (excludes deposit_type & assigned_room_type)
PRE_ALLOC_NUMERIC_COLS = [c for c in NUMERIC_FEATURE_COLS if c != "is_room_reassigned"]
PRE_ALLOC_CATEGORICAL_COLS = [
    c for c in CATEGORICAL_FEATURE_COLS if c not in {"deposit_type", "assigned_room_type"}
]

# Business Cost Matrix assumptions:
# - False Negative (failing to catch a cancellation -> unsold room-night spoilage): 4.0 units
# - False Positive (unnecessary retention action / confirmation call): 1.0 unit
COST_FALSE_NEGATIVE = 4.0
COST_FALSE_POSITIVE = 1.0

# Plain-language Indonesian labels for layperson hospitality staff
HOTEL_TYPE_LABELS = {
    "City Hotel": "Hotel Kota / Bisnis (City Hotel)",
    "Resort Hotel": "Hotel Resor / Wisata (Resort Hotel)",
}

DEPOSIT_TYPE_LABELS = {
    "No Deposit": "Tanpa Deposit (No Deposit)",
    "Non Refund": "Deposit Tidak Dapat Dikembalikan (Non Refund)",
    "Refundable": "Deposit Dapat Dikembalikan (Refundable)",
}

MARKET_SEGMENT_LABELS = {
    "Online TA": "Agen Perjalanan Online / OTA (Online TA)",
    "Offline TA/TO": "Agen Perjalanan Offline / Tour Operator",
    "Groups": "Rombongan / Grup (Groups)",
    "Direct": "Pemesanan Langsung (Direct)",
    "Corporate": "Korporasi / Perusahaan (Corporate)",
    "Complementary": "Komplimen / Gratis (Complementary)",
    "Aviation": "Maskapai / Kru Penerbangan (Aviation)",
}

DISTRIBUTION_CHANNEL_LABELS = {
    "TA/TO": "Agen Perjalanan / Tour Operator (TA/TO)",
    "Direct": "Langsung ke Hotel (Direct)",
    "Corporate": "Saluran Korporasi (Corporate)",
    "GDS": "Sistem Distribusi Global (GDS)",
}

MEAL_LABELS = {
    "BB": "Bed & Breakfast (Termasuk Sarapan)",
    "HB": "Half Board (Sarapan + 1x Makan)",
    "FB": "Full Board (Makan Penuh 3x)",
    "SC": "Self Catering / Tanpa Makan (Room Only)",
    "Undefined": "Paket Lainnya / Tidak Ditentukan",
}

CUSTOMER_TYPE_LABELS = {
    "Transient": "Tamu Individu Reguler (Transient)",
    "Transient-Party": "Tamu Individu Terkait Rombongan (Transient-Party)",
    "Contract": "Tamu Kontrak Jangka Panjang (Contract)",
    "Group": "Tamu Grup Resmi (Group)",
}

FEATURE_FRIENDLY_NAMES = {
    "hotel": "Tipe Hotel",
    "lead_time": "Jarak Hari Pemesanan (Lead Time)",
    "arrival_month_num": "Bulan Kedatangan",
    "arrival_date_week_number": "Minggu Kedatangan",
    "arrival_date_day_of_month": "Tanggal Kedatangan",
    "stays_in_weekend_nights": "Malam Akhir Pekan",
    "stays_in_week_nights": "Malam Hari Kerja",
    "adults": "Jumlah Tamu Dewasa",
    "children": "Jumlah Anak-anak",
    "babies": "Jumlah Bayi",
    "meal": "Paket Makan (Meal)",
    "country": "Negara Asal Tamu",
    "market_segment": "Segmen Pasar Pemesanan",
    "distribution_channel": "Saluran Distribusi",
    "is_repeated_guest": "Status Tamu Berulang (Repeat Guest)",
    "previous_cancellations": "Riwayat Pembatalan Sebelumnya",
    "previous_bookings_not_canceled": "Riwayat Menginap Sukses Sebelumnya",
    "reserved_room_type": "Tipe Kamar Dipesan",
    "assigned_room_type": "Tipe Kamar Diberikan",
    "booking_changes": "Frekuensi Perubahan Reservasi",
    "deposit_type": "Jenis Kebijakan Deposit",
    "days_in_waiting_list": "Lama Antrean (Waiting List)",
    "customer_type": "Kategori Tamu",
    "adr": "Tarif Kamar Harian (ADR)",
    "required_car_parking_spaces": "Permintaan Parkir Mobil",
    "total_of_special_requests": "Jumlah Permintaan Khusus",
    "has_agent": "Melalui Agen Perjalanan",
    "has_company": "Terafiliasi Perusahaan",
    "total_nights": "Total Lama Menginap (Malam)",
    "total_guests": "Total Jumlah Tamu",
    "estimated_revenue": "Estimasi Total Nilai Reservasi",
    "prior_cancel_ratio": "Rasio Pembatalan Historis Tamu",
    "weekend_ratio": "Proporsi Menginap Akhir Pekan",
    "is_room_reassigned": "Perubahan Tipe Kamar dari Pesanan Awal",
}

AUTHOR_INFO = {
    "name": "Andi Tridiyanto",
    "nim": "221240001331",
    "course": "Machine Learning",
    "university": "UNISNU Jepara",
}
