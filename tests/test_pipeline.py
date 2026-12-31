"""Automated unit & integration tests for OkupansiAI pipeline."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LEAKAGE_COLS, MODEL_PATH
from src.data_prep import (
    audit_raw_data,
    clean_raw_data,
    load_raw_data,
    prepare_train_test,
    validate_single_input,
)
from src.explainability import (
    classify_booking_risk,
    explain_single_booking,
    generate_retention_recommendations,
    predict_cancellation_probability,
)


def test_zero_emojis_in_app_and_src() -> None:
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for p in list((PROJECT_ROOT / "app").rglob("*.py")) + list((PROJECT_ROOT / "src").rglob("*.py")):
        txt = p.read_text(encoding="utf-8")
        assert not emoji_re.findall(txt), f"Emoji found in {p}"


def test_raw_audit_leakage_removal_and_cleaning() -> None:
    df_raw = load_raw_data()
    audit = audit_raw_data(df_raw)
    assert audit["n_rows_raw"] > 100_000
    assert audit["n_duplicates"] > 10_000
    assert set(LEAKAGE_COLS).issubset(set(audit["leakage_cols_detected"]))

    df_clean, stats = clean_raw_data(df_raw)
    for col in LEAKAGE_COLS:
        assert col not in df_clean.columns
    assert "arrival_date_year" not in df_clean.columns
    assert (df_clean["adults"].fillna(0) + df_clean["children"].fillna(0) + df_clean["babies"].fillna(0) > 0).all()
    assert (df_clean["adr"] >= 0).all()
    assert (df_clean["adr"] <= 1000).all()
    assert stats["rows_clean"] < stats["rows_initial"]


def test_stratified_split_and_feature_engineering() -> None:
    df_clean, _ = clean_raw_data(load_raw_data())
    X_train, X_test, y_train, y_test = prepare_train_test(df_clean)
    assert len(X_train) + len(X_test) == len(df_clean)
    assert abs(y_train.mean() - y_test.mean()) < 0.005
    for col in ["total_nights", "total_guests", "estimated_revenue", "prior_cancel_ratio", "weekend_ratio"]:
        assert col in X_train.columns
        assert col in X_test.columns


def test_serving_model_inference_and_explainability() -> None:
    assert MODEL_PATH.exists(), "Serving model must exist before running inference tests."
    bundle = joblib.load(MODEL_PATH)

    low_booking = {
        "hotel": "Resort Hotel",
        "lead_time": 4,
        "arrival_date_month": "May",
        "arrival_date_week_number": 20,
        "arrival_date_day_of_month": 12,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0.0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Direct",
        "distribution_channel": "Direct",
        "is_repeated_guest": 1,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 4,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 1,
        "deposit_type": "No Deposit",
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 90.0,
        "required_car_parking_spaces": 1,
        "total_of_special_requests": 2,
        "has_agent": 0,
        "has_company": 0,
    }
    high_booking = {
        "hotel": "City Hotel",
        "lead_time": 250,
        "arrival_date_month": "July",
        "arrival_date_week_number": 29,
        "arrival_date_day_of_month": 20,
        "stays_in_weekend_nights": 2,
        "stays_in_week_nights": 3,
        "adults": 2,
        "children": 0.0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Groups",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 3,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "Non Refund",
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 120.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 0,
        "has_agent": 1,
        "has_company": 0,
    }

    df_low = validate_single_input(low_booking)
    df_high = validate_single_input(high_booking)
    p_low = float(predict_cancellation_probability(bundle, df_low)[0])
    p_high = float(predict_cancellation_probability(bundle, df_high)[0])

    assert 0.0 <= p_low <= 1.0
    assert 0.0 <= p_high <= 1.0
    assert p_low < p_high

    t_low = classify_booking_risk(p_low, bundle["optimal_f1_threshold"])
    t_high = classify_booking_risk(p_high, bundle["optimal_f1_threshold"])
    assert t_low["tier"] == "RISIKO RENDAH"
    assert t_high["tier"] == "RISIKO TINGGI"

    exps = explain_single_booking(bundle, df_high, top_k=5)
    assert len(exps) == 5
    recs = generate_retention_recommendations(bundle, df_high, bundle["optimal_f1_threshold"])
    assert isinstance(recs, list)
