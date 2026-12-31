"""Raw dataset acquisition, leakage auditing, cleaning, and hospitality feature engineering."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    KAGGLE_DATASET_REF,
    LEAKAGE_COLS,
    MONTH_MAP,
    NON_GENERALIZING_COLS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def ensure_raw_dataset(target_path: Path = RAW_DATA_PATH) -> Path:
    """Download hotel_bookings.csv via kagglehub if not already present locally."""
    target_path = Path(target_path)
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    import kagglehub

    downloaded_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_REF))
    csv_candidates = list(downloaded_dir.rglob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(
            f"Tidak ditemukan file CSV pada unduhan dataset {KAGGLE_DATASET_REF} di {downloaded_dir}"
        )
    shutil.copy2(csv_candidates[0], target_path)
    return target_path


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw hotel booking demand CSV."""
    resolved = ensure_raw_dataset(path)
    return pd.read_csv(resolved)


def audit_raw_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Audit raw booking dataset quality, missing values, anomalies, and target leakage columns."""
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    missing_pct = {
        col: round(float(cnt / len(df) * 100), 2)
        for col, cnt in missing_counts.items()
    }

    zero_guest_rows = int(
        ((df["adults"].fillna(0) + df["children"].fillna(0) + df["babies"].fillna(0)) <= 0).sum()
    )
    negative_adr_rows = int((df["adr"] < 0).sum())
    extreme_adr_rows = int((df["adr"] > 1000).sum())
    target_dist = {int(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()}

    return {
        "n_rows_raw": int(df.shape[0]),
        "n_cols_raw": int(df.shape[1]),
        "n_duplicates": int(df.duplicated().sum()),
        "missing_counts": missing_counts,
        "missing_pct": missing_pct,
        "zero_guest_rows": zero_guest_rows,
        "negative_adr_rows": negative_adr_rows,
        "extreme_adr_gt_1000_rows": extreme_adr_rows,
        "leakage_cols_detected": [c for c in LEAKAGE_COLS if c in df.columns],
        "target_distribution": target_dist,
        "cancel_rate_pct": round(float(df[TARGET_COL].mean() * 100), 2),
    }


def clean_raw_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean raw hotel booking data deterministically and remove target leakage columns.

    Steps:
    1. Derive `has_agent` and `has_company` indicators before dropping sparse/ID columns.
    2. Drop `reservation_status` and `reservation_status_date` (post-outcome target leakage)
       plus `arrival_date_year` (non-generalizing calendar year).
    3. Drop exact duplicate records after removing leaky/ID fields? Wait: remove exact raw
       duplicates first so duplicated booking rows do not leak across train/test splits.
    4. Remove impossible 0-guest bookings and invalid ADR records (`adr < 0` or `adr > 1000`).
    """
    cleaned = df.copy()
    stats: Dict[str, int] = {"rows_initial": int(len(cleaned))}

    # 1. Remove exact duplicates in raw records
    before_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    stats["duplicates_removed"] = int(before_dup - len(cleaned))

    # 2. Extract binary channel indicators before dropping raw agent/company IDs
    cleaned["has_agent"] = cleaned["agent"].notna().astype(int) if "agent" in cleaned else 0
    cleaned["has_company"] = cleaned["company"].notna().astype(int) if "company" in cleaned else 0

    # 3. Drop leakage and non-generalizing columns
    cols_to_drop = [c for c in LEAKAGE_COLS + NON_GENERALIZING_COLS if c in cleaned.columns]
    cleaned = cleaned.drop(columns=cols_to_drop)

    # 4. Remove impossible 0-guest rows
    total_g = cleaned["adults"].fillna(0) + cleaned["children"].fillna(0) + cleaned["babies"].fillna(0)
    valid_guests = total_g > 0
    stats["zero_guest_removed"] = int((~valid_guests).sum())
    cleaned = cleaned.loc[valid_guests].reset_index(drop=True)

    # 5. Remove negative or extreme ADR outliers
    valid_adr = (cleaned["adr"] >= 0.0) & (cleaned["adr"] <= 1000.0)
    stats["invalid_adr_removed"] = int((~valid_adr).sum())
    cleaned = cleaned.loc[valid_adr].reset_index(drop=True)

    # Normalize Undefined meal/market_segment text cleanly
    if "meal" in cleaned.columns:
        cleaned["meal"] = cleaned["meal"].replace("Undefined", "SC")

    stats["rows_clean"] = int(len(cleaned))
    return cleaned, stats


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic row-level hospitality features (zero dataset-wide leakage)."""
    out = df.copy()

    if "arrival_date_month" in out.columns:
        out["arrival_month_num"] = (
            out["arrival_date_month"].map(MONTH_MAP).fillna(6).astype(int)
        )
    elif "arrival_month_num" not in out.columns:
        out["arrival_month_num"] = 6

    wknd = pd.to_numeric(out["stays_in_weekend_nights"], errors="coerce").fillna(0.0)
    wkdy = pd.to_numeric(out["stays_in_week_nights"], errors="coerce").fillna(0.0)
    out["total_nights"] = wknd + wkdy

    adults = pd.to_numeric(out["adults"], errors="coerce").fillna(1.0)
    children = pd.to_numeric(out["children"], errors="coerce").fillna(0.0)
    babies = pd.to_numeric(out["babies"], errors="coerce").fillna(0.0)
    out["total_guests"] = adults + children + babies

    adr = pd.to_numeric(out["adr"], errors="coerce").fillna(0.0)
    out["estimated_revenue"] = adr * out["total_nights"]

    prev_c = pd.to_numeric(out["previous_cancellations"], errors="coerce").fillna(0.0)
    prev_ok = pd.to_numeric(out["previous_bookings_not_canceled"], errors="coerce").fillna(0.0)
    out["prior_cancel_ratio"] = prev_c / np.maximum(prev_c + prev_ok, 1.0)

    out["weekend_ratio"] = wknd / np.maximum(out["total_nights"], 1.0)

    if {"reserved_room_type", "assigned_room_type"}.issubset(out.columns):
        out["is_room_reassigned"] = (
            out["reserved_room_type"].astype(str) != out["assigned_room_type"].astype(str)
        ).astype(int)
    else:
        out["is_room_reassigned"] = 0

    if "has_agent" not in out.columns:
        out["has_agent"] = 0
    if "has_company" not in out.columns:
        out["has_company"] = 0

    return out


def prepare_train_test(
    df_clean: pd.DataFrame,
    include_engineered: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified 80:20 train-test split."""
    df_feat = add_engineered_features(df_clean) if include_engineered else df_clean.copy()
    feature_cols = [c for c in df_feat.columns if c != TARGET_COL]
    X = df_feat[feature_cols].copy()
    y = df_feat[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def validate_single_input(payload: Dict[str, Any]) -> pd.DataFrame:
    """Validate and enrich a single booking dictionary for model inference."""
    df_row = pd.DataFrame([payload])
    return add_engineered_features(df_row)
