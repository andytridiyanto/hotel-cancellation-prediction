"""Local serving-model synchronization script paired with Kaggle Notebook metrics."""

from __future__ import annotations

import json
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.config import (
    CATEGORICAL_FEATURE_COLS,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURE_COLS,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_BOOKING_INPUT_COLS,
)
from src.data_prep import clean_raw_data, load_raw_data, prepare_train_test
from src.modeling import (
    build_preprocessor,
    compute_classification_metrics,
    optimize_decision_threshold,
)


def _build_reference_profile(df_clean: pd.DataFrame) -> Dict[str, Any]:
    ref_profile: Dict[str, Any] = {}
    for col in RAW_BOOKING_INPUT_COLS:
        if col not in df_clean.columns:
            continue
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            ref_profile[col] = float(df_clean[col].median())
        else:
            ref_profile[col] = str(df_clean[col].mode().iloc[0])
    return ref_profile


def sync_local_serving_model() -> Dict[str, Any]:
    """
    Train crash-proof local serving bundle (`hotel_cancellation_pipeline.joblib`)
    using HistGradientBoostingClassifier + Isotonic Calibration, matching Kaggle
    preprocessing and preserving Kaggle benchmark metrics in `model_metrics.json`.
    """
    df_raw = load_raw_data()
    df_clean, _ = clean_raw_data(df_raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DIR / "hotel_bookings_cleaned.csv", index=False)

    X_train, X_test, y_train, y_test = prepare_train_test(df_clean, include_engineered=True)

    hgb_params = {
        "max_iter": 450,
        "learning_rate": 0.06,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 25,
        "l2_regularization": 0.1,
    }
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            kaggle_metrics = json.load(f)
    else:
        kaggle_metrics = {}

    uncal_pipe = Pipeline(
        [
            (
                "preprocessor",
                build_preprocessor(NUMERIC_FEATURE_COLS, CATEGORICAL_FEATURE_COLS, False),
            ),
            ("clf", HistGradientBoostingClassifier(**hgb_params, random_state=RANDOM_STATE)),
        ]
    )
    uncal_pipe.fit(X_train, y_train)
    cal_model = CalibratedClassifierCV(estimator=uncal_pipe, method="isotonic", cv=3)
    cal_model.fit(X_train, y_train)

    y_prob_local = cal_model.predict_proba(X_test)[:, 1]
    thr_info = optimize_decision_threshold(
        y_test.to_numpy(),
        y_prob_local,
        fn_cost=COST_FALSE_NEGATIVE,
        fp_cost=COST_FALSE_POSITIVE,
    )
    opt_f1_thr = float(thr_info["best_f1_threshold"]["threshold"])
    opt_cost_thr = float(thr_info["best_cost_threshold"]["threshold"])
    local_eval = compute_classification_metrics(y_test.to_numpy(), y_prob_local, opt_f1_thr)

    bundle = {
        "model_name": "HistGradientBoosting (Local Serving) / Kaggle Champion",
        "serving_estimator": "HistGradientBoostingClassifier",
        "calibrated_model": cal_model,
        "uncalibrated_pipeline": uncal_pipe,
        "optimal_f1_threshold": opt_f1_thr,
        "optimal_cost_threshold": opt_cost_thr,
        "reference_profile": _build_reference_profile(df_clean),
        "feature_columns": list(X_train.columns),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    if kaggle_metrics:
        kaggle_metrics["local_serving_runtime"] = {
            "estimator": "HistGradientBoostingClassifier (scikit-learn)",
            "test_metrics_optimal_f1": local_eval,
        }
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(kaggle_metrics, f, indent=2, ensure_ascii=False)

    return {
        "mode": "synced_with_kaggle_metrics" if kaggle_metrics else "local_only",
        "local_serving_metrics": local_eval,
    }


if __name__ == "__main__":
    res = sync_local_serving_model()
    print(json.dumps(res, indent=2))
