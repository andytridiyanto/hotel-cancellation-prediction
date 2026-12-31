"""Model pipelines, 5-fold CV benchmarking, isotonic calibration, and threshold optimization."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    CV_FOLDS,
    RANDOM_STATE,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except ImportError:
    LGBMClassifier = None
    HAS_LIGHTGBM = False

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    HAS_XGBOOST = False


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build leak-free ColumnTransformer handling high-cardinality country safely."""
    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", RobustScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=15,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_candidate_models(scale_pos_weight: float = 2.0) -> Dict[str, Tuple[Any, bool]]:
    """Return 6 candidate classification models across classical, bagging, and boosting families."""
    candidates: Dict[str, Tuple[Any, bool]] = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=1.0,
                random_state=RANDOM_STATE,
            ),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=30,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.06,
                max_leaf_nodes=63,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
    }

    if HAS_XGBOOST:
        candidates["XGBoost"] = (
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.06,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            False,
        )

    if HAS_LIGHTGBM:
        candidates["LightGBM"] = (
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.06,
                num_leaves=63,
                subsample=0.85,
                colsample_bytree=0.85,
                class_weight="balanced",
                n_jobs=1,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
            False,
        )

    return candidates


def run_cv_benchmark(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_cols: List[str],
    categorical_cols: List[str],
    cv_folds: int = CV_FOLDS,
) -> pd.DataFrame:
    """Run 5-Fold Stratified CV benchmark across candidate models."""
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "brier": "neg_brier_score",
    }

    rows = []
    for name, (estimator, scale_num) in get_candidate_models(scale_pos_weight).items():
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, scale_num)),
                ("clf", estimator),
            ]
        )
        t0 = time.perf_counter()
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "Model": name,
                "CV_ROC_AUC": float(np.mean(res["test_roc_auc"])),
                "CV_ROC_AUC_STD": float(np.std(res["test_roc_auc"])),
                "CV_PR_AUC": float(np.mean(res["test_pr_auc"])),
                "CV_PR_AUC_STD": float(np.std(res["test_pr_auc"])),
                "CV_F1": float(np.mean(res["test_f1"])),
                "CV_Precision": float(np.mean(res["test_precision"])),
                "CV_Recall": float(np.mean(res["test_recall"])),
                "CV_Brier": float(-np.mean(res["test_brier"])),
                "Fit_Time_Sec": round(elapsed, 2),
            }
        )

    return pd.DataFrame(rows).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)


def tune_and_calibrate_hgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> Dict[str, Any]:
    """Tune HistGradientBoostingClassifier and calibrate probabilities via Isotonic Calibration."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, False)),
            ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
    param_dist = {
        "clf__max_iter": [300, 450, 600],
        "clf__learning_rate": [0.04, 0.06, 0.08],
        "clf__max_leaf_nodes": [31, 63, 95],
        "clf__min_samples_leaf": [20, 35, 50],
        "clf__l2_regularization": [0.0, 0.1, 0.5],
    }
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_uncal = search.best_estimator_
    calibrated = CalibratedClassifierCV(estimator=best_uncal, method="isotonic", cv=3)
    calibrated.fit(X_train, y_train)
    return {
        "model_name": "HistGradientBoosting",
        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "best_cv_roc_auc": float(search.best_score_),
        "uncalibrated_pipeline": best_uncal,
        "calibrated_model": calibrated,
    }


def optimize_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = COST_FALSE_NEGATIVE,
    fp_cost: float = COST_FALSE_POSITIVE,
) -> Dict[str, Any]:
    """Find optimal F1 and cost-sensitive expected loss thresholds."""
    thresholds = np.linspace(0.10, 0.85, 76)
    records = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        expected_cost = float(fn * fn_cost + fp * fp_cost)
        records.append(
            {
                "threshold": round(float(thr), 3),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "expected_cost": expected_cost,
                "fn": int(fn),
                "fp": int(fp),
                "tp": int(tp),
                "tn": int(tn),
            }
        )

    df_thr = pd.DataFrame(records)
    best_f1_row = df_thr.loc[df_thr["f1"].idxmax()].to_dict()
    best_cost_row = df_thr.loc[df_thr["expected_cost"].idxmin()].to_dict()
    naive_no_action_cost = float((y_true == 1).sum() * fn_cost)
    naive_flag_all_cost = float((y_true == 0).sum() * fp_cost)

    return {
        "best_f1_threshold": best_f1_row,
        "best_cost_threshold": best_cost_row,
        "naive_no_action_cost": naive_no_action_cost,
        "naive_flag_all_cost": naive_flag_all_cost,
        "threshold_curve": records,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute binary classification and calibration evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
