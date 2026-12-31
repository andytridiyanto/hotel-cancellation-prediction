"""Explainable AI helpers for hospitality staff: SHAP factors and retention What-If simulator."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import FEATURE_FRIENDLY_NAMES, RAW_BOOKING_INPUT_COLS
from src.data_prep import add_engineered_features

try:
    import shap

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False


def _extract_parent_feature(encoded_name: str, all_cols: List[str]) -> str:
    """Map one-hot encoded column back to its parent feature name."""
    for col in sorted(all_cols, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(f"{col}_"):
            return col
    return encoded_name


def predict_cancellation_probability(bundle: Dict[str, Any], df_input: pd.DataFrame) -> np.ndarray:
    """Predict calibrated cancellation probability for one or more booking rows."""
    df_feat = add_engineered_features(df_input)
    model = bundle["calibrated_model"]
    return model.predict_proba(df_feat)[:, 1]


def classify_booking_risk(prob: float, decision_threshold: float) -> Dict[str, str]:
    """Map cancellation probability to a 3-tier hospitality underwriting decision."""
    low_cutoff = max(0.15, round(decision_threshold * 0.65, 2))
    if prob < low_cutoff:
        return {
            "tier": "RISIKO RENDAH",
            "status": "Konfirmasi Standar",
            "badge_color": "success",
            "summary": "Reservasi memiliki profil stabil dengan peluang check-in tinggi.",
        }
    if prob < decision_threshold:
        return {
            "tier": "RISIKO SEDANG",
            "status": "Konfirmasi Ulang / DP Ringan",
            "badge_color": "warning",
            "summary": "Diperlukan pesan konfirmasi H-3 atau uang muka ringan untuk mengunci reservasi.",
        }
    return {
        "tier": "RISIKO TINGGI",
        "status": "Wajib Deposit / Non-Refundable",
        "badge_color": "danger",
        "summary": "Risiko pembatalan melebihi ambang batas; terapkan jaminan deposit atau kebijakan fleksibel terbatas.",
    }


def explain_single_booking(
    bundle: Dict[str, Any],
    df_row: pd.DataFrame,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Compute plain-language Indonesian feature contributions for a single reservation."""
    df_feat = add_engineered_features(df_row)
    uncal_pipe = bundle.get("uncalibrated_pipeline")
    reference_profile: Dict[str, Any] = bundle.get("reference_profile", {})
    all_cols = list(df_feat.columns)

    if HAS_SHAP and uncal_pipe is not None:
        try:
            pre = uncal_pipe.named_steps["preprocessor"]
            clf = uncal_pipe.named_steps["clf"]
            X_trans = pre.transform(df_feat)
            feat_names = list(pre.get_feature_names_out())
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                vals = np.asarray(sv[-1])[0]
            elif np.asarray(sv).ndim == 3:
                vals = np.asarray(sv)[0, :, 1]
            else:
                vals = np.asarray(sv)[0]

            grouped: Dict[str, float] = {}
            for fname, val in zip(feat_names, vals):
                parent = _extract_parent_feature(fname, all_cols)
                grouped[parent] = grouped.get(parent, 0.0) + float(val)

            formatted = _format_explanations(grouped, df_feat.iloc[0].to_dict(), top_k)
            if formatted:
                return formatted
        except Exception:
            pass

    # Deterministic perturbation fallback
    base_prob = float(predict_cancellation_probability(bundle, df_row)[0])
    grouped_delta: Dict[str, float] = {}
    for col in RAW_BOOKING_INPUT_COLS:
        if col not in reference_profile:
            continue
        perturbed = df_row.copy()
        perturbed[col] = reference_profile[col]
        alt_prob = float(predict_cancellation_probability(bundle, perturbed)[0])
        grouped_delta[col] = base_prob - alt_prob

    return _format_explanations(grouped_delta, df_feat.iloc[0].to_dict(), top_k)


def _format_explanations(
    contributions: Dict[str, float],
    row_values: Dict[str, Any],
    top_k: int,
) -> List[Dict[str, Any]]:
    items = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]
    formatted: List[Dict[str, Any]] = []
    for feat, impact in items:
        friendly = FEATURE_FRIENDLY_NAMES.get(feat, feat)
        val = row_values.get(feat)
        direction = "Menaikkan Risiko Batal" if impact > 0 else "Menurunkan Risiko Batal"
        formatted.append(
            {
                "feature": feat,
                "label": friendly,
                "value": val,
                "impact": round(float(impact), 4),
                "direction": direction,
            }
        )
    return formatted


def generate_retention_recommendations(
    bundle: Dict[str, Any],
    df_row: pd.DataFrame,
    decision_threshold: float,
) -> List[Dict[str, Any]]:
    """
    Simulate practical hospitality interventions (Non-Refundable deposit,
    special-request engagement, refundable deposit, or shorter lead-time window).
    """
    current_prob = float(predict_cancellation_probability(bundle, df_row)[0])
    recs: List[Dict[str, Any]] = []
    row0 = df_row.iloc[0]

    # 1. Policy: Require Non-Refundable or Refundable Deposit
    if str(row0.get("deposit_type")) == "No Deposit":
        for dep, desc in [
            ("Refundable", "Terapkan Deposit Dapat Dikembalikan (Refundable)"),
            ("Non Refund", "Terapkan Kebijakan Non-Refundable Deposit"),
        ]:
            sim = df_row.copy()
            sim["deposit_type"] = dep
            sp = float(predict_cancellation_probability(bundle, sim)[0])
            if sp < current_prob - 0.01:
                recs.append(
                    {
                        "action": desc,
                        "new_prob": round(sp, 4),
                        "delta_prob": round(sp - current_prob, 4),
                        "meets_threshold": bool(sp < decision_threshold),
                    }
                )

    # 2. Engagement: Confirm 2 special requests (e.g., airport shuttle / room preference)
    curr_req = int(row0.get("total_of_special_requests", 0))
    if curr_req < 2:
        sim = df_row.copy()
        sim["total_of_special_requests"] = 2
        sp = float(predict_cancellation_probability(bundle, sim)[0])
        if sp < current_prob - 0.01:
            recs.append(
                {
                    "action": "Follow-up pra-kedatangan (konfirmasi 2 preferensi tamu)",
                    "new_prob": round(sp, 4),
                    "delta_prob": round(sp - current_prob, 4),
                    "meets_threshold": bool(sp < decision_threshold),
                }
            )

    # 3. Direct rebooking / shorter lead time window simulation
    curr_lead = int(row0.get("lead_time", 0))
    if curr_lead > 30:
        sim = df_row.copy()
        sim["lead_time"] = max(7, curr_lead // 3)
        sp = float(predict_cancellation_probability(bundle, sim)[0])
        if sp < current_prob - 0.01:
            recs.append(
                {
                    "action": f"Kunci konfirmasi ulang pada jendela H-{sim.iloc[0]['lead_time']}",
                    "new_prob": round(sp, 4),
                    "delta_prob": round(sp - current_prob, 4),
                    "meets_threshold": bool(sp < decision_threshold),
                }
            )

    return sorted(recs, key=lambda r: r["new_prob"])
