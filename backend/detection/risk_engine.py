from pathlib import Path
import joblib
import pandas as pd
from geospatial import analyze_travel
from behaviour import build_user_baselines, score_behaviour

MODEL_DIR = Path(__file__).parent.parent / "models"
_SUPERVISED_MODEL = None
_ISO_MODEL = None

def _load_models():
    global _SUPERVISED_MODEL, _ISO_MODEL
    if _SUPERVISED_MODEL is None:
        _SUPERVISED_MODEL = joblib.load(MODEL_DIR / "best_ml_model.joblib")
        _ISO_MODEL = joblib.load(MODEL_DIR / "isolation_forest.joblib")

def score_login(prev_event: dict, curr_event: dict, baseline: dict) -> dict:
    """
    Combines Layer 1 (geospatial), Layer 2 (behavioural), and Layer 3 (ML)
    into a unified 0-100 risk score and decision level.
    """
    _load_models()

    # --- Layer 1: Geospatial ---
    geo = analyze_travel(prev_event, curr_event)
    geo_flagged = bool(geo["flagged"])
    speed = geo.get("required_speed_kmh") or 0.0
    dist = geo.get("distance_km") or 0.0

    # --- Layer 2: Behavioural ---
    beh = score_behaviour(curr_event, baseline)
    beh_score = beh["score"]

    # --- Layer 3: ML prediction ---
    feature_row = pd.DataFrame([{
        "distance_km": dist,
        "elapsed_hours": geo.get("elapsed_hours") or 0.0,
        "required_speed_kmh": speed,
        "geo_flagged": int(geo_flagged),
        "beh_score": beh_score,
        "hour_of_day": pd.to_datetime(curr_event["timestamp"]).hour,
        "is_vpn": int(curr_event.get("is_vpn", False)),
        "is_proxy": int(curr_event.get("is_proxy", False)),
    }])

    ml_prob = float(_SUPERVISED_MODEL.predict_proba(feature_row)[0][1]) if hasattr(_SUPERVISED_MODEL, "predict_proba") else 0.0
    iso_anomaly = int(_ISO_MODEL.predict(feature_row)[0] == -1)

    # --- Fuse into 0-100 risk score ---
    score = 0.0

    # Geospatial contribution
    if geo_flagged:
        if speed > 10000:
            score += 45
        elif speed > 3000:
            score += 35
        else:
            score += 25

    # Behavioural contribution
    score += beh_score * 25

    # ML contribution
    score += ml_prob * 25

    # Unsupervised anomaly bonus
    if iso_anomaly:
        score += 5

    # VPN dampening (if known device/browser)
        # VPN dampening: known device/browser on VPN should reduce risk strongly
    if curr_event.get("is_vpn") or curr_event.get("is_proxy"):
        # If ML prob is low or not impossible travel, dampen heavily
        if ml_prob < 0.5:
            score = max(0.0, score * 0.35)  # reduce to 35% of original score

    score = min(round(score, 1), 100.0)

    # --- Decision level ---
    if score >= 80:
        level = "Critical"
        action = "Block session + force password reset + alert security team"
    elif score >= 55:
        level = "High"
        action = "Step-up MFA challenge + restrict sensitive actions"
    elif score >= 30:
        level = "Medium"
        action = "Require MFA challenge on next login"
    else:
        level = "Low"
        action = "Log event only — normal login"

    return {
        "risk_score": score,
        "level": level,
        "action": action,
        "details": {
            "geospatial_flagged": geo_flagged,
            "distance_km": dist,
            "required_speed_kmh": speed,
            "geospatial_reason": geo["reason"],
            "behavioural_score": beh_score,
            "behavioural_reasons": beh["reasons"],
            "ml_probability": round(ml_prob, 3),
            "isolation_forest_anomaly": bool(iso_anomaly),
        }
    }