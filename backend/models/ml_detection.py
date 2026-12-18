import json
import joblib
import sys
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

# Import geospatial + behavioural modules
sys.path.append(str(Path(__file__).parent.parent / "detection"))
from geospatial import analyze_travel
from behaviour import build_user_baselines, score_behaviour


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def build_feature_dataset(events: list) -> pd.DataFrame:
    """
    Creates one row per consecutive login pair (prev_event -> curr_event)
    for each user, with engineered features and binary target:
      target = 1 if curr_event.label == 'impossible_travel' else 0
    """
    baselines = build_user_baselines(events)
    per_user = {}
    for e in events:
        per_user.setdefault(e["user_id"], []).append(e)

    rows = []
    for user_id, evs in per_user.items():
        evs.sort(key=lambda x: x["timestamp"])
        baseline = baselines.get(user_id)

        for i in range(1, len(evs)):
            prev_e, curr_e = evs[i - 1], evs[i]
            geo = analyze_travel(prev_e, curr_e)
            beh = score_behaviour(curr_e, baseline)

            hour = parse_ts(curr_e["timestamp"]).hour
            rows.append({
                "user_id": user_id,
                "timestamp": curr_e["timestamp"],
                "distance_km": geo["distance_km"],
                "elapsed_hours": geo["elapsed_hours"] or 0.0,
                "required_speed_kmh": geo["required_speed_kmh"] or 0.0,
                "geo_flagged": int(geo["flagged"]),
                "beh_score": beh["score"],
                "hour_of_day": hour,
                "is_vpn": int(curr_e.get("is_vpn", False)),
                "is_proxy": int(curr_e.get("is_proxy", False)),
                "target": 1 if curr_e["label"] == "impossible_travel" else 0,
                "original_label": curr_e["label"],
            })
    return pd.DataFrame(rows)


def train_and_evaluate():
    data_path = Path(__file__).parent.parent / "data" / "synthetic_login_events.json"
    with open(data_path) as f:
        events = json.load(f)

    df = build_feature_dataset(events)
    feature_cols = [
        "distance_km", "elapsed_hours", "required_speed_kmh",
        "geo_flagged", "beh_score", "hour_of_day", "is_vpn", "is_proxy"
    ]

    X = df[feature_cols]
    y = df["target"]

    print("SUPERVISED ML DETECTION (Layer 3 — 5-Fold CV)")
    print("=" * 60)
    print(f"Total samples: {len(df)} | Positive (impossible_travel): {int(y.sum())}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            eval_metric="logloss", random_state=42, scale_pos_weight=5
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    best_model_name = None
    best_f1 = -1
    best_model = None

    for name, model in models.items():
        fold_preds, fold_probs, fold_trues = [], [], []

        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            prob = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else pred

            fold_preds.extend(pred)
            fold_probs.extend(prob)
            fold_trues.extend(y_te)

        p = precision_score(fold_trues, fold_preds, zero_division=0)
        r = recall_score(fold_trues, fold_preds, zero_division=0)
        f1 = f1_score(fold_trues, fold_preds, zero_division=0)
        auc_score = roc_auc_score(fold_trues, fold_probs) if len(set(fold_trues)) > 1 else 0.0

        print(f"\n{name}")
        print(f"  Precision: {p:.3f} | Recall: {r:.3f} | F1: {f1:.3f} | ROC-AUC: {auc_score:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    # Unsupervised Isolation Forest evaluated across the same CV folds
    iso = IsolationForest(contamination=0.05, random_state=42)
    iso_preds_all, iso_trues_all = [], []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_te = y.iloc[test_idx]
        iso.fit(X_tr)
        iso_pred = (iso.predict(X_te) == -1).astype(int)
        iso_preds_all.extend(iso_pred)
        iso_trues_all.extend(y_te)

    iso_p = precision_score(iso_trues_all, iso_preds_all, zero_division=0)
    iso_r = recall_score(iso_trues_all, iso_preds_all, zero_division=0)
    iso_f1 = f1_score(iso_trues_all, iso_preds_all, zero_division=0)

    print("\nIsolation Forest (unsupervised, 5-Fold CV)")
    print(f"  Precision: {iso_p:.3f} | Recall: {iso_r:.3f} | F1: {iso_f1:.3f}")

    # Refit final models on all available data before saving
    best_model.fit(X, y)
    iso.fit(X)

    model_dir = Path(__file__).parent
    joblib.dump(best_model, model_dir / "best_ml_model.joblib")
    joblib.dump(iso, model_dir / "isolation_forest.joblib")
    print(f"\nSaved best supervised model ({best_model_name}) and Isolation Forest to {model_dir}")


if __name__ == "__main__":
    train_and_evaluate()