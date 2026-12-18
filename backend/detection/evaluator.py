import json
from pathlib import Path
from collections import defaultdict
from geospatial import analyze_travel
from behaviour import build_user_baselines, score_behaviour

def load_events():
    data_path = Path(__file__).parent.parent / "data" / "synthetic_login_events.json"
    with open(data_path) as f:
        return json.load(f)

def evaluate_models():
    events = load_events()
    baselines = build_user_baselines(events)

    user_events = defaultdict(list)
    for e in events:
        user_events[e["user_id"]].append(e)

    stats = {m: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "vpn_fp": 0} for m in ["A", "B", "C"]}

    for user_id, evs in user_events.items():
        evs.sort(key=lambda x: x["timestamp"])
        baseline = baselines.get(user_id)

        for i in range(1, len(evs)):
            prev_e, curr_e = evs[i - 1], evs[i]
            is_true_anomaly = curr_e["label"] == "impossible_travel"
            is_vpn_fp = curr_e["label"] == "vpn_false_positive"

            # Model A: geospatial rule only
            geo = analyze_travel(prev_e, curr_e)
            flag_a = geo["flagged"]

            # Model B: behavioural score only (threshold 0.5)
            beh = score_behaviour(curr_e, baseline)
            flag_b = beh["score"] >= 0.5

            # Model C: Hybrid fusion
            geo_flag = geo["flagged"]
            beh_score = beh["score"]
            speed = geo.get("required_speed_kmh") or 0

            if curr_e.get("is_vpn") or curr_e.get("is_proxy"):
                # VPN traffic only flagged if behavioural evidence is also strong
                flag_c = bool(geo_flag and beh_score >= 0.5)
            else:
                # Non-VPN: flag on strong geo + moderate behaviour OR extreme speed
                flag_c = bool(
                    geo_flag and (beh_score >= 0.2 or speed > 5000)
                )

            for model, flagged in [("A", flag_a), ("B", flag_b), ("C", flag_c)]:
                s = stats[model]
                if flagged and is_true_anomaly:
                    s["tp"] += 1
                elif flagged and not is_true_anomaly:
                    s["fp"] += 1
                    if is_vpn_fp:
                        s["vpn_fp"] += 1
                elif not flagged and is_true_anomaly:
                    s["fn"] += 1
                else:
                    s["tn"] += 1

    for model in ["A", "B", "C"]:
        s = stats[model]
        precision = s["tp"] / (s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) else 0
        recall = s["tp"] / (s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        fpr = s["fp"] / (s["fp"] + s["tn"]) if (s["fp"] + s["tn"]) else 0

        print(f"\nMODEL {model} — {'GEOSPATIAL RULES ONLY' if model=='A' else 'BEHAVIOURAL ONLY' if model=='B' else 'HYBRID'}")
        print("=" * 50)
        print(f"TP: {s['tp']} | FP: {s['fp']} (VPN FP: {s['vpn_fp']}) | TN: {s['tn']} | FN: {s['fn']}")
        print(f"Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f} | FPR: {fpr:.3f}")

if __name__ == "__main__":
    evaluate_models()

# backend/detection/test_risk.py
import json
from pathlib import Path
from collections import defaultdict
from risk_engine import score_login
from behaviour import build_user_baselines

def run():
    data_path = Path(__file__).parent.parent / "data" / "synthetic_login_events.json"
    with open(data_path) as f:
        events = json.load(f)

    baselines = build_user_baselines(events)
    per_user = defaultdict(list)
    for e in events:
        per_user[e["user_id"]].append(e)

    print("RISK SCORING ENGINE — SAMPLE DECISIONS")
    print("=" * 60)

    shown = 0
    for user_id, evs in per_user.items():
        evs.sort(key=lambda x: x["timestamp"])
        baseline = baselines.get(user_id)
        for i in range(1, len(evs)):
            prev_e, curr_e = evs[i - 1], evs[i]
            if curr_e["label"] != "normal":
                res = score_login(prev_e, curr_e, baseline)
                print(f"\nUser: {user_id} | Ground truth: {curr_e['label']}")
                print(f"  Score: {res['risk_score']} | Level: {res['level']}")
                print(f"  Action: {res['action']}")
                print(f"  Geo: flagged={res['details']['geospatial_flagged']} | "
                      f"speed={res['details']['required_speed_kmh']} km/h | "
                      f"dist={res['details']['distance_km']} km")
                print(f"  Behaviour: {res['details']['behavioural_score']} | "
                      f"ML prob: {res['details']['ml_probability']} | "
                      f"ISO anomaly: {res['details']['isolation_forest_anomaly']}")
                shown += 1
                if shown >= 12:
                    return

if __name__ == "__main__":
    run()