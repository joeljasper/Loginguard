import json
from pathlib import Path
from collections import defaultdict
from geospatial import analyze_travel
from behaviour import build_user_baselines, score_behaviour

def evaluate_thresholds():
    data_path = Path(__file__).parent.parent / "data" / "synthetic_login_events.json"
    with open(data_path) as f:
        events = json.load(f)

    baselines = build_user_baselines(events)
    per_user = defaultdict(list)
    for e in events:
        per_user[e["user_id"]].append(e)

    pairs = []
    for user_id, evs in per_user.items():
        evs.sort(key=lambda x: x["timestamp"])
        baseline = baselines.get(user_id)
        for i in range(1, len(evs)):
            prev_e, curr_e = evs[i - 1], evs[i]
            geo = analyze_travel(prev_e, curr_e)
            beh = score_behaviour(curr_e, baseline)
            pairs.append({
                "geo": geo,
                "beh": beh,
                "curr": curr_e,
            })

    print("THRESHOLD TESTING — MAX PLAUSIBLE SPEED")
    print("=" * 60)
    print(f"{'Threshold (km/h)':>18} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'Precision':>9} | {'Recall':>7} | {'FPR':>6}")
    print("-" * 60)

    for thresh in [500, 800, 1000, 1500, 2000, 3000]:
        tp = fp = tn = fn = 0
        for p in pairs:
            speed = p["geo"].get("required_speed_kmh") or 0.0
            dist = p["geo"].get("distance_km") or 0.0
            flagged = (dist >= 50 and speed > thresh)
            is_anomaly = p["curr"]["label"] == "impossible_travel"
            if flagged and is_anomaly: tp += 1
            elif flagged and not is_anomaly: fp += 1
            elif not flagged and is_anomaly: fn += 1
            else: tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        fpr = fp / (fp + tn) if (fp + tn) else 0
        print(f"{thresh:>18} | {tp:>4} | {fp:>4} | {fn:>4} | {precision:>9.3f} | {recall:>7.3f} | {fpr:>6.3f}")

if __name__ == "__main__":
    evaluate_thresholds()