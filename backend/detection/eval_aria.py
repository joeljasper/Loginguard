import json
from pathlib import Path
from collections import defaultdict
from geospatial import analyze_travel
from behaviour import build_user_baselines, score_behaviour

def run():
    data_path = Path(__file__).parent.parent / "data" / "aria_login_events.json"
    with open(data_path) as f:
        events = json.load(f)

    # Build baselines from development split only (leakage control)
    dev_events = [e for e in events if e.get("split", "development") == "development"]
    baselines = build_user_baselines(dev_events if dev_events else events)

    per_user = defaultdict(list)
    for e in events:
        per_user[e["user_id"]].append(e)

    stats = {m: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "vpn_fp": 0} for m in ["A", "B", "C"]}

    for user_id, evs in per_user.items():
        evs.sort(key=lambda x: x["timestamp"])
        baseline = baselines.get(user_id)
        for i in range(1, len(evs)):
            prev_e, curr_e = evs[i - 1], evs[i]

            # Evaluate on test split if present, otherwise all
            if curr_e.get("split") not in (None, "unknown", "test"):
                continue

            is_anomaly = curr_e["label"] == "impossible_travel"
            is_vpn_fp = curr_e["label"] == "vpn_false_positive"

            geo = analyze_travel(prev_e, curr_e)
            distance = geo.get("distance_km") or 0.0
            speed = geo.get("required_speed_kmh") or 0.0
            geo_flag = bool(geo["flagged"])

            # Model A: geospatial rule with benign-commute distance filter & VPN-aware suppression
            vpn_plausible = (curr_e.get("is_vpn") and distance < 5000)
            flag_a = bool(geo_flag and distance >= 500 and not vpn_plausible)

            # Model B: behavioural only
            beh = score_behaviour(curr_e, baseline)
            beh_score = beh["score"]
            flag_b = beh_score >= 0.5

            # Model C: Hybrid (geo + behavioural fusion, VPN suppression)
            if curr_e.get("is_vpn") or curr_e.get("is_proxy"):
                flag_c = bool(geo_flag and beh_score >= 0.5)
            else:
                flag_c = bool(geo_flag and distance >= 500 and (beh_score >= 0.2 or speed > 5000))

            for m, flagged in [("A", flag_a), ("B", flag_b), ("C", flag_c)]:
                s = stats[m]
                if flagged and is_anomaly: s["tp"] += 1
                elif flagged and not is_anomaly:
                    s["fp"] += 1
                    if is_vpn_fp: s["vpn_fp"] += 1
                elif not flagged and is_anomaly: s["fn"] += 1
                else: s["tn"] += 1

    print("ARIAIDENTITY DATASET EVALUATION (IMPROVED)")
    print("=" * 70)
    for m in ["A", "B", "C"]:
        s = stats[m]
        tp, fp, fn, tn = s["tp"], s["fp"], s["fn"], s["tn"]
        p = tp / (tp + fp) if (tp + fp) else 0
        r = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * p * r / (p + r) if (p + r) else 0
        fpr = fp / (fp + tn) if (fp + tn) else 0
        label = {"A": "Geospatial only", "B": "Behavioural only", "C": "Hybrid"}[m]
        print(f"Model {m} ({label}): TP={tp} FP={fp} (VPN FP={s['vpn_fp']}) FN={fn} TN={tn}")
        print(f"  Precision={p:.3f} Recall={r:.3f} F1={f1:.3f} FPR={fpr:.3f}")

if __name__ == "__main__":
    run()