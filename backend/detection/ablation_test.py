import json
from pathlib import Path
from collections import defaultdict
from geospatial import analyze_travel
from behaviour import build_user_baselines, score_behaviour
from risk_engine import score_login

def run_ablation():
    data_path = Path(__file__).parent.parent / "data" / "synthetic_login_events.json"
    with open(data_path) as f:
        events = json.load(f)

    baselines = build_user_baselines(events)
    per_user = defaultdict(list)
    for e in events:
        per_user[e["user_id"]].append(e)

    stats = {
        name: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "vpn_fp": 0}
        for name in ["Geo only (L1)", "Behaviour only (L2)", "ML only (L3)", "Hybrid (L1+L2+L3)"]
    }

    for user_id, evs in per_user.items():
        evs.sort(key=lambda x: x["timestamp"])
        baseline = baselines.get(user_id)
        for i in range(1, len(evs)):
            prev_e, curr_e = evs[i - 1], evs[i]
            is_anomaly = curr_e["label"] == "impossible_travel"
            is_vpn_fp = curr_e["label"] == "vpn_false_positive"

            # Layer 1
            geo = analyze_travel(prev_e, curr_e)
            flag_geo = bool(geo["flagged"])

            # Layer 2
            beh = score_behaviour(curr_e, baseline)
            flag_beh = beh["score"] >= 0.5

            # Layer 3 (ML from risk engine)
            res = score_login(prev_e, curr_e, baseline)
            ml_prob = res["details"]["ml_probability"]
            flag_ml = ml_prob >= 0.5

            # Hybrid (final risk engine decision: Medium/High/Critical)
            flag_hybrid = res["level"] in ("Medium", "High", "Critical")

            flags = {
                "Geo only (L1)": flag_geo,
                "Behaviour only (L2)": flag_beh,
                "ML only (L3)": flag_ml,
                "Hybrid (L1+L2+L3)": flag_hybrid,
            }

            for name, flagged in flags.items():
                s = stats[name]
                if flagged and is_anomaly:
                    s["tp"] += 1
                elif flagged and not is_anomaly:
                    s["fp"] += 1
                    if is_vpn_fp:
                        s["vpn_fp"] += 1
                elif not flagged and is_anomaly:
                    s["fn"] += 1
                else:
                    s["tn"] += 1

    print("ABLATION TEST — DETECTION COMPONENT COMPARISON")
    print("=" * 88)
    print(f"{'Configuration':<22} | {'TP':>3} | {'FP':>3} | {'VPN FP':>6} | {'FN':>3} | {'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'FPR':>6}")
    print("-" * 88)

    for name, s in stats.items():
        tp, fp, tn, fn = s["tp"], s["fp"], s["tn"], s["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        fpr = fp / (fp + tn) if (fp + tn) else 0
        print(f"{name:<22} | {tp:>3} | {fp:>3} | {s['vpn_fp']:>6} | {fn:>3} | {precision:>9.3f} | {recall:>6.3f} | {f1:>6.3f} | {fpr:>6.3f}")

if __name__ == "__main__":
    run_ablation()