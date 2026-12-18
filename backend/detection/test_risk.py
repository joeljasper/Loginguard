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