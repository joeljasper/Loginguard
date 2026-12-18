from collections import Counter, defaultdict
from datetime import datetime

def parse_timestamp(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))

def build_user_baselines(events: list, warmup_count: int = 5) -> dict:
    """
    Build a behavioural baseline per user from the first `warmup_count` logins,
    without peeking at the ground-truth `label` (prevents data leakage).
    """
    per_user = defaultdict(list)
    for e in events:
        per_user[e["user_id"]].append(e)

    baselines = {}
    for user_id, evs in per_user.items():
        evs.sort(key=lambda x: x["timestamp"])
        warmup = evs[:warmup_count]

        hours = [parse_timestamp(e["timestamp"]).hour for e in warmup]
        baselines[user_id] = {
            "typical_hours": set(hours),
            "typical_devices": set(e["device"] for e in warmup),
            "typical_browsers": set(e["browser"] for e in warmup),
            "typical_countries": set(e["country"] for e in warmup),
            "typical_locations": set(e["location"] for e in warmup),
            "login_count": len(warmup),
        }
    return baselines


def score_behaviour(event: dict, baseline: dict) -> dict:
    """
    Score a single event against the user's baseline.
    Returns a 0.0–1.0 anomaly score plus human-readable reasons.
    """
    if not baseline:
        return {"score": 0.0, "reasons": ["No baseline available"]}

    reasons = []
    score = 0.0

    hour = parse_timestamp(event["timestamp"]).hour
    if hour not in baseline["typical_hours"]:
        score += 0.2
        reasons.append(f"Unusual login hour ({hour}:00)")

    if event["device"] not in baseline["typical_devices"]:
        score += 0.3
        reasons.append(f"Unrecognised device ({event['device']})")

    if event["browser"] not in baseline["typical_browsers"]:
        score += 0.2
        reasons.append(f"Unrecognised browser ({event['browser']})")

    if event["country"] not in baseline["typical_countries"]:
        score += 0.3
        reasons.append(f"Unusual country ({event['country']})")

    # VPN/proxy awareness: VPN alone shouldn't spike the score if device/browser match
    if event.get("is_vpn") or event.get("is_proxy"):
        if (
            event["device"] in baseline["typical_devices"]
            and event["browser"] in baseline["typical_browsers"]
        ):
            score = max(0.0, score - 0.2)
            reasons.append("VPN detected but device/browser match baseline (dampened)")

    return {
        "score": round(min(score, 1.0), 2),
        "reasons": reasons or ["Matches baseline"]
    }