import math
from datetime import datetime

MAX_PLAUSIBLE_SPEED_KMH = 1000
MIN_DISTANCE_KM = 50

def calculate_distance(lat1, lon1, lat2, lon2):
    earth_radius = 6371
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return earth_radius * 2 * math.asin(math.sqrt(a))

def parse_timestamp(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))

def analyze_travel(event_a: dict, event_b: dict) -> dict:
    distance_km = calculate_distance(
        event_a["latitude"], event_a["longitude"],
        event_b["latitude"], event_b["longitude"]
    )
    t_a = parse_timestamp(event_a["timestamp"])
    t_b = parse_timestamp(event_b["timestamp"])
    elapsed_seconds = (t_b - t_a).total_seconds()
    elapsed_hours = elapsed_seconds / 3600.0

    if elapsed_hours <= 0:
        return {
            "distance_km": round(distance_km, 2),
            "elapsed_seconds": elapsed_seconds,
            "elapsed_hours": round(elapsed_hours, 4),
            "required_speed_kmh": None,
            "flagged": False,
            "reason": "Non-positive time interval."
        }

    required_speed_kmh = distance_km / elapsed_hours

    if distance_km < MIN_DISTANCE_KM:
        flagged = False
        reason = f"Distance {distance_km:.1f} km < {MIN_DISTANCE_KM} km threshold."
    elif required_speed_kmh > MAX_PLAUSIBLE_SPEED_KMH:
        flagged = True
        reason = f"Speed {required_speed_kmh:,.0f} km/h > {MAX_PLAUSIBLE_SPEED_KMH:,} km/h."
    else:
        flagged = False
        reason = f"Speed {required_speed_kmh:,.0f} km/h plausible."

    return {
        "distance_km": round(distance_km, 2),
        "elapsed_seconds": elapsed_seconds,
        "elapsed_hours": round(elapsed_hours, 4),
        "required_speed_kmh": round(required_speed_kmh, 2),
        "flagged": flagged,
        "reason": reason,
    }