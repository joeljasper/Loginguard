import csv
import json
from pathlib import Path
from collections import Counter

# Distinct coordinates for office vs home vs VPN nodes
NETWORK_ZONE_COORDS = {
    "office-tehran": (35.7150, 51.4040, "IR"),
    "home-tehran":   (35.6892, 51.3890, "IR"),
    "office-dubai":  (25.2285, 55.2867, "AE"),
    "home-dubai":    (25.2048, 55.2708, "AE"),
    "home-berlin":   (52.5200, 13.4050, "DE"),
    "office-berlin": (52.5300, 13.4150, "DE"),
    "vpn-frankfurt": (50.1109, 8.6821,  "DE"),
    "vpn-london":    (51.5074, -0.1278, "GB"),
    "vpn-amsterdam": (52.3676, 4.9041,  "NL"),
    "vpn-paris":     (48.8566, 2.3522,  "FR"),
    "vpn-newyork":   (40.7128, -74.0060, "US"),
    "vpn-singapore": (1.3521, 103.8198, "SG"),
}


def map_coords(zone: str):
    z = (zone or "").lower().strip()
    if z in NETWORK_ZONE_COORDS:
        return NETWORK_ZONE_COORDS[z]
    for key, val in NETWORK_ZONE_COORDS.items():
        if key.split("-")[-1] in z:
            return val
    return (0.0, 0.0, "UNKNOWN")


def map_label(row: dict) -> str:
    family = (row.get("lab_family") or "").lower().strip()
    if "impossible" in family or ("travel" in family and "benign" not in family):
        return "impossible_travel"
    if "vpn" in family and "benign" in family:
        return "vpn_false_positive"
    if family.startswith("needs_review"):
        return "impossible_travel"
    return "normal"


def convert(input_csv: Path, output_json: Path):
    events = []
    seen = 0
    skipped_failed = 0
    skipped_dup = 0
    seen_keys = set()

    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Only successful logins count for physical travel
            if row.get("result") != "success":
                skipped_failed += 1
                continue

            ts = row["timestamp"].replace("Z", "+00:00")
            uid = row["user_id"]
            key = (uid, ts)
            if key in seen_keys:
                skipped_dup += 1
                continue
            seen_keys.add(key)

            seen += 1
            lat, lon, country = map_coords(row.get("network_zone", ""))
            label = map_label(row)
            vpn = str(row.get("vpn_flag", "")).strip().lower() == "true"

            events.append({
                "user_id": uid,
                "location": row.get("network_zone", "unknown"),
                "country": country,
                "latitude": lat,
                "longitude": lon,
                "timestamp": ts,
                "device": row.get("device_id", "unknown"),
                "browser": row.get("app_id", "unknown"),
                "is_vpn": vpn,
                "is_proxy": False,
                "label": label,
                "split": row.get("split", "unknown"),
            })

    events.sort(key=lambda e: e["timestamp"])
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(events, f, indent=2)

    counts = Counter(e["label"] for e in events)
    print(f"Read {seen} successful unique login rows (skipped failed={skipped_failed}, dup={skipped_dup})")
    print(f"Wrote {len(events)} converted events to {output_json}")
    print("Label counts:", dict(counts))


if __name__ == "__main__":
    base = Path(__file__).parent
    convert(base / "logins.csv", base / "aria_login_events.json")