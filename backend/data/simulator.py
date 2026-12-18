import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Fixed seed for reproducible experiments (important for your dissertation)
random.seed(42)

# ---------------------------------------------------------
# Reference locations (lat, lon, country)
# ---------------------------------------------------------
LOCATIONS = {
    "New York, USA":      (40.7128, -74.0060, "US"),
    "London, UK":         (51.5074, -0.1278,  "UK"),
    "Tokyo, Japan":       (35.6762, 139.6503, "JP"),
    "Sydney, Australia":  (-33.8688, 151.2093, "AU"),
    "Mumbai, India":      (19.0760, 72.8777,  "IN"),
    "Berlin, Germany":    (52.5200, 13.4050,  "DE"),
    "Toronto, Canada":    (43.6532, -79.3832, "CA"),
    "Singapore":          (1.3521, 103.8198,  "SG"),
    # VPN exit nodes (used for false-positive traps)
    "VPN-Netherlands":    (52.3676, 4.9041,   "NL"),
    "VPN-Switzerland":    (47.3769, 8.5417,   "CH"),
}

DEVICES = ["Windows Laptop", "MacBook Pro", "Android Phone", "iPhone", "Linux Desktop"]
BROWSERS = ["Chrome", "Firefox", "Safari", "Edge"]


def make_event(user_id, location, timestamp, device, browser,
               is_vpn=False, is_proxy=False, label="normal"):
    lat, lon, country = LOCATIONS[location]
    return {
        "user_id": user_id,
        "location": location,
        "country": country,
        "latitude": lat,
        "longitude": lon,
        "timestamp": timestamp.isoformat(),
        "device": device,
        "browser": browser,
        "is_vpn": is_vpn,
        "is_proxy": is_proxy,
        "label": label,   # ground truth for evaluation
    }


def generate_dataset(num_users=20, days=14, output_path=None):
    """
    Generates a labelled dataset with:
      - normal logins
      - impossible_travel (injected anomalies, same device/browser)
      - vpn_false_positive (legitimate VPN country hops, same device/browser)
    """
    events = []
    start_date = datetime(2026, 12, 1, tzinfo=timezone.utc)

    for u in range(num_users):
        user_id = f"user_{u+1:03d}"
        home_loc = random.choice([
            "New York, USA", "London, UK", "Tokyo, Japan",
            "Berlin, Germany", "Toronto, Canada", "Singapore"
        ])
        home_device = random.choice(DEVICES)
        home_browser = random.choice(BROWSERS)

        user_events = []

        # Build baseline daily logins over `days`
        current_time = start_date + timedelta(hours=random.randint(0, 12))
        for day in range(days):
            # 1-3 normal logins per day
            for _ in range(random.randint(1, 3)):
                current_time += timedelta(
                    hours=random.randint(4, 10),
                    minutes=random.randint(0, 59)
                )
                user_events.append(make_event(
                    user_id, home_loc, current_time,
                    home_device, home_browser, label="normal"
                ))

        # Anchor anomaly injections to the user's last baseline event
        last_event = user_events[-1]
        t1 = datetime.fromisoformat(last_event["timestamp"])

        # Inject 1 impossible travel scenario for half the users
        if random.random() < 0.5:
            far_loc = random.choice([
                l for l in LOCATIONS
                if not l.startswith("VPN") and l != home_loc
            ])
            t_travel = t1 + timedelta(minutes=30)
            user_events.append(make_event(
                user_id, far_loc, t_travel,
                home_device, home_browser,   # keep same device/browser
                label="impossible_travel"
            ))
            t1 = t_travel

        # Inject 1 VPN false-positive trap for a quarter of users
        if random.random() < 0.25:
            vpn_loc = random.choice(["VPN-Netherlands", "VPN-Switzerland"])
            t_vpn = t1 + timedelta(minutes=10)
            user_events.append(make_event(
                user_id, vpn_loc, t_vpn,
                home_device, home_browser,
                is_vpn=True, label="vpn_false_positive"
            ))

        events.extend(user_events)

    # Sort chronologically across the whole dataset
    events.sort(key=lambda e: e["timestamp"])

    if output_path is None:
        output_path = Path(__file__).parent / "synthetic_login_events.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(events, f, indent=4)

    print(f"Generated {len(events)} events across {num_users} users.")
    print(f"Saved to: {output_path}")
    return events


if __name__ == "__main__":
    generate_dataset(num_users=20, days=14)