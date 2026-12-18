import unittest
import sys
from pathlib import Path
from datetime import datetime, timezone

# Add backend/detection to path
sys.path.append(str(Path(__file__).parent.parent / "backend" / "detection"))
sys.path.append(str(Path(__file__).parent.parent / "backend" / "models"))

from geospatial import calculate_distance, analyze_travel
from behaviour import score_behaviour
from response_engine import ResponseEngine


class TestLoginGuardAI(unittest.TestCase):

    def test_haversine_ny_to_tokyo(self):
        """Distance between New York and Tokyo should be ~10,850 km."""
        dist = calculate_distance(40.7128, -74.0060, 35.6762, 139.6503)
        self.assertGreater(dist, 10500)
        self.assertLess(dist, 11200)

    def test_impossible_travel_flagged(self):
        """NY -> Tokyo in 30 minutes (~21,700 km/h) must be flagged."""
        ev1 = {
            "latitude": 40.7128, "longitude": -74.0060,
            "timestamp": "2026-12-18T08:00:00+00:00"
        }
        ev2 = {
            "latitude": 35.6762, "longitude": 139.6503,
            "timestamp": "2026-12-18T08:30:00+00:00"
        }
        res = analyze_travel(ev1, ev2)
        self.assertTrue(res["flagged"])
        self.assertGreater(res["required_speed_kmh"], 20000)

    def test_plausible_travel_not_flagged(self):
        """London -> Berlin in 2 hours (~466 km/h) should NOT be flagged."""
        ev1 = {
            "latitude": 51.5074, "longitude": -0.1278,
            "timestamp": "2026-12-18T08:00:00+00:00"
        }
        ev2 = {
            "latitude": 52.5200, "longitude": 13.4050,
            "timestamp": "2026-12-18T10:00:00+00:00"
        }
        res = analyze_travel(ev1, ev2)
        self.assertFalse(res["flagged"])

    def test_short_distance_ignored(self):
        """Same-city jitter (<50 km) should NOT be flagged."""
        ev1 = {
            "latitude": 35.6892, "longitude": 51.3890,
            "timestamp": "2026-12-18T08:00:00+00:00"
        }
        ev2 = {
            "latitude": 35.7150, "longitude": 51.4040,
            "timestamp": "2026-12-18T08:05:00+00:00"
        }
        res = analyze_travel(ev1, ev2)
        self.assertFalse(res["flagged"])

    def test_behavioural_vpn_dampening(self):
        """VPN login on known device/browser should get a lower behavioural score."""
        baseline = {
            "typical_hours": {8, 9, 10},
            "typical_devices": {"Windows Laptop"},
            "typical_browsers": {"Chrome"},
            "typical_countries": {"US"},
            "typical_locations": {"New York, USA"},
            "login_count": 10,
        }
        vpn_event = {
            "timestamp": "2026-12-18T08:30:00+00:00",
            "device": "Windows Laptop",
            "browser": "Chrome",
            "country": "NL",
            "is_vpn": True,
            "is_proxy": False,
        }
        res = score_behaviour(vpn_event, baseline)
        self.assertLess(res["score"], 0.5)

    def test_response_engine_escalation(self):
        """Response engine maps Critical to BLOCK_AND_RESET and issues MFA."""
        engine = ResponseEngine()
        risk = {"level": "Critical", "risk_score": 90.0, "details": {"geospatial_reason": "Impossible speed"}}
        res = engine.handle_risk("user_001", risk)
        self.assertEqual(res["decision"], "BLOCK_AND_RESET")
        self.assertIsNotNone(res["mfa_challenge"])
        challenge_id = res["mfa_challenge"]["challenge_id"]
        verify = engine.resolve_mfa(challenge_id, success=True)
        self.assertEqual(verify["status"], "verified")


if __name__ == "__main__":
    unittest.main()