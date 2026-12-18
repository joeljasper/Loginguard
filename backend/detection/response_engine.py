from datetime import datetime, timezone

class ResponseEngine:
    def __init__(self):
        self.sessions = {}       # user_id -> session state
        self.challenges = []     # simulated MFA challenge log

    def handle_risk(self, user_id: str, risk_result: dict) -> dict:
        """
        Graduated response mapping (Module 8).
        Does NOT automatically ban on country change — uses MFA step-up first.
        """
        level = risk_result.get("level", "Low")
        score = risk_result.get("risk_score", 0.0)

        if level == "Low":
            self.sessions[user_id] = {"status": "active", "mfa_required": False}
            return {
                "user_id": user_id,
                "decision": "ALLOW",
                "message": "Normal login permitted. Event logged.",
                "mfa_challenge": None,
                "session_state": self.sessions[user_id],
            }

        if level == "Medium":
            self.sessions[user_id] = {"status": "pending_mfa", "mfa_required": True}
            challenge = self._issue_mfa(user_id, reason=risk_result.get("details", {}).get("geospatial_reason", "Medium risk"))
            return {
                "user_id": user_id,
                "decision": "MFA_REQUIRED",
                "message": "MFA challenge sent. Session allowed upon verification.",
                "mfa_challenge": challenge,
                "session_state": self.sessions[user_id],
            }

        if level == "High":
            self.sessions[user_id] = {"status": "pending_mfa", "mfa_required": True, "restricted": True}
            challenge = self._issue_mfa(user_id, reason="High risk login detected", step_up=True)
            return {
                "user_id": user_id,
                "decision": "STEP_UP_MFA",
                "message": "Step-up MFA required. Sensitive actions restricted until verified.",
                "mfa_challenge": challenge,
                "session_state": self.sessions[user_id],
            }

        # Critical
        self.sessions[user_id] = {"status": "blocked", "mfa_required": True, "reset_required": True}
        challenge = self._issue_mfa(user_id, reason="Critical impossible travel", step_up=True)
        return {
            "user_id": user_id,
            "decision": "BLOCK_AND_RESET",
            "message": "Session blocked. Forced password reset and security team alert triggered.",
            "mfa_challenge": challenge,
            "session_state": self.sessions[user_id],
        }

    def _issue_mfa(self, user_id: str, reason: str, step_up: bool = False) -> dict:
        challenge = {
            "challenge_id": f"MFA-{len(self.challenges)+1:04d}",
            "user_id": user_id,
            "issued_at": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "method": "TOTP / Push / Email OTP (simulated)",
            "step_up": step_up,
            "status": "pending",
        }
        self.challenges.append(challenge)
        return challenge

    def resolve_mfa(self, challenge_id: str, success: bool) -> dict:
        for c in self.challenges:
            if c["challenge_id"] == challenge_id:
                c["status"] = "verified" if success else "failed"
                return c
        return {"error": "Challenge not found"}