from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from collections import defaultdict
import json
import sys

# Ensure detection modules can be imported
sys.path.append(str(Path(__file__).parent / "detection"))
from behaviour import build_user_baselines
from risk_engine import score_login
from response_engine import ResponseEngine

app = FastAPI(title="LoginGuard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = Path(__file__).parent / "data" / "synthetic_login_events.json"
response_engine = ResponseEngine()


def load_events():
    if not DATA_PATH.exists():
        return []
    with open(DATA_PATH) as f:
        return json.load(f)


class LoginEvent(BaseModel):
    user_id: str
    location: str
    latitude: float
    longitude: float
    timestamp: str
    device: str
    browser: str = "Chrome"
    is_vpn: bool = False
    is_proxy: bool = False


class MfaVerifyRequest(BaseModel):
    challenge_id: str
    success: bool = True


@app.get("/")
def root():
    return {"status": "LoginGuard API running", "docs": "/docs"}


@app.get("/api/events")
def get_events():
    events = load_events()
    return {"count": len(events), "events": events}


@app.get("/api/alerts")
def get_alerts():
    events = load_events()
    if not events:
        return {"alerts": []}

    baselines = build_user_baselines(events)
    per_user = defaultdict(list)
    for e in events:
        per_user[e["user_id"]].append(e)

    alerts = []
    for user_id, evs in per_user.items():
        evs.sort(key=lambda x: x["timestamp"])
        baseline = baselines.get(user_id)
        for i in range(1, len(evs)):
            prev_e, curr_e = evs[i - 1], evs[i]
            res = score_login(prev_e, curr_e, baseline)
            if res["level"] in ("High", "Critical", "Medium"):
                response = response_engine.handle_risk(user_id, res)
                alerts.append({
                    "user_id": user_id,
                    "timestamp": curr_e["timestamp"],
                    "location": curr_e["location"],
                    "prev_location": prev_e["location"],
                    "ground_truth": curr_e.get("label", "unknown"),
                    "risk_score": res["risk_score"],
                    "level": res["level"],
                    "action": res["action"],
                    "details": res["details"],
                    "response": response,
                })
    return {"count": len(alerts), "alerts": alerts}


@app.get("/api/users/{user_id}/history")
def user_history(user_id: str):
    events = load_events()
    user_evs = [e for e in events if e["user_id"] == user_id]
    if not user_evs:
        raise HTTPException(status_code=404, detail="User not found")
    user_evs.sort(key=lambda x: x["timestamp"])
    baselines = build_user_baselines(events)
    baseline = baselines.get(user_id)

    annotated = []
    for i in range(len(user_evs)):
        if i == 0:
            annotated.append({**user_evs[i], "risk": None, "response": None})
        else:
            res = score_login(user_evs[i - 1], user_evs[i], baseline)
            response = response_engine.handle_risk(user_id, res)
            annotated.append({**user_evs[i], "risk": res, "response": response})
    return {"user_id": user_id, "history": annotated}


@app.post("/api/login")
def submit_login(event: LoginEvent):
    events = load_events()
    baselines = build_user_baselines(events)

    user_evs = [e for e in events if e["user_id"] == event.user_id]
    user_evs.sort(key=lambda x: x["timestamp"])
    prev_event = user_evs[-1] if user_evs else None

    curr_dict = event.model_dump() if hasattr(event, "model_dump") else event.dict()

    if prev_event is None:
        first_res = {
            "risk_score": 0.0,
            "level": "Low",
            "action": "Log event only â€” first login for user",
            "details": {"note": "No prior login baseline"},
        }
        return {**first_res, "response": response_engine.handle_risk(event.user_id, first_res)}

    res = score_login(prev_event, curr_dict, baselines.get(event.user_id))
    response = response_engine.handle_risk(event.user_id, res)
    return {**res, "response": response}


@app.post("/api/response/mfa/verify")
def verify_mfa(payload: MfaVerifyRequest):
    return response_engine.resolve_mfa(payload.challenge_id, payload.success)
