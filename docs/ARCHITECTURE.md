## High-Level Pipeline

```text
Login Events (JSON / AriaIdentity CSV)
        │
        ▼
[Layer 1] Geospatial Engine (Haversine + Speed Rule)
        │
        ▼
[Layer 2] Behavioural Profiling (User baseline + VPN suppression)
        │
        ▼
[Layer 3] ML Detection (LogReg / RandomForest / XGBoost / Isolation Forest)
        │
        ▼
Hybrid Risk Engine (0–100 score → Low / Medium / High / Critical)
        │
        ▼
Graduated Response Engine (ALLOW / MFA_REQUIRED / STEP_UP_MFA / BLOCK_AND_RESET)
        │
        ▼
FastAPI Backend (:8000) ──► Security Dashboard (:5500)
```

## Module Breakdown

### Data & Simulation
- **`backend/data/simulator.py`** — Generates controlled synthetic login dataset (603 events, 20 users)
- **`backend/data/aria_adapter.py`** — Converts AriaIdentity `logins.csv` (7,932 rows) into unified event schema

### Detection Layers
- **`backend/detection/geospatial.py`** — Layer 1: Haversine distance, elapsed time, speed rule (>1000 km/h), <50 km jitter guard
- **`backend/detection/behaviour.py`** — Layer 2: Per-user baseline from first 5 logins, deviation score, VPN dampening
- **`backend/models/ml_detection.py`** — Layer 3: 5-fold CV training for Logistic Regression, Random Forest, XGBoost, and Isolation Forest

### Risk & Response
- **`backend/detection/risk_engine.py`** — Fuses Layer 1+2+3 into 0–100 risk score (Low / Medium / High / Critical)
- **`backend/detection/response_engine.py`** — Graduated response and simulated MFA challenge/verification

### API, Dashboard & Runner
- **`backend/main.py`** — FastAPI REST endpoints (`/api/events`, `/api/alerts`, `/api/login`, `/api/response/mfa/verify`)
- **`frontend/index.html`** — Live dashboard (Leaflet map, risk doughnut chart, alert table, MFA button)
- **`run_all.py`** — One-command pipeline runner

## Risk Scoring Logic
- Geospatial: +45 if speed > 10,000 km/h; +35 if > 3,000 km/h; +25 if > 1,000 km/h
- Behavioural: `behaviour_score * 25`
- ML probability: `ml_prob * 25`
- Isolation Forest anomaly: `+5`
- VPN dampening: if `is_vpn` and `ml_prob < 0.5`, score *= 0.35
- Levels: `<30 Low`, `30–54 Medium`, `55–79 High`, `≥80 Critical`