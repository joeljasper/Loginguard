# Evaluation Results

## 1. Synthetic Controlled Dataset (603 events, 20 users)

| Model | TP | FP (VPN FP) | FN | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geo only (L1) | 10 | 8 (8) | 0 | 0.556 | 1.000 | 0.714 | 0.014 |
| Behaviour only (L2) | 8 | 0 (0) | 2 | 1.000 | 0.800 | 0.889 | 0.000 |
| ML only (L3) | 10 | 0 (0) | 0 | 1.000 | 1.000 | 1.000 | 0.000 |
| Hybrid (L1+L2+L3) | 10 | 0 (0) | 0 | 1.000 | 1.000 | 1.000 | 0.000 |

### ML 5-Fold Cross-Validation
- Logistic Regression: Precision 1.000 / Recall 1.000 / F1 1.000 / ROC-AUC 1.000
- Random Forest: Precision 1.000 / Recall 1.000 / F1 1.000 / ROC-AUC 1.000
- XGBoost: Precision 0.769 / Recall 1.000 / F1 0.870 / ROC-AUC 0.998
- Isolation Forest (unsupervised): Precision 0.278 / Recall 1.000 / F1 0.435

### Speed Threshold Sensitivity
- 500–1500 km/h: TP=10, FP=8, Recall=1.000 (1000 km/h is the optimal threshold)
- 2000–3000 km/h: TP drops to 8 (Recall 0.800) — misses shorter impossible-travel hops

## 2. AriaIdentity Real-Style Dataset (7,932 successful unique logins)

| Model | TP | FP (VPN FP) | FN | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geo only (L1) | 1 | 138 (0) | 3 | 0.007 | 0.250 | 0.014 | 0.050 |
| Behaviour only (L2) | 3 | 57 (0) | 1 | 0.050 | 0.750 | 0.094 | 0.021 |
| Hybrid (L1+L2+L3) | 1 | 106 (0) | 3 | 0.009 | 0.250 | 0.018 | 0.038 |

### Key Finding
On noisy real-style data with severe class imbalance (8 anomalies in 7,932 logins), VPN false positives drop to 0 across all models, but absolute precision remains low due to natural travel/commute noise. Graduated risk scoring (`Low/Medium/High/Critical`) is more effective than binary alerting.