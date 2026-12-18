import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

def run(cmd):
    print("\n>>> Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)

if __name__ == "__main__":
    python = sys.executable

    run([python, "backend/data/simulator.py"])
    run([python, "backend/models/ml_detection.py"])
    run([python, "backend/detection/ablation_test.py"])
    run([python, "backend/detection/evaluate_thresholds.py"])
    run([python, "backend/detection/test_risk.py"])

    if (ROOT / "backend/data/logins.csv").exists():
        run([python, "backend/data/aria_adapter.py"])
        run([python, "backend/detection/eval_aria.py"])
    else:
        print("Skipping AriaIdentity: backend/data/logins.csv not found")

    print("\nAll evaluations complete.")
    print("Start API:       python -m uvicorn backend.main:app --reload --port 8000")
    print("Start Dashboard: python -m http.server 5500 --directory frontend")