"""Predict crowd density for a single travel scenario."""
from pathlib import Path
import sys
import pandas as pd
import joblib

MODEL = Path(__file__).resolve().parent / "crowd_density_model.joblib"

if not MODEL.exists():
    raise SystemExit("Model not found. Run: python ml/train_model.py")

location = sys.argv[1] if len(sys.argv) > 1 else "Bhopal"
hour = int(sys.argv[2]) if len(sys.argv) > 2 else 18
weekend = int(sys.argv[3]) if len(sys.argv) > 3 else 0
event_level = int(sys.argv[4]) if len(sys.argv) > 4 else 1
weather_code = int(sys.argv[5]) if len(sys.argv) > 5 else 0
vehicle_count = int(sys.argv[6]) if len(sys.argv) > 6 else 100

row = pd.DataFrame([{
    "location": location,
    "hour": hour,
    "weekend": weekend,
    "event_level": event_level,
    "weather_code": weather_code,
    "vehicle_count": vehicle_count
}])

model = joblib.load(MODEL)
score = float(model.predict(row)[0])
print(f"Predicted crowd density: {max(0, min(1, score)):.2f}")
