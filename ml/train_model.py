"""
Train crowd-density prediction models.

Input: data/crowd_density.csv
Output: ml/crowd_density_model.joblib and ml/model_metrics.json

The dataset is a small demonstration dataset, not live traffic data.
"""
from pathlib import Path
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "crowd_density.csv"
MODEL = Path(__file__).resolve().parent / "crowd_density_model.joblib"
METRICS = Path(__file__).resolve().parent / "model_metrics.json"

df = pd.read_csv(DATA)
target = "crowd_density"
X = df.drop(columns=[target])
y = df[target]

categorical = ["location"]
numeric = [c for c in X.columns if c not in categorical]
preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", "passthrough", numeric)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=250, random_state=42, min_samples_leaf=2
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
    )
}

results = {}
best_name, best_pipe, best_rmse = None, None, float("inf")

for name, model in models.items():
    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    results[name] = {
        "MAE": round(mean_absolute_error(y_test, pred), 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2_score(y_test, pred), 4)
    }
    if rmse < best_rmse:
        best_name, best_pipe, best_rmse = name, pipe, rmse

joblib.dump(best_pipe, MODEL)
METRICS.write_text(json.dumps({
    "best_model": best_name,
    "metrics": results,
    "note": "Demo dataset; metrics are illustrative and should not be treated as live traffic accuracy."
}, indent=2))

print(f"Best model: {best_name}")
print(json.dumps(results, indent=2))
print(f"Saved: {MODEL}")
