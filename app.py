from pathlib import Path
import heapq
import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "ml" / "crowd_density_model.joblib"


def load_or_train_model():
    """Load the bundled model; retrain automatically if its sklearn format is incompatible.

    This keeps the project runnable across supported scikit-learn versions without
    requiring the user to manually repair a serialized model.
    """
    try:
        return joblib.load(MODEL_PATH)
    except Exception as load_error:
        print(f"Bundled model could not be loaded ({type(load_error).__name__}: {load_error}).")
        print("Retraining the demo crowd-density model with the installed scikit-learn version...")

        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder

        data_path = ROOT / "data" / "crowd_density.csv"
        df = pd.read_csv(data_path)
        X = df.drop(columns=["crowd_density"])
        y = df["crowd_density"]

        categorical = ["location"]
        numeric = [c for c in X.columns if c not in categorical]
        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric),
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        candidates = {
            "Random Forest": RandomForestRegressor(
                n_estimators=250, random_state=42, min_samples_leaf=2
            ),
            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
            ),
        }

        best_pipe = None
        best_rmse = float("inf")
        for model in candidates.values():
            pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            rmse = float(((pred - y_test.to_numpy()) ** 2).mean() ** 0.5)
            if rmse < best_rmse:
                best_rmse = rmse
                best_pipe = pipe

        joblib.dump(best_pipe, MODEL_PATH)
        print(f"Model retrained and saved to {MODEL_PATH}")
        return best_pipe


MODEL = load_or_train_model()

LOCATIONS = {
    "Delhi": (28.6139, 77.2090), "Mumbai": (19.0760, 72.8777),
    "Jaipur": (26.9124, 75.7873), "Agra": (27.1767, 78.0081),
    "Hyderabad": (17.3850, 78.4867), "Bengaluru": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707), "Kolkata": (22.5726, 88.3639),
    "Goa": (15.2993, 74.1240), "Varanasi": (25.3176, 82.9739),
    "Puri": (19.8135, 85.8312), "Amritsar": (31.6340, 74.8723),
    "Kochi": (9.9312, 76.2673), "Rishikesh": (30.0869, 78.2676),
    "Bhopal": (23.2599, 77.4126),
}

# Simplified demonstration road network. Values are approximate travel hours.
EDGES = [
    ("Delhi", "Agra", 4.0), ("Delhi", "Jaipur", 5.0),
    ("Delhi", "Amritsar", 6.5), ("Delhi", "Rishikesh", 5.5),
    ("Agra", "Jaipur", 4.5), ("Agra", "Bhopal", 7.5),
    ("Jaipur", "Bhopal", 9.0), ("Jaipur", "Mumbai", 10.0),
    ("Bhopal", "Mumbai", 9.0), ("Bhopal", "Hyderabad", 10.0),
    ("Mumbai", "Goa", 8.0), ("Mumbai", "Kochi", 15.0),
    ("Goa", "Kochi", 12.0), ("Hyderabad", "Bengaluru", 8.0),
    ("Hyderabad", "Chennai", 9.0), ("Hyderabad", "Kolkata", 18.0),
    ("Bengaluru", "Chennai", 6.0), ("Bengaluru", "Kochi", 9.0),
    ("Chennai", "Kolkata", 15.0), ("Kolkata", "Puri", 7.0),
    ("Kolkata", "Varanasi", 8.0), ("Varanasi", "Delhi", 12.0),
    ("Puri", "Bengaluru", 18.0),
]

GRAPH = {city: [] for city in LOCATIONS}
for a, b, hours in EDGES:
    GRAPH[a].append((b, hours))
    GRAPH[b].append((a, hours))

app = Flask(__name__, static_folder=".", static_url_path="")


def predict_density(city, hour, weekend, event_level, weather_code, vehicle_count):
    row = pd.DataFrame([{
        "location": city,
        "hour": hour,
        "weekend": weekend,
        "event_level": event_level,
        "weather_code": weather_code,
        "vehicle_count": vehicle_count,
    }])
    return max(0.0, min(1.0, float(MODEL.predict(row)[0])))


def dijkstra(source, target, densities, crowd_penalty=3.0):
    queue = [(0.0, source, [source])]
    best = {source: 0.0}
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node == target:
            return cost, path
        if cost > best.get(node, float("inf")):
            continue
        for nxt, hours in GRAPH[node]:
            # Average density of the two endpoints makes crowd affect the whole leg.
            edge_density = (densities[node] + densities[nxt]) / 2
            weight = hours + crowd_penalty * edge_density
            new_cost = cost + weight
            if new_cost < best.get(nxt, float("inf")):
                best[nxt] = new_cost
                heapq.heappush(queue, (new_cost, nxt, path + [nxt]))
    return None, []


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.post("/api/smart-route")
def smart_route():
    data = request.get_json(silent=True) or {}
    start = data.get("start", "Delhi")
    destination = data.get("destination", "Goa")
    hour = int(data.get("hour", 10))
    weekend = int(data.get("weekend", 0))
    event_level = int(data.get("event_level", 1))
    weather_code = int(data.get("weather_code", 0))
    vehicle_count = int(data.get("vehicle_count", 100))

    if start not in LOCATIONS or destination not in LOCATIONS:
        return jsonify({"error": "Please choose valid Indian destinations."}), 400
    if start == destination:
        return jsonify({"error": "Start and destination must be different."}), 400

    densities = {
        city: predict_density(city, hour, weekend, event_level, weather_code, vehicle_count)
        for city in LOCATIONS
    }
    cost, route = dijkstra(start, destination, densities)
    if not route:
        return jsonify({"error": "No route is available between these destinations."}), 400

    direct_hours = sum(
        hours for a, b, hours in EDGES
        if (a == start and b == destination) or (a == destination and b == start)
    )
    route_hours = 0.0
    for a, b in zip(route, route[1:]):
        route_hours += next(h for x, y, h in EDGES if {x, y} == {a, b})

    avg_density = sum(densities[c] for c in route) / len(route)
    return jsonify({
        "route": route,
        "predicted_density": round(densities[destination], 3),
        "route_average_density": round(avg_density, 3),
        "crowd_level": "Low" if avg_density < 0.4 else "Moderate" if avg_density < 0.7 else "High",
        "route_hours": round(route_hours, 1),
        "direct_hours": round(direct_hours, 1) if direct_hours else None,
        "crowd_aware_cost": round(cost, 2),
        "city_densities": {k: round(v, 3) for k, v in densities.items()},
    })


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_PATH.name})


if __name__ == "__main__":
    app.run(debug=True)
