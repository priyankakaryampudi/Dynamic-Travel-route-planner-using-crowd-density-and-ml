# Dynamic Travel Route Planner Using Crowd Density

This version intentionally preserves the **original website interface, destination cards, images, navigation, and red crowd-density heatmap**. The additions are limited to the missing functional layer: an ML-powered crowd prediction API and a crowd-aware Dijkstra route recommendation panel.

## Tech Stack

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- HTML5
- CSS3
- JavaScript
- Dijkstra's Algorithm
- Machine Learning

## Run in VS Code

From this folder:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

If your C: drive is full, use the G: virtual environment you already created:

```powershell
G:\SmartRoute-Environment\Scripts\python.exe -m pip install -r requirements.txt
G:\SmartRoute-Environment\Scripts\python.exe app.py
```

## What was added

- Flask backend
- Existing trained Gradient Boosting model used for prediction
- Crowd-aware Dijkstra route optimisation
- Small Smart Route Planner section matching the original black/orange design
- Route prediction uses hour, weekday/weekend, event intensity, weather and vehicle count

## What was deliberately kept

- Original navigation and pages
- Original destination photography and cards
- Original styling and black/orange visual identity
- Original heatmap page and its **red crowd-density visualization**
- Existing project content and supporting pages

## Scope

The dataset and road graph are demonstration data. Crowd predictions are not live traffic information, and the route graph is a simplified demonstration network rather than real road navigation.
