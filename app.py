from flask import Flask, render_template, request
import json
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import matplotlib.pyplot as plt

app = Flask(__name__)

# -----------------------------
# Load preprocessing
# -----------------------------
imputer = joblib.load("model/imputer.pkl")
scaler = joblib.load("model/scaler.pkl")

# -----------------------------
# Load models
# -----------------------------
models = {
    "xgb": joblib.load("model/xgb_model.pkl"),
    "lr": joblib.load("model/lr_model.pkl"),
    "rf": joblib.load("model/rf_model.pkl")
}

model_names = {
    "xgb": "XGBoost",
    "lr": "Logistic Regression",
    "rf": "Random Forest"
}

# Model-specific thresholds (IMPORTANT)
THRESHOLDS = {
    "xgb": 0.5,
    "lr": 0.50,
    "rf": 0.5
}

FEATURE_COLS = ["HR", "SpO2", "SDNN", "RMSSD"]

# -----------------------------
# Helpers
# -----------------------------
def load_uploaded_file(file):
    name = file.filename.lower()

    if name.endswith(".json"):
        data = json.load(file)
        df = pd.DataFrame(data)
    elif name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        raise ValueError("Only JSON or CSV allowed")

    missing = set(FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df[FEATURE_COLS]

def load_demo(path):
    with open(path) as f:
        data = json.load(f)
    return pd.DataFrame(data)[FEATURE_COLS]

def generate_plots(df, y_prob, y_pred):
    t = np.arange(len(df))

    # HR vs Time
    plt.figure(figsize=(10,3))
    plt.plot(t, df["HR"])
    plt.scatter(t[y_pred==1], df["HR"][y_pred==1], c="red", s=12)
    plt.xlabel("Time (minutes)")
    plt.ylabel("HR (bpm)")
    plt.title("Heart Rate vs Time")
    plt.tight_layout()
    plt.savefig("static/hr_plot.png")
    plt.close()

    # SpO2 vs Time
    plt.figure(figsize=(10,3))
    plt.plot(t, df["SpO2"])
    plt.scatter(t[y_pred==1], df["SpO2"][y_pred==1], c="red", s=12)
    plt.xlabel("Time (minutes)")
    plt.ylabel("SpO₂ (%)")
    plt.title("SpO₂ vs Time")
    plt.tight_layout()
    plt.savefig("static/spo2_plot.png")
    plt.close()

    # Probability vs Time
    plt.figure(figsize=(10,3))
    plt.plot(t, y_prob)
    plt.axhline(0.5, linestyle="--")
    plt.scatter(t[y_pred==1], y_prob[y_pred==1], c="red", s=12)
    plt.xlabel("Time (minutes)")
    plt.ylabel("Probability")
    plt.title("Apnea Probability vs Time")
    plt.tight_layout()
    plt.savefig("static/prob_plot.png")
    plt.close()

    # Cumulative burden
    plt.figure(figsize=(10,3))
    plt.plot(t, np.cumsum(y_pred), color="purple")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Cumulative Apnea Minutes")
    plt.title("Cumulative Apnea Burden")
    plt.tight_layout()
    plt.savefig("static/burden_plot.png")
    plt.close()

# -----------------------------
# Route
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        model_key = request.form["model"]
        demo_type = request.form.get("demo_type")

        try:
            # Load data
            if demo_type == "normal":
                df = load_demo("demo_data/sleep_normal_8hr_minute.json")
            elif demo_type == "apnea":
                df = load_demo("demo_data/sleep_apnea_8hr_minute.json")
            else:
                file = request.files["file"]
                df = load_uploaded_file(file)

            # Preprocess
            X = scaler.transform(imputer.transform(df.values))

            # Predict probabilities
            model = models[model_key]
            if model_key == "xgb":
                y_prob = model.predict(xgb.DMatrix(X))
            else:
                y_prob = model.predict_proba(X)[:, 1]

            # Thresholding (model-specific)
            thr = THRESHOLDS[model_key]
            y_pred = (y_prob >= thr).astype(int)

            apnea_ratio = float(np.mean(y_pred))

            # Risk
            if apnea_ratio > 0.30:
                risk = "HIGH"
            elif apnea_ratio > 0.15:
                risk = "MODERATE"
            else:
                risk = "LOW"

            # Probability statistics (DIFFERENT PER MODEL)
            prob_stats = {
                "mean": round(float(np.mean(y_prob)), 3),
                "max": round(float(np.max(y_prob)), 3),
                "std": round(float(np.std(y_prob)), 3),
                "threshold": thr
            }

            # Plots
            generate_plots(df, y_prob, y_pred)

            return render_template(
                "result.html",
                model=model_names[model_key],
                total=len(y_pred),
                apnea_events=int(y_pred.sum()),
                apnea_ratio=round(apnea_ratio * 100, 2),
                risk=risk,
                prob_stats=prob_stats
            )

        except Exception as e:
            return f"Error: {e}"

    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

