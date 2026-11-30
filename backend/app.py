
from flask import Flask, jsonify, request
from flask_cors import CORS
import json
import os
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
DATA_DIR = os.path.join(PROJECT_DIR, "data")

METRICS_PATH = os.path.join(ARTIFACT_DIR, "metrics.json")
PREDICTIONS_PATH = os.path.join(
    ARTIFACT_DIR, "validation_predictions.csv"
)
TRAIN_CSV_PATH = os.path.join(DATA_DIR, "train.csv")


def load_predictions():
    if not os.path.exists(PREDICTIONS_PATH):
        raise FileNotFoundError(
            f"Validation predictions not found: {PREDICTIONS_PATH}"
        )

    df = pd.read_csv(PREDICTIONS_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@app.route("/api/stores", methods=["GET"])
def get_stores():
    try:
        raw = pd.read_csv(
            TRAIN_CSV_PATH,
            usecols=["Store", "Dept"]
        )

        predictions = load_predictions()

        return jsonify({
            "stores": sorted(raw["Store"].dropna().astype(int).unique().tolist()),
            "departments": sorted(predictions["Dept"].dropna().astype(int).unique().tolist()),
            "store_selection_supported": False
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    try:
        if not os.path.exists(METRICS_PATH):
            return jsonify({"error": "metrics.json not found"}), 404

        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)

        return jsonify(metrics)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}

        dept_id = int(data.get("dept_id", 1))
        model_name = data.get("model_name", "SARIMA")

        predictions = load_predictions()

        model_columns = [
            "Seasonal Naive",
            "Random Forest",
            "XGBoost",
            "LSTM",
            "SARIMA"
        ]

        if model_name not in model_columns:
            return jsonify({
                "error": f"Unknown model: {model_name}",
                "available_models": model_columns
            }), 400

        filtered = predictions[
            predictions["Dept"] == dept_id
        ].sort_values("Date")

        if filtered.empty:
            return jsonify({
                "error": f"No validation predictions available for department {dept_id}"
            }), 404

        # Exclude rows where the selected model has no prediction.
        filtered = filtered.dropna(
            subset=[model_name, "Actual"]
        )

        if filtered.empty:
            return jsonify({
                "error": f"No usable {model_name} predictions for department {dept_id}"
            }), 404

        dates = filtered["Date"].dt.strftime(
            "%Y-%m-%d"
        ).tolist()

        actual_sales = filtered["Actual"].astype(float).tolist()
        predicted_sales = filtered[model_name].astype(float).tolist()

        avg_actual = float(np.mean(actual_sales))
        avg_predicted = float(np.mean(predicted_sales))

        if avg_actual != 0:
            pct_change = (
                (avg_predicted - avg_actual) / abs(avg_actual)
            ) * 100
        else:
            pct_change = 0

        recommendation = (
            "Historical validation comparison only. "
            "This is not a live future-demand or inventory forecast. "
        )

        if pct_change > 5:
            recommendation += (
                f"{model_name} predictions are on average "
                f"{pct_change:.1f}% above actual sales."
            )
        elif pct_change < -5:
            recommendation += (
                f"{model_name} predictions are on average "
                f"{abs(pct_change):.1f}% below actual sales."
            )
        else:
            recommendation += (
                "Average predictions are within 5% of actual sales."
            )

        return jsonify({
            "department": dept_id,
            "model": model_name,
            "dates": dates,
            "actual": actual_sales,
            "predicted": predicted_sales,
            "recommendation": recommendation,
            "forecast_type": "Historical validation predictions",
            "forecast_level": "Department-week aggregated across all stores"
        })

    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(port=5000, debug=True)
