from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import joblib
import tensorflow as tf
import numpy as np
import json
import os

app = Flask(__name__)
CORS(app)


# LOAD DATASET
df = pd.read_csv("data/student_habits.csv")
df = df.dropna()


# LOAD MODELS
reg_model = tf.keras.models.load_model("artifacts/model.keras")
class_model = tf.keras.models.load_model("artifacts/model_class.keras")

# LOAD ARTIFACTS

scaler_X = joblib.load("artifacts/scaler_X.pkl")
scaler_y = joblib.load("artifacts/scaler_y.pkl")

le_gender = joblib.load("artifacts/le_gender.pkl")
le_major  = joblib.load("artifacts/le_major.pkl")
le_job    = joblib.load("artifacts/le_job.pkl")



X_cols = [
    "study_hours_per_day",
    "sleep_hours",
    "attendance_percentage",
    "social_media_hours",
    "netflix_hours",
    "exercise_frequency",
    "mental_health_rating",
    "stress_level",
    "gender",
    "major",
    "part_time_job"
]


# HOME
@app.route("/")
def home():
    return "AI Education Intelligence API running!!!"

# OVERVIEW
@app.route("/api/overview")
def overview():
    return jsonify({
        "rows":             int(df.shape[0]),
        "columns":          int(df.shape[1]),
        "column_names":     list(df.columns),
        "avg_exam_score":   round(df["exam_score"].mean(), 2),
        "avg_sleep_hours":  round(df["sleep_hours"].mean(), 2),
        "avg_study_hours":  round(df["study_hours_per_day"].mean(), 2),
        "avg_attendance":   round(df["attendance_percentage"].mean(), 2),
        "avg_stress":       round(df["stress_level"].mean(), 2),
        "avg_social_media": round(df["social_media_hours"].mean(), 2),
        "missing_values":   df.isnull().sum().to_dict(),
        "options": {
            "gender":       le_gender.classes_.tolist(),
            "major":        le_major.classes_.tolist(),
            "part_time_job": le_job.classes_.tolist()
        }
    })

# CHARTS

@app.route("/api/charts")
def charts():

    bins = [50, 60, 70, 80, 90, 100]
    score_distribution = pd.cut(
        df["exam_score"], bins=bins
    ).value_counts().sort_index()

    correlations = (
        df.corr(numeric_only=True)["exam_score"]
        .drop("exam_score")
        .sort_values(ascending=False)
    )

    return jsonify({

        "hero_stats": {
            "students":  int(df.shape[0]),
            "features":  len(X_cols),
            "avg_score": round(df["exam_score"].mean(), 2),
            "avg_sleep": round(df["sleep_hours"].mean(), 2)
        },

        "behavior_metrics": {
            "labels": ["Study", "Sleep", "Attendance", "Exercise", "Mental Health"],
            "values": [
                round(df["study_hours_per_day"].mean(), 2),
                round(df["sleep_hours"].mean(), 2),
                round(df["attendance_percentage"].mean(), 2),
                round(df["exercise_frequency"].mean(), 2),
                round(df["mental_health_rating"].mean(), 2)
            ]
        },

        "score_distribution": {
            "labels": [str(x) for x in score_distribution.index],
            "values": score_distribution.values.tolist()
        },

        "gender_counts": {
            "labels": df["gender"].astype(str).value_counts().index.tolist(),
            "values": df["gender"].astype(str).value_counts().values.tolist()
        },

        "major_counts": {
            "labels": df["major"].astype(str).value_counts().index.tolist(),
            "values": df["major"].astype(str).value_counts().values.tolist()
        },

        "study_vs_score": [
            {"x": float(x), "y": float(y)}
            for x, y in zip(df["study_hours_per_day"], df["exam_score"])
        ],

        "sleep_vs_score": [
            {"x": float(x), "y": float(y)}
            for x, y in zip(df["sleep_hours"], df["exam_score"])
        ],

        "stress_vs_score": [
            {"x": float(x), "y": float(y)}
            for x, y in zip(df["stress_level"], df["exam_score"])
        ],

        "top_correlations": {
            "labels": correlations.index.tolist()[:6],
            "values": [round(float(v), 2) for v in correlations.values.tolist()[:6]]
        },

        "ai_insights": [
            "Students with consistent study habits achieve significantly higher academic performance.",
            "Lower sleep duration is associated with increased score volatility and weaker consistency.",
            "Attendance percentage shows one of the strongest positive correlations with exam success.",
            "Higher stress levels negatively impact overall prediction confidence and exam outcomes.",
            "Balanced lifestyle patterns lead to more stable academic performance predictions."
        ]
    })


# MODEL METRIKE generirano u  notebooku

@app.route("/api/model_metrics")
def model_metrics():
    metrics_path = "artifacts/metrics.json"
    if not os.path.exists(metrics_path):
        return jsonify({
            "error": "metrics.json ne postoji. Pokreni student.ipynb do kraja da se generiraju metrike."
        }), 404
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return jsonify(metrics)

# ZAJEDNIČKA VALIDACIJA ULAZA


def build_model_input(data):
    """Provjerava i priprema ulazne podatke na isti nacin kao notebook."""

    missing = [field for field in X_cols if field not in data]
    if missing:
        return None, f"Nedostaju polja: {', '.join(missing)}"

    try:
        input_data = {
            "study_hours_per_day":  float(data["study_hours_per_day"]),
            "sleep_hours":          float(data["sleep_hours"]),
            "attendance_percentage": float(data["attendance_percentage"]),
            "social_media_hours":   float(data["social_media_hours"]),
            "netflix_hours":        float(data["netflix_hours"]),
            "exercise_frequency":   float(data["exercise_frequency"]),
            "mental_health_rating": float(data["mental_health_rating"]),
            "stress_level":         float(data["stress_level"]),
            "gender":      le_gender.transform([data["gender"]])[0],
            "major":       le_major.transform([data["major"]])[0],
            "part_time_job": le_job.transform([data["part_time_job"]])[0]
        }
    except ValueError as e:
        return None, f"Neispravna vrijednost: {e}"

    input_df = pd.DataFrame([input_data])
    input_df = input_df[X_cols]

    return scaler_X.transform(input_df), None


# REGRESIJSKA PREDIKCIJA

@app.route("/api/predict", methods=["POST"])
def predict_score():

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Tijelo zahtjeva mora biti JSON."}), 400

    X_scaled, error = build_model_input(data)
    if error:
        return jsonify({"error": error}), 400

    try:
        prediction      = reg_model.predict(X_scaled)
        prediction_real = scaler_y.inverse_transform(prediction)
        predicted_score = float(prediction_real[0][0])

        recommendation = "Excellent academic balance detected."
        if float(data["sleep_hours"]) < 6:
            recommendation = "AI recommends increasing sleep duration to improve cognitive performance."
        elif float(data["stress_level"]) > 7:
            recommendation = "High stress levels detected. Performance stability may decrease."

        return jsonify({
            "predicted_exam_score": round(predicted_score, 2),
            "recommendation":       recommendation
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# KLASIFIKACIJA

@app.route("/api/predict_pass", methods=["POST"])
def predict_pass():

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Tijelo zahtjeva mora biti JSON."}), 400

    X_scaled, error = build_model_input(data)
    if error:
        return jsonify({"error": error}), 400

    try:
        probability = class_model.predict(X_scaled)[0][0]
        result      = 1 if probability > 0.5 else 0

        return jsonify({
            "pass":        result,
            "probability": round(float(probability), 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400



if __name__ == "__main__":
    app.run(debug=True, port=5005)
