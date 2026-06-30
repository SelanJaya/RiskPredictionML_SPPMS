from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

model = joblib.load("xgboost_risk_model_new.pkl")

@app.route("/")
def home():
    return "SPMMS ML API Running 🚀"

@app.route("/predict",methods=["POST"])

def predict():
     data = request.get_json()

     features = [[
         data["completion_rate"],
             data["overdue_percentage"],
             data["rejection_rate"],
             data["avg_story_points"],
             data["project_duration_days"],
             data["total_story_points"]
         ]]

     prediction = model.predict(features)[0]

     return  jsonify({
        "riskScore": round(float(prediction), 2)
     })

# Batch prediction
@app.route("/predict-batch", methods=["POST"])
def predict_batch():

    projects = request.get_json()

    features = []

    for project in projects:
        features.append([
            project["completionRate"],
            project["overduePercentage"],
            project["rejectionRate"],
            project["avgStoryPoints"],
            project["projectDurationDays"],
            project["total_story_points"]
        ])

    print(features)
    predictions = model.predict(features)
    print("risk score", predictions)
    results = []

    for project, prediction in zip(projects, predictions):
        results.append({
            "projectId": project["projectId"],
            "riskScore": round(float(prediction), 2)
        })

    print(results)
    return jsonify(results)

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
