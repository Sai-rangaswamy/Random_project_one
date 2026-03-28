from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    exp = data["experience"]
    job = data["job"]
    size = data["company_size"]
    location = data["location"]

    # Encode inputs
    exp = encoders["experience_level"].transform([exp])[0]
    job = encoders["job_title"].transform([job])[0]
    size = encoders["company_size"].transform([size])[0]
    location = encoders["employee_residence"].transform([location])[0]

    features = np.array([[exp, job, size, location]])

    prediction = model.predict(features)

    return jsonify({"salary": int(prediction[0])})

if __name__ == "__main__":
    app.run(debug=True)