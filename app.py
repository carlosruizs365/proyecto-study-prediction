from flask import Flask, request, jsonify
import joblib
import pandas as pd
import json
import os

# Load model
model = joblib.load("model.pkl")

# Load encoder columns
with open("encoder_columns.json", "r") as f:
    encoder_columns = json.load(f)

app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return "API funcionando correctamente"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    df = pd.DataFrame([data])
    df = pd.get_dummies(df, drop_first=True)
    df = df.reindex(columns=encoder_columns, fill_value=0)
    prediction = model.predict(df)[0]
    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )

