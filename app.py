from flask import Flask, request, jsonify
from src.predict import predict

app = Flask(__name__)

@app.route("/")
def home():
    return "Disease Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.json["features"]
    result = predict(data)
    return jsonify({"prediction": int(result[0])})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)