from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

# Get base directory (absolute path)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Flask app with explicit template & static paths
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load ML model and encoder
model = pickle.load(open(os.path.join(BASE_DIR, "crop_model.pkl"), "rb"))
encoder = pickle.load(open(os.path.join(BASE_DIR, "label_encoder.pkl"), "rb"))

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    N = float(request.form["N"])
    P = float(request.form["P"])
    K = float(request.form["K"])
    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])
    ph = float(request.form["ph"])
    rainfall = float(request.form["rainfall"])

    input_df = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    )

    prediction = model.predict(input_df)
    crop = encoder.inverse_transform(prediction)[0]

    return render_template("result.html", crop=crop)

# Run app
if __name__ == "__main__":
    app.run(debug=True, port=5001)
