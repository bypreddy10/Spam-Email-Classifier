from flask import Flask, render_template, request
from joblib import load
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "spam_model.pkl")

app = Flask(__name__)

def load_model_if_available():
    try:
        if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
            return load(MODEL_PATH)
        else:
            print("Model not available: file missing or empty.")
            return None
    except Exception as e:
        # Keep the app running even if the model can't be loaded
        print(f"Failed to load model: {e}")
        return None

model = load_model_if_available()

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    text = ""
    if request.method == "POST":
        text = request.form.get("message", "")
        if text.strip():
            if model is None:
                error = "Model not available. Please run train.py to create models/spam_model.pkl."
            else:
                try:
                    label = model.predict([text])[0]
                    result = "Spam" if str(label).lower() == "spam" else "Not Spam"
                except Exception as e:
                    error = f"Prediction failed: {e}"
    return render_template("index.html", result=result, text=text, error=error)

if __name__ == "__main__":
    app.run(debug=True)
