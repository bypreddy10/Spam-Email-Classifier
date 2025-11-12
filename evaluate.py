from joblib import load
import sys

MODEL_PATH = "models/spam_model.pkl"

def predict(text):
    model = load(MODEL_PATH)
    return model.predict([text])[0]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py \"Your message text here\"")
        sys.exit(1)
    text = sys.argv[1]
    print(predict(text))
