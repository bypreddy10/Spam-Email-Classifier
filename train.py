import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
# from sklearn.naive_bayes import MultinomialNB  # alt model
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from joblib import dump
import os

DATA_PATH = "data/train.csv"
MODEL_PATH = "models/spam_model.pkl"
os.makedirs("models", exist_ok=True)

def load_data():
    # Robust CSV loading to handle minor formatting issues
    df = pd.read_csv(
        DATA_PATH,
        sep=",",
        encoding="utf-8",
        on_bad_lines="skip"
    )
    # Ensure required columns exist
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must have header with columns: text,label")
    df = df.dropna(subset=["text", "label"]).copy()
    return df["text"].astype(str), df["label"].astype(str)

def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1,2),
            min_df=2
        )),
        ("clf", LinearSVC())   # swap to MultinomialNB() if you prefer NB
    ])

if __name__ == "__main__":
    X, y = load_data()
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_val)
    print(classification_report(y_val, preds, digits=3))

    dump(pipe, MODEL_PATH)
    print(f"Saved model → {MODEL_PATH}")
