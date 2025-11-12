# Spam Email Classifier (TF-IDF + SVM)

A simple, production-ready baseline for classifying messages as **spam** or **ham** using Python and scikit-learn. Includes:
- Training script
- Saved model artifact
- Flask web UI for interactive predictions

## Tech
- scikit-learn (TF-IDF + Linear SVM / Multinomial NB)
- Flask
- joblib

## Data
Place a CSV at `data/train.csv` with columns:
- `text` – the email/SMS content
- `label` – `spam` or `ham`

## Quickstart
```bash
pip install -r requirements.txt
python train.py
python app/app.py
