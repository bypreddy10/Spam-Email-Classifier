# 📨 Spam Email Classifier – Machine Learning Project

A simple **Spam Email Classifier** built using **Python**, **scikit-learn**, and **Flask**.  
This project classifies emails or text messages as **Spam** or **Not Spam (Ham)** using **Natural Language Processing (NLP)** and **Machine Learning**.

---

## 📖 Table of Contents
- [About the Project](#-about-the-project)
- [Tech Stack](#-tech-stack)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Installation and Usage](#-installation-and-usage)
- [Example Predictions](#-example-predictions)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 🧠 About the Project

The **Spam Email Classifier** automatically detects whether a message is spam or not spam.  
It uses:
- **TF-IDF Vectorization** to convert text into numerical features.
- **Support Vector Machine (SVM)** or **Naive Bayes (NB)** algorithm for classification.
- A **Flask web app** to test messages through a browser.

This project demonstrates a practical use case of **NLP + ML** and is perfect for learning or showcasing in your portfolio.

---

## ⚙️ Tech Stack
- **Python 3**
- **Flask** – Web framework
- **scikit-learn** – Machine Learning
- **pandas**, **numpy** – Data handling
- **joblib** – Model saving/loading

---

## 🔍 How It Works

1. **Data Collection**  
   The model is trained on labeled text data (Spam vs. Ham) stored in `data/train.csv`.

2. **Feature Extraction**  
   Text is converted into numeric vectors using **TF-IDF Vectorizer**.

3. **Model Training**  
   A classifier (SVM or Naive Bayes) learns spam patterns from training data.

4. **Model Saving**  
   The trained model is saved as `spam_model.pkl` using `joblib`.

5. **Prediction**  
   The Flask app loads the model and predicts if the user’s input is spam or not.

---

## 📁 Project Structure
spam-email-classifier/
├── data/
│ └── train.csv
├── models/
│ └── spam_model.pkl
├── app/
│ ├── app.py
│ ├── templates/
│ │ └── index.html
│ └── static/
│ └── style.css
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md

---

## 💻 Installation and Usage

### 1️⃣ Clone this repository
```bash
git clone https://github.com/yourusername/spam-email-classifier.git
cd spam-email-classifier

Install dependencies
pip install -r requirements.txt


Add training data
text,label
"Congratulations! You won a free ticket. Call now!",spam
"Hey, are we still meeting at 3pm?",ham


Train the model
python train.py

Run the web app
python app/app.py



🧾 Example Predictions
Input Message	Output
"Congratulations! You won a free ticket!"	🟥 Spam
"Hey, call me when you’re free."	🟩 Not Spam
