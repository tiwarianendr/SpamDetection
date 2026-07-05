# Signal — AI Spam Detection System

A full-stack web application that classifies SMS/email text as **Spam** or **Not Spam**
using a TF‑IDF + Multinomial Naive Bayes machine learning pipeline, served through a
Flask API with a dark, modern frontend.

![status](https://img.shields.io/badge/status-ready--to--deploy-4fd1c5)

---

## ✨ Features

**Frontend**
- Dark, AI-inspired landing page with a terminal-style "scanner" console
- Live character counter (5,000 char limit)
- Scan-line loading animation while a prediction is in flight
- Result card with confidence gauge, spam/ham probability breakdown
- Spam shown in red, Not Spam shown in green
- Copy result to clipboard
- Prediction history stored in the browser's Local Storage (no server-side storage)
- "How it works" and "About" sections, contact footer
- Fully responsive (desktop → mobile)

**Backend**
- Flask REST API (`/predict`, `/health`)
- Loads `model.pkl` and `vectorizer.pkl` once at startup
- Validates input (empty, too long, non-string)
- Returns JSON with label, confidence, and full probability breakdown
- Graceful error handling — never crashes on bad input

**Machine Learning**
- Text cleaning: lowercasing, URL/punctuation/digit removal, stopword removal, tokenization
- TF‑IDF vectorization (uni + bi-grams, 3000 features)
- Multinomial Naive Bayes classifier
- Accuracy / precision / recall / F1 evaluation printed on training

---

## 📁 Project Structure

```
SpamDetection/
│
├── app.py                 # Flask backend (API + page routes)
├── train_model.py         # ML training pipeline
├── model.pkl              # Trained Naive Bayes model
├── vectorizer.pkl         # Fitted TF-IDF vectorizer
├── requirements.txt       # Python dependencies
├── Procfile                # Process command for Render/Heroku-style deploys
├── README.md
├── dataset/
│   └── spam.csv           # Training data (label, text)
├── templates/
│   └── index.html         # Frontend markup
└── static/
    ├── style.css           # Dark UI styling
    └── script.js           # Scanner logic, history, API calls
```

---

## ⚠️ About the dataset

This repo ships with `dataset/spam.csv`, a **synthetically generated dataset** built from
common real-world spam patterns (prize scams, phishing links, loan offers, delivery
scams) mixed with everyday conversational messages. It was generated this way because
the sandbox used to build this project has no internet access and could not download
the original file from Kaggle.

**For production-grade accuracy, swap in the real dataset:**

1. Download the "SMS Spam Collection Dataset" from Kaggle:
   `https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset`
2. Replace `dataset/spam.csv` with the downloaded `spam.csv`
   (columns must be `v1` = label [`ham`/`spam`], `v2` = message text)
3. Re-run `python train_model.py` to retrain on the real data

The pipeline, Flask app, and frontend all work unchanged either way.

---

## 🚀 Getting Started Locally

### 1. Clone and set up a virtual environment

```bash
git clone <your-repo-url>
cd SpamDetection
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Re)train the model — optional, model.pkl is already included

```bash
python train_model.py
```

This prints accuracy/precision/recall/F1 and writes `model.pkl` + `vectorizer.pkl`.

### 4. Run the app

```bash
python app.py
```

Visit **http://127.0.0.1:5000** in your browser.

---

## 🔌 API Reference

### `POST /predict`

**Request body**
```json
{ "message": "Congratulations! You've WON a $1000 gift card. Click here to claim!" }
```

**Response `200`**
```json
{
  "prediction": "Spam",
  "is_spam": true,
  "confidence": 97.92,
  "spam_probability": 97.92,
  "ham_probability": 2.08
}
```

**Response `400`** (empty / invalid / too-long input)
```json
{ "error": "Please provide a non-empty 'message' string." }
```

### `GET /health`
```json
{ "status": "ok", "model_loaded": true }
```

---

## ☁️ Deploying to Render

1. **Push this project to GitHub** (see below).
2. Go to [render.com](https://render.com) → **New +** → **Web Service**.
3. Connect your GitHub repo.
4. Configure the service:
   | Setting | Value |
   |---|---|
   | **Environment** | Python 3 |
   | **Build Command** | `pip install -r requirements.txt` |
   | **Start Command** | `gunicorn app:app` |
5. Click **Create Web Service**. Render will install dependencies and deploy.
6. Once live, Render gives you a public URL like `https://your-app-name.onrender.com`.

> The included `Procfile` (`web: gunicorn app:app`) also makes this project deployable
> as-is on Heroku or any Procfile-based platform.

---

## 📤 Pushing to GitHub

```bash
cd SpamDetection
git init
git add .
git commit -m "Initial commit: AI Spam Detection System"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## 🧪 Manual Test Cases

| Message | Expected |
|---|---|
| "Congratulations! You've WON a $1000 gift card. Click here to claim now!" | Spam |
| "Hey, are we still on for lunch tomorrow at noon?" | Not Spam |
| "URGENT: Your account will be suspended. Verify now at secure-verify.com" | Spam |
| "Thanks for the notes yesterday, really helpful!" | Not Spam |
| "" (empty) | 400 error, handled gracefully in the UI |

---

## 🛠 Tech Stack

- **Frontend:** HTML5, CSS3, vanilla JavaScript
- **Backend:** Python, Flask, Gunicorn
- **ML:** scikit-learn, pandas, NumPy, NLTK, TF‑IDF, Multinomial Naive Bayes

---

## 📄 License

This project is provided as-is for educational and demonstration purposes.
