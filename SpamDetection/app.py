"""
app.py
------
Flask backend for the AI Spam Detection System.
Loads the trained model + TF-IDF vectorizer and exposes a JSON prediction API.
"""

import os
import re
import string
import pickle

from flask import Flask, request, jsonify, render_template

# ---------------------------------------------------------------------------
# Stopwords (must match the exact logic used in train_model.py)
# ---------------------------------------------------------------------------
try:
    import nltk
    from nltk.corpus import stopwords

    try:
        STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
        "or", "because", "as", "until", "while", "of", "at", "by", "for",
        "with", "about", "against", "between", "into", "through", "during",
        "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why", "how",
        "all", "any", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "so",
        "than", "too", "very", "s", "t", "can", "will", "just", "don",
        "should", "now",
    }

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")

model = None
vectorizer = None
load_error = None

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
except Exception as e:
    load_error = str(e)


def clean_text(text: str) -> str:
    """Same cleaning pipeline used during training."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None or vectorizer is None:
        return jsonify({
            "error": f"Model not loaded on server: {load_error}"
        }), 500

    data = request.get_json(silent=True) or {}
    message = data.get("message", "")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Please provide a non-empty 'message' string."}), 400

    if len(message) > 5000:
        return jsonify({"error": "Message is too long (max 5000 characters)."}), 400

    cleaned = clean_text(message)

    if not cleaned:
        return jsonify({"error": "Message does not contain enough analyzable text."}), 400

    try:
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        confidence = float(max(proba)) * 100
        label = "Spam" if prediction == 1 else "Not Spam"

        return jsonify({
            "prediction": label,
            "is_spam": bool(prediction == 1),
            "confidence": round(confidence, 2),
            "spam_probability": round(float(proba[1]) * 100, 2),
            "ham_probability": round(float(proba[0]) * 100, 2),
        })
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/health")
def health():
    return jsonify({
        "status": "ok" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
