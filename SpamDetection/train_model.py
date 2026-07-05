"""
train_model.py
----------------
Trains a spam-detection model on the SMS Spam Collection dataset.

Pipeline:
    1. Load dataset (dataset/spam.csv)
    2. Clean text (lowercase, remove punctuation/numbers, remove stopwords)
    3. Tokenize
    4. Vectorize with TF-IDF
    5. Train a Multinomial Naive Bayes classifier
    6. Evaluate accuracy / precision / recall / F1
    7. Save model.pkl and vectorizer.pkl
"""

import re
import string
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------------------------------------------------------------------------
# 1. Stopwords (NLTK, with an offline fallback so this script never breaks
#    a fresh machine that hasn't downloaded the NLTK corpora yet)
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
    # Fallback list used only if NLTK / its data is unavailable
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


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/digits, remove stopwords, tokenize."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)                      # remove numbers
    tokens = text.split()                                 # tokenization
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)


def main():
    # -----------------------------------------------------------------
    # 2. Load dataset
    # -----------------------------------------------------------------
    df = pd.read_csv("dataset/spam.csv", encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "text"]
    df.dropna(inplace=True)

    print(f"Loaded {len(df)} messages "
          f"({(df['label'] == 'spam').sum()} spam / {(df['label'] == 'ham').sum()} ham)")

    # -----------------------------------------------------------------
    # 3. Clean text
    # -----------------------------------------------------------------
    df["clean_text"] = df["text"].apply(clean_text)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    # -----------------------------------------------------------------
    # 4. Train / test split
    # -----------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )

    # -----------------------------------------------------------------
    # 5. TF-IDF Vectorization
    # -----------------------------------------------------------------
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # -----------------------------------------------------------------
    # 6. Train Multinomial Naive Bayes
    # -----------------------------------------------------------------
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    # -----------------------------------------------------------------
    # 7. Evaluate
    # -----------------------------------------------------------------
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # -----------------------------------------------------------------
    # 8. Save model + vectorizer
    # -----------------------------------------------------------------
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("\nSaved model.pkl and vectorizer.pkl successfully.")


if __name__ == "__main__":
    main()
