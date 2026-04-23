from flask import Flask, render_template, request
import joblib
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

def ensure_nltk_resources():
    for pkg in ("stopwords", "wordnet"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg)

def clean_text(text, stop_words, lemmatizer):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

# Load model & vectorizer
svm_model = joblib.load(
    r"C:\Users\Nikita Dhotre\PycharmProjects\PythonProject4\Models\svm_model.pkl"
)
tfidf = joblib.load(
    r"C:\Users\Nikita Dhotre\PycharmProjects\PythonProject4\Models\vectorizer.pkl"
)

# NLP helpers
ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        review = request.form["review"]

        cleaned = clean_text(review, STOP_WORDS, LEMMATIZER)
        tfidf_vec = tfidf.transform([cleaned])

        pred = svm_model.predict(tfidf_vec)[0]

        if pred == 0:
            prediction = "✅ Genuine SMS"
        else:
            prediction = "❌ Fake SMS"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)