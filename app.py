import re
import streamlit as st
import joblib
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
# model_loading

model = joblib.load(r"C:\Users\Nikita Dhotre\PycharmProjects\PythonProject4\Models\svm_model.pkl")
tfidf = joblib.load(r"C:\Users\Nikita Dhotre\PycharmProjects\PythonProject4\Models\vectorizer.pkl")


def clean_text(text: str, stop_words, lemmatizer):
    text = text.lower()  # Lowercasing
    text = re.sub(r'[^a-z\s]', '', text)  # Remove punctuation, numbers
    tokens = text.split()  # Tokenization
    tokens = [word for word in tokens if word not in stop_words]  # Stopword removal
    tokens = [lemmatizer.lemmatize(word) for word in tokens]  # Lemmatization
    return " ".join(tokens)


st.title("Fake SMS Detection")
st.write("Enter sms context to check SPAM or Not SPAM")

review = st.text_area("Enter SMS")

if st.button("classify"):
    if review.strip() == "":
        st.warning("Please enter some SMS.")
    else:
        # Apply the same preprocessing as training
        cleaned = clean_text(review, STOP_WORDS, LEMMATIZER)

        # TF-IDF vector (5000 features)
        tfidf_vec = tfidf.transform([cleaned]).toarray()
        # input_text=np.array(tfidf_vec)
        prediction = model.predict(tfidf_vec)[0]

        if prediction == 1:
            st.error("This SMS seems *Spam*.")
        else:
            st.success("This SMS seems *Not spam*.")
