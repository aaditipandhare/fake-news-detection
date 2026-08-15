import streamlit as st
import joblib
import re
from pathlib import Path

# -----------------------------
# Project Path
# -----------------------------

current_file = Path(__file__).resolve()
project_folder = current_file.parent.parent

# -----------------------------
# Load Model and Vectorizer
# -----------------------------

model = joblib.load(
    project_folder / "model" / "fake_news_model.pkl"
)

vectorizer = joblib.load(
    project_folder / "model" / "tfidf_vectorizer.pkl"
)

# -----------------------------
# Text Cleaning Function
# -----------------------------

stopwords = [
    "is", "am", "are", "the", "and", "a", "an",
    "in", "on", "of", "to", "for", "with",
    "this", "that"
]


def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)

    words = text.split()
    words = [word for word in words if word not in stopwords]

    return " ".join(words)


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰"
)

st.title("📰 AI Powered Fake News Detection")

st.write("Paste any news article below and click Predict.")

news = st.text_area("Enter News")


if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter some news.")

    else:

        # Clean input news
        clean_news = clean_text(news)

        # Convert text into TF-IDF
        vector = vectorizer.transform([clean_news])

        # Prediction
        prediction = model.predict(vector)[0]

        # Display result
        if prediction == "real":
            st.success("✅ Real News")
        else:
            st.error("❌ Fake News")


            #output command: streamlit run code/app.py 