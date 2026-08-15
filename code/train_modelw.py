import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ------------------------------------
# Project Path
# ------------------------------------

current_file = Path(__file__).resolve()
project_folder = current_file.parent.parent

# ------------------------------------
# Load Cleaned Dataset
# ------------------------------------

data = pd.read_csv(
    project_folder / "output" / "cleaned_data.csv"
)

X = data["cleaned_text"]
y = data["label"]

# ------------------------------------
# TF-IDF
# ------------------------------------

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

print("TF-IDF Completed!")

# ------------------------------------
# Train Model
# ------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X, y)

print("Model Training Completed!")

# ------------------------------------
# Create Model Folder
# ------------------------------------

model_folder = project_folder / "model"

model_folder.mkdir(exist_ok=True)

# ------------------------------------
# Save Model
# ------------------------------------

joblib.dump(
    model,
    model_folder / "fake_news_model.pkl"
)

# ------------------------------------
# Save Vectorizer
# ------------------------------------

joblib.dump(
    vectorizer,
    model_folder / "tfidf_vectorizer.pkl"
)

print("Model Saved Successfully!")
print("Vectorizer Saved Successfully!")