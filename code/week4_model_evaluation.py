import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ------------------------------------
# Project Path
# ------------------------------------

current_file = Path(__file__).resolve()
project_folder = current_file.parent.parent

# ------------------------------------
# Load Dataset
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

# ------------------------------------
# Train Test Split
# ------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ------------------------------------
# Logistic Regression
# ------------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

# ------------------------------------
# Evaluation
# ------------------------------------

accuracy = accuracy_score(
    y_test,
    prediction
)

precision = precision_score(
    y_test,
    prediction,
    pos_label="real"
)

recall = recall_score(
    y_test,
    prediction,
    pos_label="real"
)

f1 = f1_score(
    y_test,
    prediction,
    pos_label="real"
)

cm = confusion_matrix(
    y_test,
    prediction
)

print("\nAccuracy :", accuracy)

print("Precision :", precision)

print("Recall :", recall)

print("F1 Score :", f1)

print("\nConfusion Matrix\n")

print(cm)

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        prediction
    )
)

# ------------------------------------
# Save Result
# ------------------------------------

result = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    "Value": [
        accuracy,
        precision,
        recall,
        f1
    ]

})

result.to_csv(
    project_folder / "output" / "week4_results.csv",
    index=False
)

print("\nWeek 4 Completed Successfully!")