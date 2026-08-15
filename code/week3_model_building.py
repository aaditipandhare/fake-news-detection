import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score

# --------------------------------------------------
# 1. Load Cleaned Dataset
# --------------------------------------------------

current_file = Path(__file__).resolve()
project_folder = current_file.parent.parent

data = pd.read_csv(project_folder / "output" / "cleaned_data.csv")

print("Dataset Loaded Successfully!\n")

# --------------------------------------------------
# 2. Features and Labels
# --------------------------------------------------

X = data["cleaned_text"]
y = data["label"]

# --------------------------------------------------
# 3. TF-IDF
# --------------------------------------------------

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

print("TF-IDF Completed!\n")

# --------------------------------------------------
# 4. Train Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Train Test Split Completed!\n")

# --------------------------------------------------
# 5. KNN
# --------------------------------------------------

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

knn_prediction = knn.predict(X_test)

knn_accuracy = accuracy_score(y_test, knn_prediction)

print("KNN Accuracy :", knn_accuracy)

# --------------------------------------------------
# 6. Logistic Regression
# --------------------------------------------------

logistic = LogisticRegression(max_iter=1000)

logistic.fit(X_train, y_train)

logistic_prediction = logistic.predict(X_test)

logistic_accuracy = accuracy_score(y_test, logistic_prediction)

print("Logistic Regression Accuracy :", logistic_accuracy)

# --------------------------------------------------
# 7. Random Forest
# --------------------------------------------------

random_forest = RandomForestClassifier(
    n_estimators=50,
    random_state=42
)

random_forest.fit(X_train, y_train)

random_prediction = random_forest.predict(X_test)

random_accuracy = accuracy_score(
    y_test,
    random_prediction
)

print("Random Forest Accuracy :", random_accuracy)

# --------------------------------------------------
# 8. Neural Network
# --------------------------------------------------

neural_network = MLPClassifier(
    hidden_layer_sizes=(100,),
    max_iter=100,
    random_state=42
)

neural_network.fit(X_train, y_train)

neural_prediction = neural_network.predict(X_test)

neural_accuracy = accuracy_score(
    y_test,
    neural_prediction
)

print("Neural Network Accuracy :", neural_accuracy)

# --------------------------------------------------
# 9. Accuracy Summary
# --------------------------------------------------

result = pd.DataFrame({

    "Model": [
        "KNN",
        "Logistic Regression",
        "Random Forest",
        "Neural Network"
    ],

    "Accuracy": [

        knn_accuracy,
        logistic_accuracy,
        random_accuracy,
        neural_accuracy

    ]

})

print("\nAccuracy Summary\n")
print(result)

# --------------------------------------------------
# 10. Save Result
# --------------------------------------------------

result.to_csv(
    project_folder / "output" / "week3_accuracy.csv",
    index=False
)

print("\nWeek 3 Completed Successfully!")