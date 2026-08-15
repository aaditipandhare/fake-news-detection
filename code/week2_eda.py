import pandas as pd
import os
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


# -------------------------------------------------
# 1. Project folders cha path set karne
# -------------------------------------------------

# Current Python file cha path
current_file = Path(__file__).resolve()

# project1 folder cha path
project_folder = current_file.parent.parent

# Input ani output file paths
input_file = project_folder / "output" / "cleaned_data.csv"
output_folder = project_folder / "output"

# Output folder nasel tar create hoil
os.makedirs(output_folder, exist_ok=True)


# -------------------------------------------------
# 2. Cleaned dataset load karne
# -------------------------------------------------

data = pd.read_csv(input_file)

print("Dataset loaded successfully!")


# -------------------------------------------------
# 3. Basic EDA
# -------------------------------------------------

print("\n----- DATASET INFORMATION -----")

print("\nFirst 5 rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nNumber of rows:")
print(data.shape[0])

print("\nNumber of columns:")
print(data.shape[1])

print("\nColumn names:")
print(data.columns)

print("\nMissing values:")
print(data.isnull().sum())

print("\nFake and Real News Count:")
print(data["label"].value_counts())

print("\nCategory-wise News Count:")
print(data["category"].value_counts())


# -------------------------------------------------
# 4. Cleaned text ready karne
# -------------------------------------------------

# Missing cleaned text asel tar blank string ne replace
data["cleaned_text"] = data["cleaned_text"].fillna("")

# Feature
X = data["cleaned_text"]

# Target label
y = data["label"]


# -------------------------------------------------
# 5. Bag of Words
# -------------------------------------------------

bow_vectorizer = CountVectorizer(max_features=5000)

X_bow = bow_vectorizer.fit_transform(X)

print("\n----- BAG OF WORDS -----")

print("Bag of Words completed!")

print("Bag of Words matrix shape:")
print(X_bow.shape)

print("\nFirst 20 Bag of Words features:")
print(bow_vectorizer.get_feature_names_out()[:20])


# Bag of Words cha small sample CSV madhye save
bow_sample = pd.DataFrame(
    X_bow[:100].toarray(),
    columns=bow_vectorizer.get_feature_names_out()
)

bow_sample["label"] = y.iloc[:100].values

bow_sample.to_csv(
    output_folder / "bag_of_words_sample.csv",
    index=False
)


# -------------------------------------------------
# 6. TF-IDF
# -------------------------------------------------

tfidf_vectorizer = TfidfVectorizer(max_features=5000)

X_tfidf = tfidf_vectorizer.fit_transform(X)

print("\n----- TF-IDF -----")

print("TF-IDF completed!")

print("TF-IDF matrix shape:")
print(X_tfidf.shape)

print("\nFirst 20 TF-IDF features:")
print(tfidf_vectorizer.get_feature_names_out()[:20])


# TF-IDF cha small sample CSV madhye save
tfidf_sample = pd.DataFrame(
    X_tfidf[:100].toarray(),
    columns=tfidf_vectorizer.get_feature_names_out()
)

tfidf_sample["label"] = y.iloc[:100].values

tfidf_sample.to_csv(
    output_folder / "tfidf_sample.csv",
    index=False
)


# -------------------------------------------------
# 7. Simple Text Embeddings
# -------------------------------------------------

# TF-IDF madhlya mothya feature set la
# 50 numerical features madhye reduce karto

number_of_components = min(
    50,
    X_tfidf.shape[0] - 1,
    X_tfidf.shape[1] - 1
)

svd = TruncatedSVD(
    n_components=number_of_components,
    random_state=42
)

X_embeddings = svd.fit_transform(X_tfidf)

print("\n----- TEXT EMBEDDINGS -----")

print("Simple text embeddings completed!")

print("Embeddings shape:")
print(X_embeddings.shape)


# Embeddings CSV madhye save
embedding_columns = []

for i in range(number_of_components):
    embedding_columns.append("embedding_" + str(i + 1))

embeddings_data = pd.DataFrame(
    X_embeddings,
    columns=embedding_columns
)

embeddings_data["label"] = y.values

embeddings_data.to_csv(
    output_folder / "text_embeddings.csv",
    index=False
)


# -------------------------------------------------
# 8. EDA Summary save karne
# -------------------------------------------------

eda_summary = pd.DataFrame({
    "Information": [
        "Total Rows",
        "Total Columns",
        "Fake News",
        "Real News",
        "Bag of Words Features",
        "TF-IDF Features",
        "Embedding Features"
    ],

    "Value": [
        data.shape[0],
        data.shape[1],
        (data["label"] == "fake").sum(),
        (data["label"] == "real").sum(),
        X_bow.shape[1],
        X_tfidf.shape[1],
        X_embeddings.shape[1]
    ]
})

eda_summary.to_csv(
    output_folder / "week2_eda_summary.csv",
    index=False
)


# -------------------------------------------------
# 9. Final message
# -------------------------------------------------

print("\nWeek 2 completed successfully!")

print("\nFiles created in output folder:")

print("1. bag_of_words_sample.csv")
print("2. tfidf_sample.csv")
print("3. text_embeddings.csv")
print("4. week2_eda_summary.csv")