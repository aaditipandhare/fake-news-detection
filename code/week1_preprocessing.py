import pandas as pd
import re
import os

# --------------------------------------------------
# 1. Dataset Load
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

dataset_path = os.path.join(BASE_DIR, "..", "dataset", "fake_news_dataset.csv")

data = pd.read_csv(dataset_path)

# --------------------------------------------------
# 2. Dataset Check
# --------------------------------------------------

print("First 5 rows:")
print(data.head())

print("\nColumns:")
print(data.columns)

print("\nMissing values:")
print(data.isnull().sum())

# --------------------------------------------------
# 3. Text Column
# --------------------------------------------------

text_column = "text"

# --------------------------------------------------
# 4. Stopwords
# --------------------------------------------------

stopwords = [
    "is", "am", "are", "the", "and", "a", "an",
    "in", "on", "of", "to", "for", "with",
    "this", "that"
]

# --------------------------------------------------
# 5. Text Cleaning Function
# --------------------------------------------------

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)

    words = text.split()
    words = [word for word in words if word not in stopwords]

    return " ".join(words)

# --------------------------------------------------
# 6. Apply Cleaning
# --------------------------------------------------

data["cleaned_text"] = data[text_column].apply(clean_text)

# --------------------------------------------------
# 7. Output Check
# --------------------------------------------------

print("\nCleaned Text:")
print(data[["cleaned_text"]].head())

# --------------------------------------------------
# 8. Save Cleaned Dataset
# --------------------------------------------------

output_folder = os.path.join(BASE_DIR, "..", "output")
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(output_folder, "cleaned_data.csv")

data.to_csv(output_file, index=False)

print("\nWeek 1 preprocessing completed successfully!")
print("Output saved at:", output_file)