# fake-news-detection
Fake News Detection using NLP and Machine Learning

# Fake News Detection using NLP and Machine Learning

A machine learning pipeline that classifies news articles as **real** or **fake** using Natural Language Processing (NLP) techniques and classical ML models.

## Dataset

**Fake News Detection Dataset** by Mahdi Mashayekhi
🔗 [Kaggle Dataset Link](https://www.kaggle.com/datasets/mahdimashayekhi/fake-news-detection-dataset)

> **Note:** The original dataset has not been included in this repository because the IICT LMS upload limit is 4 MB.

## Setup Instructions

1. **Download the dataset** from the Kaggle link above.
2. **Rename** the file to `fake_news_dataset.csv` (if required).
3. **Place** it inside the `dataset/` folder.
4. **Run the scripts** in the following order:

   ```bash
   python week1_preprocessing.py
   python week2_feature_engineering.py
   python week3_model_building.py
   streamlit run app.py
   ```

## Project Structure

```
.
├── dataset/
│   └── fake_news_dataset.csv       # Place downloaded dataset here
├── week1_preprocessing.py           # Data cleaning & text preprocessing
├── week2_feature_engineering.py     # Feature extraction (e.g., TF-IDF)
├── week3_model_building.py          # Model training & evaluation
├── app.py                           # Streamlit web app for predictions
└── README.md
```

## Pipeline Overview

| Step | Script | Description |
|------|--------|-------------|
| 1 | `week1_preprocessing.py` | Cleans and preprocesses raw text data |
| 2 | `week2_feature_engineering.py` | Converts text into numerical features |
| 3 | `week3_model_building.py` | Trains and evaluates the classification model |
| 4 | `app.py` | Launches an interactive Streamlit app for testing predictions |

## Requirements

Make sure you have Python installed along with the necessary libraries (e.g., `pandas`, `scikit-learn`, `nltk`, `streamlit`). Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

After completing the setup steps above, run the Streamlit app to interact with the trained model:

```bash
streamlit run app.py
```
