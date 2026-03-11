# Spam Email Detection

This project builds a spam email classifier using TF‑IDF features and a Support Vector Machine (SVM) model, with hyperparameter tuning via grid search and cross‑validation.

## Files

- `spam_email_detection.py` – main script for loading data, training the model, evaluating performance, and generating predictions.
- `spam_train1.csv`, `spam_train2.csv` – training datasets.
- `spam_test.csv` – test dataset used to generate predictions.

## How It Works

1. **Load & merge data**
   - Reads `spam_train1.csv` and `spam_train2.csv`.
   - Renames/aligns columns to a common schema: `label` and `text`.
   - Concatenates the two datasets and fills missing text with empty strings.

2. **Text preprocessing**
   - Converts text to lowercase.
   - Removes special characters, numbers, and punctuation using regular expressions.

3. **Model pipeline**
   - `TfidfVectorizer` with English stopwords and a maximum of 5000 features.
   - `SVC` (Support Vector Classifier) with probability estimates enabled.

4. **Hyperparameter tuning**
   - Uses `GridSearchCV` with stratified 5‑fold cross‑validation.
   - Tunes:
     - `tfidf__ngram_range`: `(1, 1)` and `(1, 2)`
     - `clf__C`: `[0.1, 1, 10]`
     - `clf__kernel`: `['linear', 'rbf']`
   - Optimizes macro F1 score.

5. **Evaluation**
   - Computes accuracy, precision, recall, F1 score, and ROC AUC.
   - Prints a full classification report for `ham` vs `spam`.

6. **Prediction on test data**
   - Reads `spam_test.csv`.
   - Cleans text using the same preprocessing function.
   - Predicts labels using the best model.
   - Writes one predicted label per line into `SongSpam.txt`.

## Requirements

- Python 3.8+

Install dependencies with pip (from this directory):

```bash
pip install -r requirements.txt
```
