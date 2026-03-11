import os
import pandas as pd
import re
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, f1_score, precision_score, recall_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_and_merge_data():
    # Rename the columns to match df2 before merging
    df1_path = os.path.join(BASE_DIR, 'spam_train1.csv')
    df2_path = os.path.join(BASE_DIR, 'spam_train2.csv')

    df1 = pd.read_csv(df1_path, encoding='latin-1')
    df1 = df1[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})

    df2 = pd.read_csv(df2_path, encoding='latin-1')
    df2 = df2[['label', 'text']]

    combined_df = pd.concat([df1, df2], ignore_index=True)

    # Handle missing values with an empty string
    combined_df['text'] = combined_df['text'].fillna('')

    print(f"Combined dataset shape: {combined_df.shape}")
    print(f"Class distribution: {combined_df['label'].value_counts()}")

    return combined_df

# Data Preprocessing
def clean_text(text):
    # Clean text by converting to lowercase and removing special characters, numbers, and punctuation
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

# Model Training and Hyperparameter Tuning
def train_model(df):
    X = df['text'].apply(clean_text)
    y = df['label'].map({'ham': 0, 'spam': 1})

    # Pipeline: TfIdfVectorizer -> SVM
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
        ('clf', SVC(random_state=42, probability=True))
    ])

    # Hyperparameter grid for GridSearchCV
    param_grid = {
        'tfidf__ngram_range': [(1, 1), (1, 2)], # n-gram range for TfIdfVectorizer
        'clf__C': [0.1, 1, 10], #Regularization parameter for SVM
        'clf__kernel': ['linear', 'rbf'] # Kernel type for SVM
    }

    # 5-fold cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) 

    # GridSearchCV: Find the best hyperparameters for the SVM model
    print("Starting Grid Search with 5-fold cross-validation...")
    grid_search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='f1_macro', verbose=1, n_jobs=-1)
    grid_search.fit(X, y)

    print(f"Best parameters: {grid_search.best_params_}")

    return grid_search.best_estimator_, X, y

# Model Evaluation
def evaluate_model(model, X, y):
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y, preds):.4f}")
    print(f"Precision: {precision_score(y, preds):.4f}")
    print(f"Recall: {recall_score(y, preds):.4f}")
    print(f"F1 Score: {f1_score(y, preds):.4f}")
    print(f"ROC AUC: {roc_auc_score(y, probs):.4f}")
    print("\n--- Classification Report ---")
    print(classification_report(y, preds, target_names=['ham', 'spam']))


# Test Data Prediction
def generate_predictions(model, output_filename="SongSpam.txt"):
    test_path = os.path.join(BASE_DIR, 'spam_test.csv')
    test_df = pd.read_csv(BASE_DIR, encoding='latin-1')
    
    # Check if the 'message' column exists in the test data
    if 'message' in test_df.columns:
        X_test = test_df['message'].astype(str).apply(clean_text)
    else:
        X_test = test_df.iloc[:, 0].astype(str).apply(clean_text)

    # Label Prediction
    predictions = model.predict(X_test)

    with open(output_filename, 'w') as f:
        for pred in predictions:
            f.write(f"{pred}\n")
    
    print(f"\nPredictions saved to {output_filename}")


if __name__ == "__main__":
    data = load_and_merge_data()

    best_model, X_train, y_train = train_model(data)

    evaluate_model(best_model, X_train, y_train)

    generate_predictions(best_model, output_filename="SongSpam.txt")