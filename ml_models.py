"""Benchmark two supervised sentiment classifiers on the same held-out tweets."""
from pathlib import Path
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from warehouse_pipeline import SAMPLE_PATH


# Save model evaluation results.
RESULTS_PATH = Path(__file__).resolve().parent / 'outputs' / 'ml_results.json'


def evaluate_model(name, model, x_train, x_test, y_train, y_test):
    # Train the model.
    model.fit(x_train, y_train)
    # Predict sentiment labels for test tweets.
    predicted = model.predict(x_test)
    # Calculate precision, recall and F1 score.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, average='weighted', zero_division=0)
    return {
        'model': name,
        # Accuracy: correct predictions divided by total predictions.
        'accuracy': round(float(accuracy_score(y_test, predicted)), 4),
        'precision': round(float(precision), 4),
        'recall': round(float(recall), 4),
        'f1_score': round(float(f1), 4),
        # Compare actual and predicted labels: negative (0), positive (4).
        'confusion_matrix': confusion_matrix(y_test, predicted, labels=[0, 4]).tolist(),
        'test_rows': len(y_test),
    }


def train_and_compare(sample_path=SAMPLE_PATH, results_path=RESULTS_PATH):
    # Load the cleaned 200-tweet sample.
    sample = pd.read_csv(sample_path)
    # Split the data: 80% training and 20% testing.
    x_train, x_test, y_train, y_test = train_test_split(
        sample['tweet_text'], sample['source_label'], test_size=.2,
        random_state=42, stratify=sample['source_label'])
    models = {
        # Naive Bayes model with TF-IDF text features.
        'Multinomial Naive Bayes': Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
            ('model', MultinomialNB(alpha=1.0)),
        ]),
        # Logistic Regression model with TF-IDF text features.
        'Logistic Regression': Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
            ('model', LogisticRegression(max_iter=1000, random_state=42)),
        ]),
    }
    # Evaluate both models on the same test data.
    results = [evaluate_model(name, model, x_train, x_test, y_train, y_test)
               for name, model in models.items()]
    if results_path is not None:
        output = Path(results_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


if __name__ == '__main__':
    for result in train_and_compare():
        print(result)
