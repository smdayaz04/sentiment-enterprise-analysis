"""Train and compare the two CSE4005 text-classification algorithms."""
from pathlib import Path
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from coursework_pipeline import COURSEWORK_PATH, export_all


RESULTS_PATH = Path(__file__).resolve().parent / 'outputs' / 'ml_results.json'


def evaluate_model(name, model, x_train, x_test, y_train, y_test):
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, average='weighted', zero_division=0)
    return {
        'model': name,
        'accuracy': round(float(accuracy_score(y_test, predicted)), 4),
        'precision': round(float(precision), 4),
        'recall': round(float(recall), 4),
        'f1_score': round(float(f1), 4),
        'confusion_matrix': confusion_matrix(y_test, predicted, labels=[0, 4]).tolist(),
        'test_rows': len(y_test),
    }


def train_and_compare(sample_path=COURSEWORK_PATH):
    if not Path(sample_path).exists():
        export_all()
    sample = pd.read_csv(sample_path)
    x_train, x_test, y_train, y_test = train_test_split(
        sample['tweet_text'], sample['source_label'], test_size=.2,
        random_state=42, stratify=sample['source_label'])
    models = {
        'Multinomial Naive Bayes': Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
            ('model', MultinomialNB(alpha=1.0)),
        ]),
        'Logistic Regression': Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
            ('model', LogisticRegression(max_iter=1000, random_state=42)),
        ]),
    }
    results = [evaluate_model(name, model, x_train, x_test, y_train, y_test)
               for name, model in models.items()]
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


if __name__ == '__main__':
    for result in train_and_compare():
        print(result)
