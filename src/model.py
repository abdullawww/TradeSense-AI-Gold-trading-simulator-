"""Module 3: split by time, train a Random Forest and measure it."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from src.features import FEATURES


def split_data(table):
    """Oldest 60% train, next 20% validation, newest 20% test. No shuffling."""
    a, b = int(len(table) * 0.6), int(len(table) * 0.8)
    # "- 1": the last row's answer comes from the next part, so leave it out
    return table.iloc[:a - 1], table.iloc[a:b - 1], table.iloc[b:]


def train_model(train, validation):
    """Try a few tree depths and keep the best one on VALIDATION data."""
    best_score, best_model = -1, None
    for depth in [2, 3, 5]:
        model = RandomForestClassifier(n_estimators=100, max_depth=depth,
                                       random_state=42)
        model.fit(train[FEATURES], train["target"])
        score = accuracy_score(validation["target"],
                               model.predict(validation[FEATURES]))
        if score > best_score:
            best_score, best_model = score, model
    return best_model


def evaluate(model, train, part):
    """Scores for one part of the data, plus a simple baseline."""
    predicted = model.predict(part[FEATURES])
    actual = part["target"]
    majority = train["target"].mode()[0]   # baseline: always guess this
    scores = {
        "accuracy": accuracy_score(actual, predicted),
        "baseline": (actual == majority).mean(),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
    }
    matrix = pd.DataFrame(confusion_matrix(actual, predicted, labels=[0, 1]),
                          index=["actual down", "actual up"],
                          columns=["predicted down", "predicted up"])
    return scores, matrix, predicted
