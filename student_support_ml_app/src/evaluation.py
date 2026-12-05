"""Consistent classification metrics and cross-validation."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix, balanced_accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score

def evaluate_model(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)) if len(set(y)) == 2 else None,
        "log_loss": float(log_loss(y, proba, labels=[0, 1])),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "n": int(len(y)),
    }

def cross_validate_model(model, X, y, metric="f1", seed=42):
    min_class = int(y.value_counts().min())
    folds = min(5, min_class)
    if folds < 2:
        return {"mean": None, "std": None, "folds": []}
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_val_score(model, X, y, cv=cv, scoring=metric, error_score="raise")
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "folds": [float(x) for x in scores]}
