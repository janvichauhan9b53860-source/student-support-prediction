"""Grid-search tuning using stratified cross-validation."""
from sklearn.model_selection import GridSearchCV, StratifiedKFold

PARAM_GRIDS = {
    "Logistic Regression": {
        "model__C": [0.1, 1.0, 10.0],
        "model__class_weight": ["balanced", None],
    },
    "K-Nearest Neighbours": {
        "model__n_neighbors": [3, 5, 7, 9],
        "model__weights": ["uniform", "distance"],
    },
    "Decision Tree": {
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__min_samples_leaf": [1, 2, 4],
    },
    "Gaussian Naive Bayes": {
        "model__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2],
    },
}

def tune_models(models, X, y, metric="f1", seed=42):
    min_class = int(y.value_counts().min())
    folds = min(5, min_class)
    if folds < 2:
        return {}, {}
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    tuned, details = {}, {}
    for name, model in models.items():
        search = GridSearchCV(model, PARAM_GRIDS[name], scoring=metric, cv=cv, n_jobs=-1)
        search.fit(X, y)
        tuned[name] = search.best_estimator_
        details[name] = {
            "best_params": search.best_params_,
            "best_cv_mean": float(search.best_score_),
            "combinations": len(search.cv_results_["params"]),
        }
    return tuned, details
