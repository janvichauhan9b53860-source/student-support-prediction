"""Voting, stacking and bagged-tree ensemble definitions."""
from sklearn.ensemble import VotingClassifier, StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from src.modeling import make_pipeline

def build_ensembles(base_models, seed=42):
    estimators = [(f"base_{i}", model) for i, model in enumerate(base_models.values())]
    ensembles = {}
    if len(estimators) >= 2:
        ensembles["Soft Voting Ensemble"] = VotingClassifier(
            estimators=estimators, voting="soft")
        ensembles["Stacking Ensemble"] = StackingClassifier(
            estimators=estimators, final_estimator=LogisticRegression(max_iter=1500),
            cv=3, stack_method="predict_proba")
    ensembles["Bagged Trees (Random Forest)"] = make_pipeline(
        RandomForestClassifier(n_estimators=150, max_depth=5, min_samples_leaf=2,
                               class_weight="balanced", random_state=seed, n_jobs=-1))
    return ensembles
