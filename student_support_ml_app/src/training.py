"""Orchestrates the end-to-end model training workflow."""
from sklearn.model_selection import train_test_split
from src.data_loader import detect_id, numeric_feature_columns
from src.eda import build_eda_report
from src.cleaning import clean_training_data
from src.modeling import get_base_models
from src.evaluation import evaluate_model, cross_validate_model
from src.tuning import tune_models
from src.ensembles import build_ensembles
from src.artifacts import save_artifacts

def train_workflow(df, target, metric="f1", target_score=0.90,
                   test_size=0.15, validation_size=0.15, seed=42,
                   run_tuning=True, artifact_dir=None):
    if metric not in {"f1", "accuracy", "recall"}:
        raise ValueError("Metric must be f1, accuracy, or recall.")
    if not 0 < test_size < 0.4 or not 0 < validation_size < 0.4 or test_size + validation_size >= 0.8:
        raise ValueError("Choose valid test and validation sizes; their sum must be below 0.8.")
    id_column = detect_id(df.columns)
    features = numeric_feature_columns(df, target, id_column)
    if not features:
        raise ValueError("No numeric feature columns found besides the target and ID.")
    eda = build_eda_report(df, target)
    X, y, cleaning = clean_training_data(df, target, features, id_column)

    # Split test first; then split the remaining data into train and validation.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    val_fraction_of_trainval = validation_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction_of_trainval,
        stratify=y_trainval, random_state=seed)

    base_models = get_base_models(seed)
    validation_results, cv_results = {}, {}
    for name, model in base_models.items():
        model.fit(X_train, y_train)
        validation_results[name] = evaluate_model(model, X_val, y_val)
        cv_results[name] = cross_validate_model(get_base_models(seed)[name], X_train, y_train, metric, seed)

    candidates = dict(base_models)
    tuning_details = {}
    best_base_score = max(v[metric] for v in validation_results.values())
    tuning_ran = bool(run_tuning and best_base_score < target_score)
    if tuning_ran:
        tuned, tuning_details = tune_models(get_base_models(seed), X_train, y_train, metric, seed)
        candidates.update({f"Tuned — {k}": v for k, v in tuned.items()})
        ensembles = build_ensembles(tuned, seed)
        for name, model in ensembles.items():
            candidates[name] = model

    candidate_scores = {}
    for name, model in candidates.items():
        # Candidate selection uses validation data that was not used to fit candidates.
        model.fit(X_train, y_train)
        candidate_scores[name] = evaluate_model(model, X_val, y_val)
    champion_name = max(candidate_scores, key=lambda n: (
        candidate_scores[n][metric],
        candidate_scores[n]["roc_auc"] if candidate_scores[n]["roc_auc"] is not None else -1
    ))
    champion = candidates[champion_name]

    # Refit on all non-test data; evaluate the held-out test set only after selection.
    champion.fit(X_trainval, y_trainval)
    test_metrics = evaluate_model(champion, X_test, y_test)
    leaderboard = []
    for name, scores in sorted(candidate_scores.items(), key=lambda item: item[1][metric], reverse=True):
        leaderboard.append({"model": name, **scores})
    split_summary = {
        "train": {"rows": len(X_train), "positive": int(y_train.sum())},
        "validation": {"rows": len(X_val), "positive": int(y_val.sum())},
        "test": {"rows": len(X_test), "positive": int(y_test.sum())},
    }
    report = {
        "eda": eda, "cleaning": cleaning, "features": features, "target": target,
        "split": split_summary, "validation": validation_results,
        "cross_validation": cv_results, "tuning": tuning_details,
        "leaderboard_validation": leaderboard, "champion": champion_name,
        "test_metrics": test_metrics, "metric": metric, "target_score": target_score,
        "tuning_ran": tuning_ran,
    }
    model_path, report_path = save_artifacts(
        champion, champion_name, features, target, test_metrics, report,
        artifact_dir=artifact_dir)
    return {"report": report, "model_path": str(model_path), "report_path": str(report_path)}
