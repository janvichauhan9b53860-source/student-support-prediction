"""Save and load the champion model and report."""
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
from src.config import MODEL_DIR, REPORT_DIR

def save_artifacts(model, model_name, features, target, metrics, report, artifact_dir=None):
    model_dir = Path(artifact_dir) / "models" if artifact_dir else MODEL_DIR
    report_dir = Path(artifact_dir) / "reports" if artifact_dir else REPORT_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "student_support_model.joblib"
    report_path = report_dir / "training_report.json"
    joblib.dump({
        "model": model, "model_name": model_name, "features": features,
        "target": target, "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }, model_path)
    def clean(obj):
        if hasattr(obj, "to_dict"): return obj.to_dict(orient="records")
        if hasattr(obj, "tolist"): return obj.tolist()
        if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
        if hasattr(obj, "item"): return obj.item()
        return obj
    report_path.write_text(json.dumps(clean(report), indent=2, default=str), encoding="utf-8")
    return model_path, report_path

def load_artifacts():
    path = MODEL_DIR / "student_support_model.joblib"
    if not path.exists():
        raise FileNotFoundError("No trained model found. Train a model first.")
    return joblib.load(path)
