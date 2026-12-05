"""Vercel-compatible FastAPI entrypoint for Student Support Prediction."""
import logging
import math
import os
import re
import secrets
import tempfile
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from vercel import blob
from vercel.blob.sync import get_blob, put_blob

from src.data_loader import load_csv
from src.prediction import predict_student
from src.training import train_workflow

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_ROWS = 5_000
MAX_COLUMNS = 100
MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43}$")

app = FastAPI(title="Student Support Prediction")


class PredictionRequest(BaseModel):
    model_id: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    values: dict[str, float]


def _require_blob_credentials() -> None:
    has_read_write_token = bool(
        os.getenv("BLOB_READ_WRITE_TOKEN")
        or os.getenv("VERCEL_BLOB_READ_WRITE_TOKEN")
    )
    has_oidc = bool(
        os.getenv("BLOB_STORE_ID")
        and (os.getenv("VERCEL_OIDC_TOKEN") or os.getenv("VERCEL"))
    )
    if not (has_read_write_token or has_oidc):
        raise HTTPException(
            status_code=503,
            detail=(
                "Vercel Blob is not configured. Connect a private Blob store "
                "to this Vercel project or set BLOB_READ_WRITE_TOKEN."
            ),
        )


def _model_path(model_id: str) -> str:
    if not MODEL_ID_PATTERN.fullmatch(model_id):
        raise HTTPException(status_code=404, detail="Model not found.")
    return f"student-support/models/{model_id}.joblib"


@app.get("/", response_class=FileResponse)
def home():
    return FileResponse(PROJECT_DIR / "static" / "index.html", media_type="text/html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/train")
async def train(
    file: UploadFile = File(...),
    target: str = Form("needs_support"),
    metric: str = Form("f1"),
    target_score: float = Form(0.90),
    test_size: float = Form(0.15),
    validation_size: float = Form(0.15),
    seed: int = Form(42),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload a .csv file.")

    content = await file.read(MAX_CSV_BYTES + 1)
    if len(content) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV files must be 2 MB or smaller.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")

    try:
        df = load_csv(BytesIO(content))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read the CSV: {exc}") from exc

    if len(df) > MAX_ROWS:
        raise HTTPException(status_code=413, detail=f"CSV files may contain at most {MAX_ROWS:,} rows.")
    if len(df.columns) > MAX_COLUMNS:
        raise HTTPException(status_code=413, detail=f"CSV files may contain at most {MAX_COLUMNS} columns.")
    if target not in df.columns:
        raise HTTPException(status_code=422, detail=f"Target column '{target}' was not found.")
    if not math.isfinite(target_score) or not 0 <= target_score <= 1:
        raise HTTPException(status_code=422, detail="Target validation score must be between 0 and 1.")
    if seed < 0 or seed > 999_999:
        raise HTTPException(status_code=422, detail="Random seed must be between 0 and 999999.")

    _require_blob_credentials()
    try:
        with tempfile.TemporaryDirectory(prefix="student-support-") as temp_dir:
            result = train_workflow(
                df,
                target,
                metric=metric,
                target_score=target_score,
                test_size=test_size,
                validation_size=validation_size,
                seed=seed,
                run_tuning=False,
                artifact_dir=Path(temp_dir),
            )
            model_bytes = Path(result["model_path"]).read_bytes()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Training failed.")
        raise HTTPException(status_code=500, detail="Model training failed. Check the CSV and try again.") from exc

    model_id = secrets.token_urlsafe(32)
    try:
        put_blob(
            _model_path(model_id),
            model_bytes,
            access="private",
            content_type="application/octet-stream",
        )
    except blob.BlobError as exc:
        logger.exception("Could not save trained model to Vercel Blob.")
        raise HTTPException(status_code=502, detail="Could not save the model to Vercel Blob.") from exc

    report = result["report"]
    return {
        "model_id": model_id,
        "features": report["features"],
        "champion": report["champion"],
        "test_metrics": report["test_metrics"],
        "leaderboard_validation": report["leaderboard_validation"],
        "split": report["split"],
        "tuning_ran": report["tuning_ran"],
    }


@app.post("/api/predict")
def predict(request: PredictionRequest):
    _require_blob_credentials()
    if any(not math.isfinite(value) for value in request.values.values()):
        raise HTTPException(status_code=422, detail="Feature values must be finite numbers.")

    try:
        stored = get_blob(_model_path(request.model_id), access="private")
        bundle = joblib.load(BytesIO(stored.body))
    except blob.BlobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Model not found. Train a model first.") from exc
    except blob.BlobError as exc:
        logger.exception("Could not load trained model from Vercel Blob.")
        raise HTTPException(status_code=502, detail="Could not load the saved model.") from exc

    expected_features = set(bundle["features"])
    supplied_features = set(request.values)
    if supplied_features != expected_features:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Provide a value for every model feature and no others.",
                "missing": sorted(expected_features - supplied_features),
                "unexpected": sorted(supplied_features - expected_features),
            },
        )

    return predict_student(bundle, request.values)
