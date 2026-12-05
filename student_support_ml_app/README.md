# Student Support Prediction

A Python machine-learning app for training classifiers from labelled student data and predicting whether a student may need additional support. The web app uses FastAPI so Vercel can load its Python entrypoint; trained models are stored in a private Vercel Blob store.

## Run locally

1. Create and activate a virtual environment:

   **Windows**
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS/Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Configure Blob access for local development. Set `BLOB_READ_WRITE_TOKEN` in your shell, or connect a Vercel Blob store and pull its development environment variables with the Vercel CLI.
4. Start the app:
   ```bash
   python -m uvicorn app:app --reload
   ```
5. Open `http://127.0.0.1:8000`.

The existing command-line workflow is also available with `python train.py`.

## Deploy to Vercel

1. Create a **private** Vercel Blob store and connect it to the Vercel project. The Python SDK uses the connected store's Vercel OIDC credentials. Alternatively, add a read/write token as the `BLOB_READ_WRITE_TOKEN` environment variable in Vercel Project Settings. Never commit this token.
2. Import this GitHub repository as a Vercel project. Vercel detects the FastAPI entrypoint in `app.py` and the Python dependencies in `requirements.txt`.
3. Deploy. The Vercel Function is configured with a 60-second maximum duration.

Uploaded CSV data is used for the training request and is not stored. Each trained model is saved privately in Blob under a random, unguessable model ID. That ID is a bearer capability for predictions using the model; keep it private. Vercel's serverless filesystem is temporary, so the Blob store is required for prediction requests after training.

Training on Vercel is limited to CSV files up to 2 MB, 5,000 rows, and 100 columns. Hyperparameter tuning and ensembles are disabled for the serverless training endpoint to keep execution bounded. The local CLI workflow retains its existing tuning option.

## Training CSV format

The CSV must include a binary target column (default `needs_support`) and numeric student features. Common columns include:

- `student_id` — optional identifier; excluded from model features
- `attendance_pct` — 0–100
- `assignment_pct` — 0–100
- `quiz_score` — 0–100
- `needs_support` — target values such as `Yes/No`, `1/0`, `True/False`, or `Y/N`

Extra numeric feature columns are supported. The target column can be specified in the form. The target must contain examples of both classes.

## Pipeline

1. Validate and profile the uploaded data.
2. Remove duplicate records, encode the binary target, cap percentage/score values, and impute missing feature values.
3. Stratify data into training, validation, and held-out test sets.
4. Train Logistic Regression, K-Nearest Neighbours, Decision Tree, and Gaussian Naive Bayes classifiers.
5. Compare validation metrics, select the champion, refit it on training plus validation data, and evaluate once on the held-out test set.
6. Save the champion model to private Vercel Blob for subsequent predictions.

The imputer and scaler are inside each scikit-learn Pipeline. They are fitted only on training folds during cross-validation to avoid preprocessing leakage.

## Privacy and limitations

- The included CSV is synthetic demo data, not real student records.
- Do not upload real student data unless your institution's privacy policy and approvals allow it.
- The saved model may still encode information about its training data. The Blob store must remain private.
- Anyone with a model ID can use that model for predictions. Do not share model IDs.
- Risk scores are decision-support signals, not diagnoses or final judgments about a student. A teacher/advisor should review the context.
