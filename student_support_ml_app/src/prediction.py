"""Single-student prediction and transparent feature-neighbour explanation."""
def predict_student(bundle, values):
    model = bundle["model"]
    features = bundle["features"]
    row = {feature: values.get(feature) for feature in features}
    import pandas as pd
    X = pd.DataFrame([row], columns=features)
    probability = float(model.predict_proba(X)[0, 1])
    label = "Yes" if probability >= 0.5 else "No"
    if probability >= 0.75: band = "High risk"
    elif probability >= 0.50: band = "Moderate risk"
    elif probability >= 0.25: band = "Watch list"
    else: band = "On track"
    # A simple, non-causal explanation: compare supplied values with training medians
    # is intentionally avoided; model feature attribution is not implied.
    return {
        "prediction": label, "probability": probability,
        "risk_band": band, "model_name": bundle["model_name"],
        "notes": ["This is a model estimate, not a diagnosis. Review the student's context."],
    }
