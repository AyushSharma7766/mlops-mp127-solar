"""Holdout prediction helper for MP127."""
import os
import sys
import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from solar.data import load_params, load_raw, clean_inference, prepare_features


def predict_holdout(params=None, output_path="predictions/holdout_predictions.csv"):
    """Load the champion model and generate holdout predictions."""
    if params is None:
        params = load_params()

    model = joblib.load(params["service"]["model_path"])
    holdout = load_raw(params["data"]["holdout"])
    holdout_clean = clean_inference(holdout, params)

    X_holdout = prepare_features(holdout_clean, params)
    for col in model.feature_names_in_:
        if col not in X_holdout.columns:
            X_holdout[col] = 0
    X_holdout = X_holdout[model.feature_names_in_]

    preds = model.predict(X_holdout)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pred_df = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": preds,
    })
    pred_df.to_csv(output_path, index=False)
    print(f"Saved {len(pred_df)} predictions to {output_path}")
    return pred_df


if __name__ == "__main__":
    predict_holdout()
