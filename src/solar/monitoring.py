"""Drift monitoring, retraining, and holdout predictions for MP127."""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
import joblib
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from solar.data import (
    load_params, load_raw, clean_train, prepare_features,
    clean_inference, compute_sha256,
)


def compute_psi(reference, current, n_bins=10):
    """Population Stability Index between two distributions (10 bins)."""
    eps = 1e-4
    combined_min = min(reference.min(), current.min())
    combined_max = max(reference.max(), current.max())
    breakpoints = np.linspace(combined_min, combined_max, n_bins + 1)

    ref_counts = np.histogram(reference, bins=breakpoints)[0] / len(reference)
    cur_counts = np.histogram(current, bins=breakpoints)[0] / len(current)

    ref_counts = np.clip(ref_counts, eps, None)
    cur_counts = np.clip(cur_counts, eps, None)

    psi = float(np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts)))
    return round(psi, 6)


def run_monitoring_and_retrain(params=None):
    """Full Stage 4 pipeline: PSI, MAE-by-group, retrain v2, promotion, holdout."""
    if params is None:
        params = load_params()

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    model_name = params["mlflow"]["model_name"]

    # ── load data ──────────────────────────────────────────────
    raw_train = load_raw(params["data"]["raw_train"])
    train_clean = clean_train(raw_train, params)
    later = load_raw(params["data"]["raw_later"])
    later = clean_inference(later, params)
    holdout = load_raw(params["data"]["holdout"])
    holdout = clean_inference(holdout, params)

    # Load v1 champion model
    v1_model = joblib.load(params["service"]["model_path"])
    target = params["model"]["target"]

    numeric_cols = [
        "panel_area_m2", "sunshine_hours", "temp_c",
        "dust_days", "panel_age_yr", "cloud_cover_pct",
    ]

    # ── 1. PSI per numeric column ──────────────────────────────
    print("\n=== PSI (cleaned train vs later, 10 bins) ===")
    psi_results = {}
    for col in numeric_cols:
        psi_val = compute_psi(train_clean[col], later[col])
        psi_results[col] = psi_val
        print(f"  {col}: {psi_val:.6f}")

    most_drifted = max(psi_results, key=psi_results.get)
    print(f"  Most drifted: {most_drifted} ({psi_results[most_drifted]:.6f})")

    # ── 2. v1 MAE per area on later.csv ────────────────────────
    print("\n=== v1 MAE by area on later.csv ===")
    mae_by_group = {}
    for area_val in ["Old City", "New Colony", "Industrial"]:
        subset = later[later["area"] == area_val]
        X_sub = prepare_features(subset, params)
        # Align columns
        for c in v1_model.feature_names_in_:
            if c not in X_sub.columns:
                X_sub[c] = 0
        X_sub = X_sub[v1_model.feature_names_in_]
        preds = v1_model.predict(X_sub)
        mae_val = round(float(mean_absolute_error(subset[target], preds)), 4)
        mae_by_group[area_val] = mae_val
        print(f"  {area_val}: {mae_val}")

    worst_served = max(mae_by_group, key=mae_by_group.get)
    print(f"  Worst served: {worst_served}")

    # ── 3. Retrain v2 ─────────────────────────────────────────
    # Sort later.csv by date, split first 70% / last 30%
    later_sorted = later.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * 0.7)
    later_train = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    # v2 training data = cleaned train + first 70% of later
    v2_train_data = pd.concat([train_clean, later_train], ignore_index=True)
    X_v2 = prepare_features(v2_train_data, params)
    y_v2 = v2_train_data[target].values

    v2_model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, random_state=42
    )
    v2_model.fit(X_v2, y_v2)

    # Evaluate v1 and v2 on the last 30%
    X_check = prepare_features(later_check, params)

    for c in v1_model.feature_names_in_:
        if c not in X_check.columns:
            X_check[c] = 0
    X_check_v1 = X_check[v1_model.feature_names_in_]

    for c in v2_model.feature_names_in_:
        if c not in X_check.columns:
            X_check[c] = 0
    X_check_v2 = X_check[v2_model.feature_names_in_]

    y_check = later_check[target].values

    mae_v1_check = round(float(mean_absolute_error(y_check, v1_model.predict(X_check_v1))), 4)
    mae_v2_check = round(float(mean_absolute_error(y_check, v2_model.predict(X_check_v2))), 4)

    print(f"\n=== Retrain comparison (last 30% of later) ===")
    print(f"  v1 MAE: {mae_v1_check}")
    print(f"  v2 MAE: {mae_v2_check}")
    print(f"  Improvement: {((mae_v1_check - mae_v2_check) / mae_v1_check * 100):.2f}%")

    # ── 4. Promotion rule ──────────────────────────────────────
    # Promote v2 only if its MAE is at least 5% lower than v1's
    threshold = mae_v1_check * 0.95
    if mae_v2_check <= threshold:
        decision = "promote"
        champion_model = v2_model
        print(f"  Decision: PROMOTE v2 (MAE {mae_v2_check} <= {threshold:.4f})")
    else:
        decision = "keep"
        champion_model = v1_model
        print(f"  Decision: KEEP v1 (MAE {mae_v2_check} > {threshold:.4f})")

    # Log v2 to MLflow
    data_sha = compute_sha256(params["data"]["raw_train"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="v2_retrained") as run:
        mlflow.log_param("data_sha256", data_sha)
        mlflow.log_param("model_type", "GradientBoosting_v2")
        mlflow.log_param("retrain", True)
        mlflow.log_metric("mae", mae_v2_check)
        mlflow.log_metric("mae_later_30pct", mae_v2_check)
        mlflow.sklearn.log_model(
            v2_model, "model", serialization_format="cloudpickle"
        )
        v2_run_id = run.info.run_id

    # Register v2
    model_uri = f"runs:/{v2_run_id}/model"
    result = mlflow.register_model(model_uri, model_name)
    v2_version = int(result.version)

    client = MlflowClient()
    if decision == "promote":
        client.set_registered_model_alias(model_name, "champion", v2_version)
        joblib.dump(v2_model, params["service"]["model_path"])
        champion_version = v2_version
    else:
        champion_version = 1  # keep v1

    print(f"  v2 registered as version {v2_version}")

    # ── 5. Holdout predictions ─────────────────────────────────
    X_holdout = prepare_features(holdout, params)
    for c in champion_model.feature_names_in_:
        if c not in X_holdout.columns:
            X_holdout[c] = 0
    X_holdout = X_holdout[champion_model.feature_names_in_]

    holdout_preds = champion_model.predict(X_holdout)

    os.makedirs("predictions", exist_ok=True)
    pred_df = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": holdout_preds,
    })
    pred_df.to_csv("predictions/holdout_predictions.csv", index=False)
    print(f"\n==> Saved {len(pred_df)} holdout predictions")

    # ── Return all computed values ─────────────────────────────
    return {
        "psi": psi_results,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served,
        "mae_v1_on_check": mae_v1_check,
        "mae_v2_on_check": mae_v2_check,
        "decision": decision,
        "champion_version": champion_version,
        "v2_version": v2_version,
    }


if __name__ == "__main__":
    results = run_monitoring_and_retrain()
    print("\n=== RESULTS SUMMARY ===")
    for k, v in results.items():
        print(f"  {k}: {v}")
