"""Model training with MLflow tracking for MP127."""
import os
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from solar.data import load_params, load_raw, clean_train, prepare_features, compute_sha256


def train_v1(params=None):
    """Train v1 model on cleaned train.csv with 3+ MLflow runs."""
    if params is None:
        params = load_params()

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    # Load and clean
    raw = load_raw(params["data"]["raw_train"])
    data_sha = compute_sha256(params["data"]["raw_train"])
    df = clean_train(raw, params)

    target = params["model"]["target"]
    X = prepare_features(df, params)
    y = df[target].values

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=params["model"]["test_size"],
        random_state=params["model"]["random_state"],
    )

    configs = [
        {"name": "RandomForest_100",
         "model": RandomForestRegressor(n_estimators=100, random_state=42)},
        {"name": "RandomForest_200",
         "model": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)},
        {"name": "GradientBoosting_200",
         "model": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42)},
        {"name": "Ridge",
         "model": Ridge(alpha=1.0)},
    ]

    best_mae = float("inf")
    best_run_id = None
    best_model = None

    for cfg in configs:
        with mlflow.start_run(run_name=cfg["name"]) as run:
            mlflow.log_param("data_sha256", data_sha)
            mlflow.log_param("model_type", cfg["name"])

            model = cfg["model"]
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            mae = mean_absolute_error(y_val, preds)

            mlflow.log_metric("mae", mae)
            mlflow.sklearn.log_model(
                model, "model",
                serialization_format="cloudpickle",
            )

            print(f"  {cfg['name']}: MAE = {mae:.4f}  (run_id={run.info.run_id})")

            if mae < best_mae:
                best_mae = mae
                best_run_id = run.info.run_id
                best_model = model

    # Register best as v1
    model_name = params["mlflow"]["model_name"]
    model_uri = f"runs:/{best_run_id}/model"
    result = mlflow.register_model(model_uri, model_name)

    client = MlflowClient()
    client.set_registered_model_alias(model_name, "champion", result.version)

    # Save model locally for the service
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, params["service"]["model_path"])

    print(f"\n==> Best v1: MAE={best_mae:.4f}, run_id={best_run_id}, version={result.version}")
    return best_run_id, best_mae, int(result.version), best_model


if __name__ == "__main__":
    train_v1()
