"""FastAPI prediction service for MP127 Rooftop Solar Energy."""
import logging
import json
import sys
import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ── JSON logging ───────────────────────────────────────────────
class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON."""
    def format(self, record):
        log_obj = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "prediction_data"):
            log_obj.update(record.prediction_data)
        return json.dumps(log_obj)


logger = logging.getLogger("mp127")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)

# ── Load model ─────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
model = joblib.load(MODEL_PATH)

app = FastAPI(title="MP127 Solar Energy Predictor")


# ── Schemas ────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    panel_area_m2: float = Field(..., le=95, description="Panel area in m² (max 95)")
    sunshine_hours: float = Field(..., description="Hours of bright sunshine")
    temp_c: float = Field(..., description="Maximum temperature in °C")
    dust_days: int = Field(..., description="Days since panels were cleaned")
    panel_age_yr: float = Field(..., ge=0, description="Age of panels in years (min 0)")
    cloud_cover_pct: float = Field(..., description="Cloud cover at noon in %")
    roof_type: str = Field(..., description="Kind of roof: flat, sloped, tin")
    area: str = Field(..., description="Part of city: Old City, New Colony, Industrial")


class PredictResponse(BaseModel):
    prediction: float


class HealthResponse(BaseModel):
    status: str


# ── Endpoints ──────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict daily solar energy production in kWh."""
    data = pd.DataFrame([{
        "panel_area_m2": req.panel_area_m2,
        "sunshine_hours": req.sunshine_hours,
        "temp_c": req.temp_c,
        "dust_days": req.dust_days,
        "panel_age_yr": req.panel_age_yr,
        "cloud_cover_pct": req.cloud_cover_pct,
        "roof_type": req.roof_type,
        "area": req.area,
    }])

    # One-hot encode with fixed categories to match training
    data["roof_type"] = pd.Categorical(
        data["roof_type"].str.strip().str.lower(),
        categories=["flat", "sloped", "tin"],
    )
    data["area"] = pd.Categorical(
        data["area"],
        categories=["Industrial", "New Colony", "Old City"],
    )
    data = pd.get_dummies(data, columns=["roof_type", "area"], drop_first=True, dtype=float)

    # Align columns with what the model expects
    for col in model.feature_names_in_:
        if col not in data.columns:
            data[col] = 0.0
    data = data[model.feature_names_in_]

    prediction = float(model.predict(data)[0])

    # JSON structured log
    log_record = logging.LogRecord(
        name="mp127", level=logging.INFO,
        pathname="", lineno=0, msg="prediction",
        args=(), exc_info=None,
    )
    log_record.prediction_data = {
        "panel_area_m2": req.panel_area_m2,
        "sunshine_hours": req.sunshine_hours,
        "temp_c": req.temp_c,
        "dust_days": req.dust_days,
        "panel_age_yr": req.panel_age_yr,
        "cloud_cover_pct": req.cloud_cover_pct,
        "roof_type": req.roof_type,
        "area": req.area,
        "prediction": prediction,
    }
    logger.handle(log_record)

    return {"prediction": prediction}
