from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from src.features import engineer_features

MODEL_PATH = Path("models/final_pipeline.joblib")
app = FastAPI(title="Precision Irrigation Water Predictor", version="1.0.0")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class IrrigationInput(BaseModel):
    record_id: str = "api_record"
    field_area: float = Field(gt=0, le=5)
    soil_moisture: float = Field(ge=10, le=45)
    forecast_temperature: float = Field(ge=20, le=44)
    forecast_rainfall: float = Field(ge=0, le=35)
    wind_speed: float = Field(ge=0, le=30)
    crop_stage: int = Field(ge=1, le=5)
    irrigation_efficiency: float = Field(ge=45, le=95)
    sandy_soil: int = Field(ge=0, le=1)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(item: IrrigationInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not trained. Run src.train first.")
    frame = pd.DataFrame([item.model_dump()])
    value = float(model.predict(engineer_features(frame))[0])
    return {"record_id": item.record_id, "estimated_water_requirement_m3": max(0.0, value),
            "unit": "m3"}
