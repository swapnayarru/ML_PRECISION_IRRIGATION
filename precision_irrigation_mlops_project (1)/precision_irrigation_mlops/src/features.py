"""Shared feature engineering used by both training and inference."""
import pandas as pd

RAW_FEATURES = ["field_area", "soil_moisture", "forecast_temperature",
                "forecast_rainfall", "wind_speed", "crop_stage",
                "irrigation_efficiency", "sandy_soil"]

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame[RAW_FEATURES].copy()
    # Useful physical relationships, not the simulation target equation.
    x["area_per_efficiency"] = x["field_area"] / (x["irrigation_efficiency"] / 100.0)
    x["temperature_wind_index"] = x["forecast_temperature"] * (1 + x["wind_speed"] / 30.0)
    x["moisture_deficit"] = 100.0 - x["soil_moisture"]
    x["rainfall_adjusted_deficit"] = x["moisture_deficit"] / (1.0 + x["forecast_rainfall"])
    x["crop_area_load"] = x["field_area"] * x["crop_stage"]
    return x
