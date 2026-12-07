from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.base import clone
from src.features import engineer_features

def make_pipeline(model):
    numeric = ["field_area", "soil_moisture", "forecast_temperature",
               "forecast_rainfall", "wind_speed", "crop_stage",
               "irrigation_efficiency", "area_per_efficiency",
               "temperature_wind_index", "moisture_deficit",
               "rainfall_adjusted_deficit", "crop_area_load"]
    binary = ["sandy_soil"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("bin", SimpleImputer(strategy="most_frequent"), binary)
    ])
    return Pipeline([("preprocess", prep), ("model", clone(model))])

def candidates():
    return {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=350, min_samples_leaf=2,
                                                max_features=0.9, random_state=42, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=450, min_samples_leaf=1,
                                           max_features=0.95, random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=20,
            l2_regularization=1.0, random_state=42)
    }
