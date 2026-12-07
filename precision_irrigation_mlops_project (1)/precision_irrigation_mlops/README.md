# Precision Irrigation Water Requirement — MLOps

Predicts 24-hour irrigation water requirement (m³) from field, soil, weather, crop and efficiency inputs.

## Reproducibility
- V1: 800 normal records, NumPy seed 42.
- V2: 400 dry-spell-shift records, NumPy seed 43.
- Split: 60/20/20 using `train_test_split(..., random_state=21)` per version.
- `record_id` is never passed to the model.
- Features are engineered by one shared `engineer_features()` function for training and inference.
- Preprocessing (median imputation and scaling) is inside the sklearn Pipeline and is fitted only on the combined training partitions.
- Validation RMSE selects the model. Test partitions are used only after selection.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Generate data and feature store
```bash
python -m src.generate_data
```
Raw data: `data/raw/v1.csv`, `data/raw/v2.csv`.

## Train, compare, track and evaluate
```bash
python -m src.train
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
The script compares Ridge, Random Forest, Extra Trees, HistGradientBoosting and tuned Extra Trees. It saves `models/final_pipeline.joblib` and `reports/metrics.json`. MLflow logs parameters and validation metrics for each candidate. The training script uses a SQLite-backed MLflow tracking store and registers the validation-selected model as `IrrigationWaterRequirement`.

## Prefect automation
```bash
python -m src.flow
```

## API
Train first, then:
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
In a second terminal, send two valid requests and one invalid request:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"record_id":"demo1","field_area":2.0,"soil_moisture":25,"forecast_temperature":32,"forecast_rainfall":4,"wind_speed":10,"crop_stage":3,"irrigation_efficiency":80,"sandy_soil":1}'
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"record_id":"demo2","field_area":4.2,"soil_moisture":16,"forecast_temperature":39,"forecast_rainfall":1,"wind_speed":22,"crop_stage":5,"irrigation_efficiency":70,"sandy_soil":0}'
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"record_id":"bad1","field_area":0,"soil_moisture":25,"forecast_temperature":32,"forecast_rainfall":4,"wind_speed":10,"crop_stage":3,"irrigation_efficiency":80,"sandy_soil":1}'
```
Invalid payloads return HTTP 422. Also check `GET /health`.

## Batch prediction
```bash
python -m src.predict --input data/raw/v1.csv --output predictions.csv
```
Output columns are `record_id,prediction`.

## Tests
```bash
pytest -q
```

## Important submission notes
1. Commit the complete folder to your own GitHub repository.
2. Run the pipeline and capture MLflow UI, Prefect run, CI Actions and API client outputs.
3. Include generated `mlruns/`, final model and `reports/metrics.json` if required by your examiner; large MLflow artifacts may instead be retained in Git LFS or attached as release artifacts.
4. Do not claim a GitHub deployment or registered model until you have actually pushed/configured it. This starter project registers experiment runs in MLflow tracking; configure a model registry backend to register a production model version.
