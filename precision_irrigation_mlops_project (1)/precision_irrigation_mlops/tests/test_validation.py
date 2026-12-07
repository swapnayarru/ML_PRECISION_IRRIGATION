from fastapi.testclient import TestClient
from src.api import app
client = TestClient(app)

def valid_payload():
    return {"record_id":"test1","field_area":2.0,"soil_moisture":25,
            "forecast_temperature":32,"forecast_rainfall":4,"wind_speed":10,
            "crop_stage":3,"irrigation_efficiency":80,"sandy_soil":1}

def test_valid_input_schema():
    response = client.post("/predict", json=valid_payload())
    # 503 is acceptable before a model has been trained; schema must accept the request.
    assert response.status_code in (200, 503)

def test_invalid_nonpositive_area():
    payload = valid_payload(); payload["field_area"] = 0
    assert client.post("/predict", json=payload).status_code == 422

def test_invalid_efficiency():
    payload = valid_payload(); payload["irrigation_efficiency"] = 100
    assert client.post("/predict", json=payload).status_code == 422
