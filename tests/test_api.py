
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

valid_payload = {
    "cards_attached": 250,
    "working_hours": 8,
    "biometric_failures": 5,
    "temp_c": 32.5,
    "stock_kg_morning": 500,
    "days_to_month_end": 10,
    "shop_area": "urban",
    "block": "Block North"
}


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_prediction():
    response = client.post("/predict", json=valid_payload)

    assert response.status_code == 200
    assert "prediction" in response.json()
    assert isinstance(response.json()["prediction"], float)


def test_invalid_cards():
    payload = valid_payload.copy()
    payload["cards_attached"] = 99

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

def test_invalid_temperature():
    payload = valid_payload.copy()
    payload["temp_c"] = 76

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

def test_extra_field():
    payload = valid_payload.copy()
    payload["extra_feature"] = 123

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

def test_missing_field():
    payload = valid_payload.copy()
    del payload["block"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
