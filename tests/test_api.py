
from fastapi.testclient import TestClient
from app.main import app
import app.main as main


client = TestClient(app)


class MockModel:
    def predict(self, data):
        return [4.25]


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_model",
        lambda: MockModel()
    )

    payload = {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["predicted_house_value"] == 4.25
