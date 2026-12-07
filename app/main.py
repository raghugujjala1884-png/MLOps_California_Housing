
import joblib
import pandas as pd

from pathlib import Path
from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(title="California Housing Prediction API")


@lru_cache(maxsize=1)
def get_model():
    model_path = Path(__file__).parent / "model" / "model.joblib"
    return joblib.load(model_path)


class HousingInput(BaseModel):
    MedInc: float = Field(gt=0)
    HouseAge: float = Field(gt=0)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float
    Longitude: float


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "loaded"}


@app.post("/predict")
def predict(data: HousingInput):
    model = get_model()
    input_data = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_data)

    return {
        "predicted_house_value": float(prediction[0]),
        "unit": "100,000 USD"
    }
