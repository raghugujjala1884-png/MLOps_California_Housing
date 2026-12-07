
import os
from functools import lru_cache

import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(title="California Housing Prediction API")


@lru_cache(maxsize=1)
def get_model():
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:////content/drive/MyDrive/MLOps_California_Housing/mlflow.db"
    )

    mlflow.set_tracking_uri(tracking_uri)

    model_uri = os.getenv(
        "MODEL_URI",
        "models:/California_Housing_Predictor@champion"
    )

    return mlflow.sklearn.load_model(model_uri)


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
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: HousingInput):
    model = get_model()

    input_data = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_data)

    return {
        "predicted_house_value": float(prediction[0]),
        "unit": "100,000 USD"
    }
