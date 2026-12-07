
import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# Configure MLflow tracking
mlflow.set_tracking_uri(
    "sqlite:////content/drive/MyDrive/MLOps_California_Housing/mlflow.db"
)

# Load the champion model
model = mlflow.sklearn.load_model(
    "models:/California_Housing_Predictor@champion"
)

app = FastAPI(title="California Housing Prediction API")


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
    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    return {
        "predicted_house_value": float(prediction[0]),
        "unit": "100,000 USD"
    }
