
import pandas as pd
import mlflow.sklearn

def test_champion_model_prediction():

    model = mlflow.sklearn.load_model(
        "models:/California_Housing_Predictor@champion"
    )

    sample = pd.DataFrame([{
        "MedInc": 8.3252,
        "HouseAge": 41,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23
    }])

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] > 0
