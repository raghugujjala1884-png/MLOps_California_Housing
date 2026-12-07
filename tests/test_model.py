
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def test_model_prediction():

    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train)

    sample = X_test.head(1)
    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] > 0
