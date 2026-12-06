
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def calculate_psi(expected, actual, bins=10):

    breakpoints = np.percentile(
        expected, np.linspace(0, 100, bins + 1)
    )

    breakpoints = np.unique(breakpoints)

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    epsilon = 0.0001

    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)

    return np.sum(
        (actual_pct - expected_pct)
        * np.log(actual_pct / expected_pct)
    )


def monitor_data_drift(reference_data, current_data, threshold=0.2):

    results = []

    for column in reference_data.columns:

        psi = calculate_psi(
            reference_data[column].values,
            current_data[column].values
        )

        status = "Drift Detected" if psi >= threshold else "No Drift"

        results.append({
            "Feature": column,
            "PSI": round(psi, 4),
            "Status": status
        })

    report = pd.DataFrame(results)

    return report


if __name__ == "__main__":

    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    X = df.drop("MedHouseVal", axis=1)

    X_train, X_test, _, _ = train_test_split(
        X, df["MedHouseVal"], test_size=0.2, random_state=42
    )

    production_data = X_test.sample(n=2000, random_state=42)

    report = monitor_data_drift(X_train, production_data)

    print(report.to_string(index=False))
