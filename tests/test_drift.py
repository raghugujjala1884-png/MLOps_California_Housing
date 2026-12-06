
import numpy as np
import pandas as pd
from src.drift import calculate_psi, monitor_data_drift


def test_psi_without_drift():
    reference = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    current = reference.copy()

    psi = calculate_psi(reference, current)

    assert psi == 0.0


def test_drift_detection():
    reference = pd.DataFrame({
        "MedInc": np.arange(1, 101)
    })

    current = pd.DataFrame({
        "MedInc": np.arange(100, 200)
    })

    report = monitor_data_drift(reference, current)

    assert report.iloc[0]["Status"] == "Drift Detected"
