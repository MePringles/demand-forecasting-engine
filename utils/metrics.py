"""
Evaluation metrics for time series forecasting models.
"""

import numpy as np
from typing import Dict


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error — penalises large errors more heavily."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray, epsilon: float = 1e-8) -> float:
    """Mean Absolute Percentage Error — scale-independent, expressed as a percentage."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    return float(np.mean(np.abs((actual - predicted) / (actual + epsilon))) * 100)


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error — robust to outliers, same unit as demand."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    return float(np.mean(np.abs(actual - predicted)))


def evaluate_all(actual: np.ndarray, predicted: np.ndarray, model_name: str) -> Dict:
    """
    Compute RMSE, MAPE, and MAE for a forecast and return as a dict.

    Parameters
    ----------
    actual : array-like  — ground-truth demand values
    predicted : array-like — model forecast values
    model_name : str — label for the model

    Returns
    -------
    dict with keys: model, rmse, mape, mae
    """
    return {
        "model": model_name,
        "rmse": round(rmse(actual, predicted), 4),
        "mape": round(mape(actual, predicted), 4),
        "mae": round(mae(actual, predicted), 4),
    }
