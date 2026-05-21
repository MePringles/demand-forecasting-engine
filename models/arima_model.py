"""
ARIMA baseline forecaster using statsmodels.

ARIMA(5, 1, 0):
  - p=5: uses 5 lagged observations (captures weekly-ish patterns)
  - d=1: first-order differencing to remove the upward trend
  - q=0: no moving-average component (keeps it simple as a baseline)
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


class ARIMAForecaster:
    """
    Thin wrapper around statsmodels ARIMA for rolling-horizon evaluation.

    Usage
    -----
    forecaster = ARIMAForecaster()
    forecaster.fit(train_series)
    preds = forecaster.predict(steps=90)
    """

    ORDER = (5, 1, 0)

    def __init__(self) -> None:
        self._result = None
        self._train_series: pd.Series | None = None

    def fit(self, train_series: pd.Series) -> "ARIMAForecaster":
        """
        Fit ARIMA(5,1,0) to a univariate demand series.

        Parameters
        ----------
        train_series : pd.Series — daily demand values with a DatetimeIndex
        """
        self._train_series = train_series.copy().astype(float)
        model = ARIMA(self._train_series, order=self.ORDER)
        self._result = model.fit()
        return self

    def predict(self, steps: int) -> np.ndarray:
        """
        Forecast `steps` periods ahead from the end of the training series.

        Parameters
        ----------
        steps : int — number of days to forecast

        Returns
        -------
        np.ndarray of shape (steps,) with point forecasts
        """
        if self._result is None:
            raise RuntimeError("Call fit() before predict().")

        forecast = self._result.forecast(steps=steps)
        return np.array(forecast)

    def summary(self) -> str:
        """Return statsmodels model summary as a string."""
        if self._result is None:
            return "Model not fitted yet."
        return str(self._result.summary())
