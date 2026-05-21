"""
Facebook Prophet forecaster.

Prophet handles:
  - Non-linear trends with automatic change-point detection
  - Weekly and yearly seasonality out of the box
  - Holiday effects (optional)
  - Confidence intervals (uncertainty estimation)

This makes it a strong practical baseline for business demand forecasting.
"""

import numpy as np
import pandas as pd

try:
    from prophet import Prophet  # type: ignore
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


class ProphetForecaster:
    """
    Wrapper around Facebook Prophet for daily demand forecasting.

    Usage
    -----
    forecaster = ProphetForecaster()
    forecaster.fit(train_df)          # train_df must have columns: date, demand
    forecast = forecaster.predict(periods=90)
    """

    def __init__(self) -> None:
        if not PROPHET_AVAILABLE:
            raise ImportError(
                "prophet is not installed. Run: pip install prophet"
            )
        self._model: Prophet | None = None
        self._last_date: pd.Timestamp | None = None

    def fit(self, train_df: pd.DataFrame) -> "ProphetForecaster":
        """
        Fit Prophet to a demand DataFrame.

        Parameters
        ----------
        train_df : pd.DataFrame
            Must contain either:
              - columns 'date' and 'demand', OR
              - a DatetimeIndex and a 'demand' column
            Prophet expects columns 'ds' (date) and 'y' (target).
        """
        df = train_df.copy()

        # Normalise to Prophet's expected schema
        if "date" in df.columns:
            prophet_df = df.rename(columns={"date": "ds", "demand": "y"})[["ds", "y"]]
        else:
            prophet_df = df.reset_index().rename(
                columns={df.index.name or "date": "ds", "demand": "y"}
            )[["ds", "y"]]

        prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
        self._last_date = prophet_df["ds"].max()

        self._model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",  # demand multiplies, not adds
            interval_width=0.95,
        )
        self._model.fit(prophet_df)
        return self

    def predict(self, periods: int) -> pd.DataFrame:
        """
        Forecast `periods` days ahead.

        Parameters
        ----------
        periods : int — number of days to forecast from the day after training ends

        Returns
        -------
        pd.DataFrame with columns: ds, yhat, yhat_lower, yhat_upper
        """
        if self._model is None:
            raise RuntimeError("Call fit() before predict().")

        future = self._model.make_future_dataframe(periods=periods, freq="D")
        forecast = self._model.predict(future)

        # Return only the forecast horizon (not historical fitted values)
        result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)
        result = result.reset_index(drop=True)

        # Clip negatives — demand cannot be negative
        for col in ["yhat", "yhat_lower", "yhat_upper"]:
            result[col] = result[col].clip(lower=0)

        return result
