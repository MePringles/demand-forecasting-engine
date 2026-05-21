"""
Data loading and feature engineering utilities for demand forecasting.
"""

import pandas as pd
import numpy as np
from typing import Tuple


def load_data(path: str) -> pd.DataFrame:
    """
    Load demand CSV, parse the date column, and set it as the index.

    Parameters
    ----------
    path : str — file path to demand_data.csv

    Returns
    -------
    pd.DataFrame with DatetimeIndex sorted ascending
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Augment a demand DataFrame with lag and rolling-window features.

    Added columns:
        lag_7, lag_14, lag_30      — demand N days ago
        rolling_mean_7             — 7-day rolling average (min 1 obs)
        rolling_mean_14            — 14-day rolling average (min 1 obs)
        dow_*                      — one-hot day-of-week dummies
        month_*                    — one-hot month dummies

    Parameters
    ----------
    df : pd.DataFrame with DatetimeIndex and a 'demand' column

    Returns
    -------
    pd.DataFrame with additional feature columns (NaNs dropped)
    """
    df = df.copy()

    # Lag features
    df["lag_7"] = df["demand"].shift(7)
    df["lag_14"] = df["demand"].shift(14)
    df["lag_30"] = df["demand"].shift(30)

    # Rolling statistics
    df["rolling_mean_7"] = df["demand"].shift(1).rolling(window=7, min_periods=1).mean()
    df["rolling_mean_14"] = df["demand"].shift(1).rolling(window=14, min_periods=1).mean()

    # Calendar dummies
    df["dow"] = df.index.dayofweek
    df["month_num"] = df.index.month

    dow_dummies = pd.get_dummies(df["dow"], prefix="dow", drop_first=True)
    month_dummies = pd.get_dummies(df["month_num"], prefix="month", drop_first=True)

    df = pd.concat([df, dow_dummies, month_dummies], axis=1)
    df = df.drop(columns=["dow", "month_num"])

    # Drop rows where lag features are NaN (first 30 days)
    df = df.dropna(subset=["lag_7", "lag_14", "lag_30"])

    return df


def train_test_split_ts(
    df: pd.DataFrame, test_days: int = 90
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Time-aware train/test split — last `test_days` rows become the test set.
    No shuffling; chronological order is preserved.

    Parameters
    ----------
    df : pd.DataFrame with DatetimeIndex
    test_days : int — number of trailing days to hold out as test

    Returns
    -------
    (train_df, test_df) tuple
    """
    if len(df) <= test_days:
        raise ValueError(
            f"Dataset has only {len(df)} rows; test_days={test_days} is too large."
        )
    train = df.iloc[:-test_days]
    test = df.iloc[-test_days:]
    return train, test
