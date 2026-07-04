"""
Data Preprocessor — Cleaning, normalization, and target label generation.

Converts raw OHLCV data into ML-ready format:
  1. Handle missing values
  2. Remove statistical outliers (optional)
  3. Generate target labels (UP / DOWN / SIDEWAYS)
  4. Normalize / scale features
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config.settings import (
    LABEL_MAP,
    PREDICTION_HORIZON,
    SIDEWAYS_THRESHOLD,
)
from utils.logger import system_logger


class DataPreprocessor:
    """
    Clean raw OHLCV data and produce target labels for supervised learning.
    """

    def __init__(self, scaler: Optional[StandardScaler] = None):
        self.scaler = scaler or StandardScaler()
        self._is_fitted = False

    # ── Cleaning ─────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw OHLCV data:
          - Forward-fill missing OHLC prices
          - Zero-fill missing volume
          - Drop any remaining NaN rows
        """
        df = df.copy()
        price_cols = ["Open", "High", "Low", "Close"]
        df[price_cols] = df[price_cols].ffill()
        df["Volume"] = df["Volume"].fillna(0)
        df.dropna(inplace=True)

        system_logger.debug("Cleaned data: %d rows remaining", len(df))
        return df

    # ── Outlier Removal ──────────────────────────────────────

    @staticmethod
    def remove_outliers(
        df: pd.DataFrame,
        column: str = "Close",
        iqr_factor: float = 3.0,
    ) -> pd.DataFrame:
        """
        Remove rows where `column` falls outside IQR × iqr_factor.
        Uses a loose factor (3.0) to avoid removing legitimate large moves.
        """
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr

        before = len(df)
        df = df[(df[column] >= lower) & (df[column] <= upper)].copy()
        removed = before - len(df)

        if removed > 0:
            system_logger.info(
                "Removed %d outlier rows (IQR×%.1f on %s)", removed, iqr_factor, column,
            )
        return df

    # ── Target Labels ────────────────────────────────────────

    def generate_labels(
        self,
        df: pd.DataFrame,
        horizon: int = PREDICTION_HORIZON,
        threshold: float = SIDEWAYS_THRESHOLD,
    ) -> pd.DataFrame:
        """
        Create a target column based on future price change.

        Logic:
          future_return = (Close[t+horizon] - Close[t]) / Close[t]
          if future_return >  threshold → UP   (2)
          if future_return < -threshold → DOWN (0)
          else                          → SIDEWAYS (1)

        Args:
            df:        DataFrame with a "Close" column.
            horizon:   Number of candles to look ahead.
            threshold: Minimum abs(return) for a directional label.

        Returns:
            DataFrame with added "target" column (int-encoded).
        """
        df = df.copy()
        df["future_return"] = (
            df["Close"].shift(-horizon) / df["Close"] - 1.0
        )

        conditions = [
            df["future_return"] > threshold,
            df["future_return"] < -threshold,
        ]
        choices = [LABEL_MAP["UP"], LABEL_MAP["DOWN"]]
        df["target"] = np.select(conditions, choices, default=LABEL_MAP["SIDEWAYS"])
        df["target"] = df["target"].astype(int)

        # Drop rows where target can't be computed (tail)
        df.dropna(subset=["future_return"], inplace=True)
        df.drop(columns=["future_return"], inplace=True)

        counts = df["target"].value_counts().to_dict()
        system_logger.info("Label distribution: %s", counts)
        return df

    # ── Normalization ────────────────────────────────────────

    def fit_scaler(self, X: pd.DataFrame) -> "DataPreprocessor":
        """Fit the StandardScaler on training features."""
        self.scaler.fit(X)
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Scale features using the fitted scaler."""
        if not self._is_fitted:
            raise RuntimeError("Scaler not fitted. Call fit_scaler() first.")
        scaled = self.scaler.transform(X)
        return pd.DataFrame(scaled, columns=X.columns, index=X.index)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit_scaler(X)
        return self.transform(X)

    # ── Full Pipeline ────────────────────────────────────────

    def prepare(
        self,
        df: pd.DataFrame,
        remove_outliers: bool = False,
    ) -> pd.DataFrame:
        """
        Run the full preprocessing pipeline:
          clean → (optional outlier removal) → generate labels
        """
        df = self.clean(df)
        if remove_outliers:
            df = self.remove_outliers(df)
        df = self.generate_labels(df)
        return df
