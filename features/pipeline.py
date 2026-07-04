"""
Feature Pipeline — Orchestrates all feature generators into a single
callable pipeline. Handles NaN cleanup and feature ordering.
"""

import pandas as pd

from features.technical_indicators import TechnicalIndicators
from features.microstructure import MicrostructureFeatures
from features.time_features import TimeFeatures
from utils.logger import system_logger


class FeaturePipeline:
    """
    Run all feature generators in sequence and return a clean feature matrix.

    Usage::

        pipeline = FeaturePipeline()
        enriched_df = pipeline.generate(ohlcv_df)
    """

    def __init__(self):
        self._tech = TechnicalIndicators()
        self._micro = MicrostructureFeatures()
        self._time = TimeFeatures()

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature generators to the input OHLCV DataFrame.

        Steps:
          1. Compute technical indicators
          2. Compute microstructure features
          3. Compute time features
          4. Drop rows with NaN (from indicator warm-up periods)

        Returns:
            DataFrame with all features appended (NaN-free).
        """
        initial_cols = set(df.columns)

        # Step 1: Technical indicators (RSI, MACD, BB, etc.)
        df = self._tech.compute_all(df)

        # Step 2: Microstructure features (velocity, imbalance, etc.)
        df = self._micro.compute_all(df)

        # Step 3: Time features (cyclical encoding, session flags)
        df = self._time.compute_all(df)

        # Step 4: Clean up NaN rows produced by rolling windows
        before = len(df)
        df.dropna(inplace=True)
        dropped = before - len(df)

        new_features = sorted(set(df.columns) - initial_cols)
        system_logger.info(
            "Feature pipeline: generated %d features, dropped %d warm-up rows, "
            "%d rows remaining",
            len(new_features), dropped, len(df),
        )
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """
        Return list of feature column names (excludes OHLCV, target, Volume).
        Call this AFTER generate().
        """
        exclude = {"Open", "High", "Low", "Close", "Volume", "target"}
        return [c for c in df.columns if c not in exclude]
