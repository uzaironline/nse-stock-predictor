"""
Time Features — Cyclical intraday time encoding and session flags.

Encodes temporal patterns that affect intraday price behaviour:
  - Opening volatility (first 15 min)
  - Lunch-hour lull
  - Closing momentum (last 15 min)
"""

import numpy as np
import pandas as pd

from config.settings import (
    MARKET_CLOSE_HOUR,
    MARKET_CLOSE_MINUTE,
    MARKET_OPEN_HOUR,
    MARKET_OPEN_MINUTE,
)


class TimeFeatures:
    """Compute time-based features from a datetime-indexed DataFrame."""

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all time features."""
        df = df.copy()
        df = self.add_cyclical_time(df)
        df = self.add_session_flags(df)
        df = self.add_market_position(df)
        return df

    # ── Cyclical Time Encoding ───────────────────────────────

    @staticmethod
    def add_cyclical_time(df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode hour and minute as sin/cos to capture cyclical patterns.
        This prevents the model from treating 09:15 and 15:30 as linearly distant.
        """
        idx = df.index

        # Hour (0–23)
        hour = idx.hour + idx.minute / 60.0
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

        # Minute within hour (0–59)
        minute = idx.minute
        df["minute_sin"] = np.sin(2 * np.pi * minute / 60.0)
        df["minute_cos"] = np.cos(2 * np.pi * minute / 60.0)

        # Day of week (0=Monday, 4=Friday)
        dow = idx.dayofweek
        df["dow_sin"] = np.sin(2 * np.pi * dow / 5.0)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 5.0)

        return df

    # ── Session Flags ────────────────────────────────────────

    @staticmethod
    def add_session_flags(df: pd.DataFrame) -> pd.DataFrame:
        """
        Binary flags for market micro-sessions (IST):
          - opening_15min:  09:15–09:30 (high volatility)
          - morning_session: 09:30–12:00
          - lunch_hour:     12:00–13:00 (low activity)
          - afternoon:      13:00–14:30
          - closing_15min:  15:15–15:30 (expiry / squaring off)
        """
        idx = df.index
        time_minutes = idx.hour * 60 + idx.minute

        market_open = MARKET_OPEN_HOUR * 60 + MARKET_OPEN_MINUTE  # 555
        market_close = MARKET_CLOSE_HOUR * 60 + MARKET_CLOSE_MINUTE  # 930

        df["is_opening_15min"] = (
            (time_minutes >= market_open) & (time_minutes < market_open + 15)
        ).astype(int)

        df["is_morning"] = (
            (time_minutes >= market_open + 15) & (time_minutes < 720)  # 12:00
        ).astype(int)

        df["is_lunch_hour"] = (
            (time_minutes >= 720) & (time_minutes < 780)  # 12:00–13:00
        ).astype(int)

        df["is_afternoon"] = (
            (time_minutes >= 780) & (time_minutes < market_close - 15)
        ).astype(int)

        df["is_closing_15min"] = (
            (time_minutes >= market_close - 15) & (time_minutes <= market_close)
        ).astype(int)

        return df

    # ── Market Position ──────────────────────────────────────

    @staticmethod
    def add_market_position(df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalized position within the trading day [0.0 – 1.0].
        0.0 = market open, 1.0 = market close.
        """
        idx = df.index
        time_minutes = idx.hour * 60 + idx.minute
        market_open = MARKET_OPEN_HOUR * 60 + MARKET_OPEN_MINUTE
        market_close = MARKET_CLOSE_HOUR * 60 + MARKET_CLOSE_MINUTE
        duration = market_close - market_open

        position = (time_minutes - market_open) / (duration + 1e-10)
        df["market_position"] = np.clip(position, 0.0, 1.0)
        return df
