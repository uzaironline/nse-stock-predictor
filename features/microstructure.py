"""
Market Microstructure Features — Price velocity, volume imbalance,
candle structure analysis.

These features capture short-term market dynamics beyond standard
technical indicators, useful for intraday prediction.
"""

import numpy as np
import pandas as pd


class MicrostructureFeatures:
    """Compute microstructure-level features from OHLCV data."""

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all microstructure features."""
        df = df.copy()
        df = self.add_price_velocity(df)
        df = self.add_price_acceleration(df)
        df = self.add_volume_imbalance(df)
        df = self.add_candle_features(df)
        df = self.add_spread_proxy(df)
        return df

    # ── Price Velocity ───────────────────────────────────────

    @staticmethod
    def add_price_velocity(df: pd.DataFrame) -> pd.DataFrame:
        """
        Rate of price change over short windows.
        Velocity = (Close[t] - Close[t-n]) / n
        """
        for n in [1, 3, 5]:
            df[f"price_velocity_{n}"] = (
                df["Close"] - df["Close"].shift(n)
            ) / n
        return df

    # ── Price Acceleration ───────────────────────────────────

    @staticmethod
    def add_price_acceleration(df: pd.DataFrame) -> pd.DataFrame:
        """
        Second derivative of price — change in velocity.
        Detects momentum shifts.
        """
        velocity = df["Close"].diff()
        df["price_acceleration"] = velocity.diff()
        return df

    # ── Volume Imbalance ─────────────────────────────────────

    @staticmethod
    def add_volume_imbalance(df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify volume as buying or selling pressure based on candle direction,
        then compute a rolling imbalance ratio.

        buy_volume:  Volume on green candles (Close > Open)
        sell_volume: Volume on red candles (Close < Open)
        """
        is_green = (df["Close"] >= df["Open"]).astype(float)
        buy_vol = df["Volume"] * is_green
        sell_vol = df["Volume"] * (1 - is_green)

        # Rolling sums over 10 periods
        window = 10
        rolling_buy = buy_vol.rolling(window=window).sum()
        rolling_sell = sell_vol.rolling(window=window).sum()

        # Imbalance: +1 → all buying, -1 → all selling
        total = rolling_buy + rolling_sell + 1e-10
        df["volume_imbalance"] = (rolling_buy - rolling_sell) / total
        return df

    # ── Candle Body / Wick Analysis ─────────────────────────

    @staticmethod
    def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Candle structure features:
          - body_ratio: |Close - Open| / (High - Low)
          - upper_wick_ratio: (High - max(Open,Close)) / (High - Low)
          - lower_wick_ratio: (min(Open,Close) - Low)  / (High - Low)
        """
        hl_range = df["High"] - df["Low"] + 1e-10  # avoid division by zero

        df["candle_body_ratio"] = (df["Close"] - df["Open"]).abs() / hl_range
        df["upper_wick_ratio"] = (
            df["High"] - df[["Open", "Close"]].max(axis=1)
        ) / hl_range
        df["lower_wick_ratio"] = (
            df[["Open", "Close"]].min(axis=1) - df["Low"]
        ) / hl_range
        return df

    # ── Spread Proxy ─────────────────────────────────────────

    @staticmethod
    def add_spread_proxy(df: pd.DataFrame) -> pd.DataFrame:
        """
        Proxy for bid-ask spread using High-Low range as a fraction of price.
        (Actual bid-ask data requires Level 2 feeds.)
        """
        df["spread_proxy"] = (df["High"] - df["Low"]) / (df["Close"] + 1e-10)
        return df
