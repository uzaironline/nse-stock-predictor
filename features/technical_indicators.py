"""
Technical Indicators — RSI, MACD, VWAP, Bollinger Bands, EMAs, and more.

All functions operate on a pandas DataFrame containing OHLCV columns
and return the same DataFrame with new indicator columns appended.
"""

import numpy as np
import pandas as pd

from config.settings import (
    ATR_PERIOD,
    BB_PERIOD,
    BB_STD,
    EMA_PERIODS,
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    RSI_PERIOD,
    SMA_PERIODS,
    STOCH_PERIOD,
    VOLUME_SMA_PERIOD,
)


class TechnicalIndicators:
    """Compute a comprehensive set of technical indicators on OHLCV data."""

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply every indicator and return the enriched DataFrame."""
        df = df.copy()
        df = self.add_rsi(df)
        df = self.add_macd(df)
        df = self.add_bollinger_bands(df)
        df = self.add_ema(df)
        df = self.add_sma(df)
        df = self.add_vwap(df)
        df = self.add_atr(df)
        df = self.add_stochastic(df)
        df = self.add_volume_features(df)
        df = self.add_momentum(df)
        return df

    # ── RSI ──────────────────────────────────────────────────

    @staticmethod
    def add_rsi(df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
        """Relative Strength Index (Wilder's smoothing)."""
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

        rs = avg_gain / (avg_loss + 1e-10)
        df["rsi"] = 100 - (100 / (1 + rs))
        return df

    # ── MACD ─────────────────────────────────────────────────

    @staticmethod
    def add_macd(
        df: pd.DataFrame,
        fast: int = MACD_FAST,
        slow: int = MACD_SLOW,
        signal: int = MACD_SIGNAL,
    ) -> pd.DataFrame:
        """MACD line, signal line, and histogram."""
        ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]
        return df

    # ── Bollinger Bands ──────────────────────────────────────

    @staticmethod
    def add_bollinger_bands(
        df: pd.DataFrame,
        period: int = BB_PERIOD,
        std_dev: float = BB_STD,
    ) -> pd.DataFrame:
        """Bollinger Bands (upper, middle, lower) and %B width."""
        sma = df["Close"].rolling(window=period).mean()
        std = df["Close"].rolling(window=period).std()

        df["bb_upper"] = sma + std_dev * std
        df["bb_middle"] = sma
        df["bb_lower"] = sma - std_dev * std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (df["bb_middle"] + 1e-10)
        df["bb_pct"] = (df["Close"] - df["bb_lower"]) / (
            df["bb_upper"] - df["bb_lower"] + 1e-10
        )
        return df

    # ── Exponential Moving Averages ──────────────────────────

    @staticmethod
    def add_ema(df: pd.DataFrame, periods: list[int] = None) -> pd.DataFrame:
        """EMA for each specified period."""
        periods = periods or EMA_PERIODS
        for p in periods:
            df[f"ema_{p}"] = df["Close"].ewm(span=p, adjust=False).mean()
        return df

    # ── Simple Moving Averages ───────────────────────────────

    @staticmethod
    def add_sma(df: pd.DataFrame, periods: list[int] = None) -> pd.DataFrame:
        """SMA for each specified period."""
        periods = periods or SMA_PERIODS
        for p in periods:
            df[f"sma_{p}"] = df["Close"].rolling(window=p).mean()
        return df

    # ── VWAP ─────────────────────────────────────────────────

    @staticmethod
    def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
        """
        Volume-Weighted Average Price.
        Resets daily for intraday data; cumulative otherwise.
        """
        typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
        cum_tp_vol = (typical_price * df["Volume"]).cumsum()
        cum_vol = df["Volume"].cumsum()
        df["vwap"] = cum_tp_vol / (cum_vol + 1e-10)
        return df

    # ── ATR ──────────────────────────────────────────────────

    @staticmethod
    def add_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.DataFrame:
        """Average True Range — volatility measure."""
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift(1)).abs()
        low_close = (df["Low"] - df["Close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"] = true_range.ewm(span=period, adjust=False).mean()
        return df

    # ── Stochastic Oscillator ────────────────────────────────

    @staticmethod
    def add_stochastic(df: pd.DataFrame, period: int = STOCH_PERIOD) -> pd.DataFrame:
        """%K and %D of Stochastic Oscillator."""
        lowest_low = df["Low"].rolling(window=period).min()
        highest_high = df["High"].rolling(window=period).max()
        df["stoch_k"] = (
            100 * (df["Close"] - lowest_low) / (highest_high - lowest_low + 1e-10)
        )
        df["stoch_d"] = df["stoch_k"].rolling(window=3).mean()
        return df

    # ── Volume Features ──────────────────────────────────────

    @staticmethod
    def add_volume_features(
        df: pd.DataFrame,
        sma_period: int = VOLUME_SMA_PERIOD,
    ) -> pd.DataFrame:
        """Volume SMA and spike ratio."""
        df["volume_sma"] = df["Volume"].rolling(window=sma_period).mean()
        df["volume_ratio"] = df["Volume"] / (df["volume_sma"] + 1e-10)
        return df

    # ── Momentum ─────────────────────────────────────────────

    @staticmethod
    def add_momentum(df: pd.DataFrame) -> pd.DataFrame:
        """Rate-of-change and price momentum features."""
        df["roc_5"] = df["Close"].pct_change(periods=5) * 100
        df["roc_10"] = df["Close"].pct_change(periods=10) * 100
        df["momentum_3"] = df["Close"] - df["Close"].shift(3)
        df["momentum_5"] = df["Close"] - df["Close"].shift(5)
        return df
