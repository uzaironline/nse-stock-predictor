"""
Data Fetcher — Historical & snapshot data from Yahoo Finance (NSE stocks).

Primary data source: yfinance (no API key needed).
Falls back gracefully on network errors with retry logic.
"""

import time
from typing import Optional

import pandas as pd
import yfinance as yf

from config.settings import DEFAULT_INTERVAL, DEFAULT_PERIOD
from utils.logger import system_logger

# Maximum retries on transient failures
_MAX_RETRIES = 3
_RETRY_DELAY_SEC = 2


class DataFetcher:
    """
    Fetch historical OHLCV data for NSE stocks via Yahoo Finance.

    Usage::

        fetcher = DataFetcher()
        df = fetcher.fetch_historical("RELIANCE.NS", period="60d", interval="5m")
    """

    def fetch_historical(
        self,
        symbol: str,
        period: str = DEFAULT_PERIOD,
        interval: str = DEFAULT_INTERVAL,
    ) -> pd.DataFrame:
        """
        Download historical candle data.

        Args:
            symbol:   Yahoo Finance symbol (e.g. "RELIANCE.NS").
            period:   Lookback period string ("1d", "5d", "60d", etc.).
            interval: Candle interval ("1m", "5m", "15m", "1h", "1d").

        Returns:
            DataFrame with columns [Open, High, Low, Close, Volume]
            indexed by datetime.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        system_logger.info(
            "Fetching historical data: %s  period=%s  interval=%s",
            symbol, period, interval,
        )

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(period=period, interval=interval)

                if df.empty:
                    system_logger.warning(
                        "Empty dataframe for %s (attempt %d/%d)",
                        symbol, attempt, _MAX_RETRIES,
                    )
                    time.sleep(_RETRY_DELAY_SEC)
                    continue

                # Keep only OHLCV columns
                df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
                df.dropna(inplace=True)

                system_logger.info(
                    "Fetched %d rows for %s (%s to %s)",
                    len(df), symbol,
                    df.index.min().strftime("%Y-%m-%d %H:%M"),
                    df.index.max().strftime("%Y-%m-%d %H:%M"),
                )
                return df

            except Exception as exc:
                system_logger.error(
                    "Fetch error for %s (attempt %d/%d): %s",
                    symbol, attempt, _MAX_RETRIES, exc,
                )
                time.sleep(_RETRY_DELAY_SEC)

        raise RuntimeError(
            f"Failed to fetch data for {symbol} after {_MAX_RETRIES} retries"
        )

    def fetch_latest(
        self, symbol: str, interval: str = DEFAULT_INTERVAL
    ) -> pd.DataFrame:
        """
        Fetch the most recent trading day's data (used for live predictions).

        Returns:
            DataFrame with latest day's OHLCV candles.
        """
        return self.fetch_historical(symbol, period="1d", interval=interval)

    def fetch_multiple(
        self,
        symbols: list[str],
        period: str = DEFAULT_PERIOD,
        interval: str = DEFAULT_INTERVAL,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetch data for multiple symbols.

        Returns:
            Dict mapping symbol → DataFrame. Symbols that fail are skipped.
        """
        results: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                results[sym] = self.fetch_historical(sym, period, interval)
            except RuntimeError:
                system_logger.warning("Skipping %s (fetch failed)", sym)
        return results
