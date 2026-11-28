"""
Live Feed — Continuous polling for near-real-time market data.

Uses Yahoo Finance as the data source with configurable poll intervals.
Designed as an async loop that calls registered callbacks on each new bar.
"""

import asyncio
from typing import Callable, Optional

import pandas as pd

from data.fetcher import DataFetcher
from config.settings import DEFAULT_INTERVAL, LIVE_POLL_INTERVAL_SEC
from utils.logger import system_logger


class LiveFeed:
    """
    Polls latest candle data at regular intervals and pushes updates
    to registered callback functions.

    Usage::

        async def on_new_data(symbol: str, df: pd.DataFrame):
            print(f"New data for {symbol}: {len(df)} rows")

        feed = LiveFeed(symbols=["RELIANCE.NS"], interval="5m")
        feed.register_callback(on_new_data)
        await feed.start()
    """

    def __init__(
        self,
        symbols: list[str],
        interval: str = DEFAULT_INTERVAL,
        poll_interval: int = LIVE_POLL_INTERVAL_SEC,
    ):
        self.symbols = symbols
        self.interval = interval
        self.poll_interval = poll_interval
        self._fetcher = DataFetcher()
        self._callbacks: list[Callable] = []
        self._running = False
        self._last_timestamps: dict[str, Optional[pd.Timestamp]] = {
            s: None for s in symbols
        }

    def register_callback(self, callback: Callable) -> None:
        """Register an async callback: callback(symbol, df) → None."""
        self._callbacks.append(callback)

    async def start(self) -> None:
        """Start the polling loop (runs until stop() is called)."""
        self._running = True
        system_logger.info(
            "LiveFeed started — polling %d symbols every %ds",
            len(self.symbols), self.poll_interval,
        )

        while self._running:
            for symbol in self.symbols:
                try:
                    df = self._fetcher.fetch_latest(symbol, self.interval)

                    if df.empty:
                        continue

                    latest_ts = df.index[-1]

                    # Only push if there's a genuinely new candle
                    if (
                        self._last_timestamps[symbol] is None
                        or latest_ts > self._last_timestamps[symbol]
                    ):
                        self._last_timestamps[symbol] = latest_ts

                        for cb in self._callbacks:
                            try:
                                await cb(symbol, df)
                            except Exception as exc:
                                system_logger.error(
                                    "Callback error for %s: %s", symbol, exc,
                                )

                except Exception as exc:
                    system_logger.error(
                        "LiveFeed poll error for %s: %s", symbol, exc,
                    )

            await asyncio.sleep(self.poll_interval)

    def stop(self) -> None:
        """Signal the polling loop to stop."""
        self._running = False
        system_logger.info("LiveFeed stopped")

    @property
    def is_running(self) -> bool:
        return self._running
