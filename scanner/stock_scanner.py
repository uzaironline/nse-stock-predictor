"""
Stock Scanner — Finds high-probability trading opportunities
across the NIFTY50 universe.

Scans for:
  1. Volume spikes (> 2× average volume)
  2. Volatility breakout (price move > 1.5× ATR)
  3. Trend strength (ADX > 25)
"""

from typing import Optional

import numpy as np
import pandas as pd

from config.settings import (
    ADX_TREND_THRESHOLD,
    DEFAULT_INTERVAL,
    NIFTY50_SYMBOLS,
    RECENT_DATA_PERIOD,
    VOLATILITY_BREAKOUT_FACTOR,
    VOLUME_SPIKE_THRESHOLD,
)
from data.fetcher import DataFetcher
from features.technical_indicators import TechnicalIndicators
from utils.logger import system_logger


class StockScanner:
    """
    Scan a universe of stocks and rank them by trading opportunity quality.

    Usage::

        scanner = StockScanner()
        opportunities = scanner.scan()
        # → [{"symbol": "RELIANCE.NS", "score": 85, "signals": [...], ...}, ...]
    """

    def __init__(self, symbols: Optional[list[str]] = None):
        self.symbols = symbols or NIFTY50_SYMBOLS
        self.fetcher = DataFetcher()
        self.indicators = TechnicalIndicators()

    def scan(
        self,
        period: str = RECENT_DATA_PERIOD,
        interval: str = DEFAULT_INTERVAL,
    ) -> list[dict]:
        """
        Scan all symbols and return ranked opportunities.

        Returns:
            Sorted list of dicts (highest score first), each containing:
              symbol, score, signals, current_price, volume_ratio, atr
        """
        opportunities = []

        for symbol in self.symbols:
            try:
                result = self._analyze_symbol(symbol, period, interval)
                if result and result["score"] > 0:
                    opportunities.append(result)
            except Exception as exc:
                system_logger.warning("Scanner skip %s: %s", symbol, exc)

        # Sort by score descending
        opportunities.sort(key=lambda x: x["score"], reverse=True)

        system_logger.info(
            "Scanner found %d opportunities from %d stocks",
            len(opportunities), len(self.symbols),
        )
        return opportunities

    def _analyze_symbol(
        self, symbol: str, period: str, interval: str
    ) -> Optional[dict]:
        """Analyze a single symbol for trading signals."""
        df = self.fetcher.fetch_historical(symbol, period=period, interval=interval)
        if df.empty or len(df) < 50:
            return None

        # Compute indicators
        df = self.indicators.compute_all(df)
        df.dropna(inplace=True)

        if len(df) < 10:
            return None

        latest = df.iloc[-1]
        signals = []
        score = 0

        # ── Volume Spike ─────────────────────────────────────
        vol_ratio = float(latest.get("volume_ratio", 0))
        if vol_ratio > VOLUME_SPIKE_THRESHOLD:
            signals.append(f"VOLUME_SPIKE ({vol_ratio:.1f}×)")
            score += min(int(vol_ratio * 10), 30)

        # ── Volatility Breakout ──────────────────────────────
        atr = float(latest.get("atr", 0))
        price_move = abs(float(latest["Close"] - latest["Open"]))
        if atr > 0 and price_move > atr * VOLATILITY_BREAKOUT_FACTOR:
            signals.append("VOLATILITY_BREAKOUT")
            score += 25

        # ── Trend Strength (ADX proxy using directional movement) ──
        # We approximate ADX using the momentum and ATR
        momentum = abs(float(latest.get("momentum_5", 0)))
        trend_strength = momentum / (atr + 1e-10)
        if trend_strength > 1.5:
            signals.append(f"STRONG_TREND (strength={trend_strength:.1f})")
            score += 20

        # ── RSI Extremes ─────────────────────────────────────
        rsi = float(latest.get("rsi", 50))
        if rsi > 70:
            signals.append(f"RSI_OVERBOUGHT ({rsi:.0f})")
            score += 15
        elif rsi < 30:
            signals.append(f"RSI_OVERSOLD ({rsi:.0f})")
            score += 15

        # ── MACD Crossover ───────────────────────────────────
        macd_hist = float(latest.get("macd_hist", 0))
        prev_hist = float(df.iloc[-2].get("macd_hist", 0)) if len(df) > 1 else 0
        if macd_hist > 0 > prev_hist:
            signals.append("MACD_BULLISH_CROSSOVER")
            score += 20
        elif macd_hist < 0 < prev_hist:
            signals.append("MACD_BEARISH_CROSSOVER")
            score += 20

        # ── Bollinger Band Squeeze ───────────────────────────
        bb_width = float(latest.get("bb_width", 1))
        if bb_width < 0.02:  # Tight squeeze → breakout imminent
            signals.append("BB_SQUEEZE")
            score += 15

        if not signals:
            return None

        return {
            "symbol": symbol,
            "score": min(score, 100),
            "signals": signals,
            "current_price": round(float(latest["Close"]), 2),
            "volume_ratio": round(vol_ratio, 2),
            "atr": round(atr, 2),
            "rsi": round(rsi, 1),
        }
