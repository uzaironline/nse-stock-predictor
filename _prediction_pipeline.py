"""
Prediction Pipeline — End-to-end integration layer.

Ties together:
  DataFetcher → FeaturePipeline → Scaler → EnsembleEngine → DecisionEngine → RiskManager

This is the single entry point for making predictions, used by the API,
Telegram bot, and CLI.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import (
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    RECENT_DATA_PERIOD,
    get_symbol_model_dir,
)
from data.fetcher import DataFetcher
from data.preprocessor import DataPreprocessor
from ensemble.decision_engine import DecisionEngine
from ensemble.ensemble_engine import EnsembleEngine
from features.pipeline import FeaturePipeline
from risk.risk_manager import RiskManager
from utils.logger import system_logger


class PredictionPipeline:
    """
    End-to-end prediction pipeline for a single stock.

    Usage::

        pipeline = PredictionPipeline()
        result = pipeline.predict_single("RELIANCE.NS")
        # → {prediction: "UP", confidence: 67.3, risk: "MEDIUM", ...}
    """

    def __init__(self, ensemble_engine: Optional[EnsembleEngine] = None):
        self.fetcher = DataFetcher()
        self.preprocessor = DataPreprocessor()
        self.feature_pipeline = FeaturePipeline()
        self.decision_engine = DecisionEngine()
        self.risk_manager = RiskManager()
        self._provided_ensemble = (
            ensemble_engine if ensemble_engine and ensemble_engine.models else None
        )

    def _load_model_artifacts(self, symbol: str):
        """Load the model, scaler, and feature list trained for this symbol."""
        if self._provided_ensemble is not None:
            return (
                self._provided_ensemble,
                self._provided_ensemble.scaler,
                self._provided_ensemble.feature_columns,
            )

        model_dir = get_symbol_model_dir(symbol)
        ensemble = EnsembleEngine()
        ensemble.load_models(model_dir=model_dir)
        return ensemble, ensemble.scaler, ensemble.feature_columns

    def predict_single(self, symbol: str) -> dict:
        """
        Run the full prediction pipeline for a single stock.

        Steps:
          1. Fetch latest data
          2. Generate features
          3. Scale features
          4. Get ensemble probabilities
          5. Make decision
          6. Apply risk management

        Returns:
            Enriched decision dict with all fields.
        """
        # 1. Fetch latest data
        df = self.fetcher.fetch_historical(
            symbol, period=RECENT_DATA_PERIOD, interval=DEFAULT_INTERVAL
        )
        if df.empty:
            raise ValueError(f"No data available for {symbol}")

        # 2. Generate features
        df = self.feature_pipeline.generate(df)
        df.dropna(inplace=True)

        if len(df) < 50:
            raise ValueError(
                f"Insufficient data for {symbol} after feature generation ({len(df)} rows)"
            )

        ensemble, scaler, feature_columns = self._load_model_artifacts(symbol)

        # Get feature columns
        if feature_columns:
            # Use saved feature columns (same as training)
            available = [c for c in feature_columns if c in df.columns]
            missing = [c for c in feature_columns if c not in df.columns]
            if missing:
                system_logger.warning("Missing features: %s", missing)
            X = df[available].values
        else:
            feature_cols = self.feature_pipeline.get_feature_columns(df)
            X = df[feature_cols].values

        # 3. Scale features
        if scaler:
            try:
                X = scaler.transform(X)
            except Exception as exc:
                system_logger.warning("Scaler error, using raw features: %s", exc)

        # 4. Get ensemble probabilities
        if not ensemble.models:
            # No trained models — return a basic heuristic-based prediction
            return self._heuristic_prediction(df, symbol)

        proba = ensemble.predict_proba(X)

        # Use the last prediction (most recent candle)
        latest_proba = proba[-1]

        # 5. Make decision
        decision = self.decision_engine.decide(latest_proba)
        decision["stock"] = symbol.replace(".NS", "")

        # 6. Apply risk management
        current_price = float(df["Close"].iloc[-1])
        atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else current_price * 0.01
        decision = self.risk_manager.evaluate(decision, current_price, atr)

        return decision

    def prepare_backtest_data(
        self,
        symbol: str,
        period: str = DEFAULT_PERIOD,
        interval: str = DEFAULT_INTERVAL,
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Prepare data for backtesting.

        Returns:
            (df, predictions, probabilities)
        """
        df = self.fetcher.fetch_historical(symbol, period=period, interval=interval)
        df = self.preprocessor.prepare(df)
        df = self.feature_pipeline.generate(df)
        df.dropna(inplace=True)

        ensemble, scaler, feature_columns = self._load_model_artifacts(symbol)

        if feature_columns:
            available = [c for c in feature_columns if c in df.columns]
            X = df[available].values
        else:
            feature_cols = self.feature_pipeline.get_feature_columns(df)
            X = df[feature_cols].values

        if scaler:
            X = scaler.transform(X)

        if not ensemble.models:
            raise RuntimeError(f"No trained models found for {symbol}")

        proba = ensemble.predict_proba(X)
        predictions = proba.argmax(axis=1)

        # Align df to match proba length (LSTM lookback truncation)
        if len(proba) < len(df):
            offset = len(df) - len(proba)
            df = df.iloc[offset:].reset_index(drop=True)

        return df, predictions, proba

    @staticmethod
    def _heuristic_prediction(df: pd.DataFrame, symbol: str) -> dict:
        """
        Simple heuristic-based prediction when no ML models are available.
        Uses RSI + momentum to provide a basic signal.
        """
        latest = df.iloc[-1]

        rsi = float(latest.get("rsi", 50))
        momentum = float(latest.get("momentum_3", 0))
        price = float(latest["Close"])
        atr = float(latest.get("atr", price * 0.01))

        if rsi > 65 and momentum > 0:
            direction = "UP"
            p_up, p_down, p_side = 0.50, 0.20, 0.30
        elif rsi < 35 and momentum < 0:
            direction = "DOWN"
            p_up, p_down, p_side = 0.20, 0.50, 0.30
        else:
            direction = "SIDEWAYS"
            p_up, p_down, p_side = 0.30, 0.30, 0.40

        return {
            "stock": symbol.replace(".NS", ""),
            "prediction": direction,
            "confidence": round(max(p_up, p_down, p_side) * 100, 1),
            "risk": "HIGH",
            "suggested_action": "HOLD",
            "probabilities": {
                "DOWN": round(p_down, 4),
                "SIDEWAYS": round(p_side, 4),
                "UP": round(p_up, 4),
            },
            "stop_loss": None,
            "target_price": None,
            "risk_score": 70,
            "trade_allowed": False,
            "current_price": round(price, 2),
            "_note": "Heuristic prediction (no trained models available)",
        }
