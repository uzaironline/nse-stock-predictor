"""
Ensemble Engine — Combines predictions from multiple models
using a weighted average of their probability outputs.
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from config.settings import ENSEMBLE_WEIGHTS, LOOKBACK_WINDOW, MODEL_DIR
from models.xgboost_model import XGBoostModel
from models.lgbm_model import LightGBMModel
from models.lstm_model import LSTMModel
from models.base_model import BaseModel
from utils.logger import system_logger


class EnsembleEngine:
    """
    Weighted ensemble of XGBoost, LightGBM, and LSTM models.

    Each model outputs a probability vector [P(DOWN), P(SIDEWAYS), P(UP)].
    The ensemble takes a weighted average of these vectors.

    Usage::

        engine = EnsembleEngine()
        engine.load_models()
        proba = engine.predict_proba(X_features)
    """

    def __init__(self, weights: Optional[dict] = None):
        self.weights = weights or ENSEMBLE_WEIGHTS
        self.models: dict[str, BaseModel] = {}
        self.scaler = None
        self.feature_columns = None

    def load_models(self, model_dir: Path = MODEL_DIR) -> None:
        """Load all trained models and the scaler from disk."""
        # XGBoost
        xgb_path = model_dir / "xgboost_model.pkl"
        if xgb_path.exists():
            m = XGBoostModel()
            m.load(xgb_path)
            self.models["xgboost"] = m

        # LightGBM
        lgbm_path = model_dir / "lightgbm_model.pkl"
        if lgbm_path.exists():
            m = LightGBMModel()
            m.load(lgbm_path)
            self.models["lightgbm"] = m

        # LSTM
        lstm_path = model_dir / "lstm_model.pt"
        if lstm_path.exists():
            m = LSTMModel()
            m.load(lstm_path)
            self.models["lstm"] = m

        # Scaler
        scaler_path = model_dir / "scaler.pkl"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)

        # Feature columns
        cols_path = model_dir / "feature_columns.pkl"
        if cols_path.exists():
            self.feature_columns = joblib.load(cols_path)

        system_logger.info(
            "Ensemble loaded %d models: %s",
            len(self.models), list(self.models.keys()),
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get weighted ensemble probability predictions.

        Args:
            X: Scaled feature matrix of shape (n_samples, n_features).

        Returns:
            Probability array of shape (n_valid, 3) for [DOWN, SIDEWAYS, UP].
            n_valid may be < n_samples due to LSTM lookback truncation.
        """
        if not self.models:
            raise RuntimeError("No models loaded. Call load_models() first.")

        # Determine valid sample count (LSTM needs lookback offset)
        has_lstm = "lstm" in self.models
        if has_lstm:
            lookback = self.models["lstm"].lookback
            n_valid = len(X) - lookback
            if n_valid <= 0:
                raise ValueError(
                    f"Not enough data ({len(X)} rows) for LSTM lookback ({lookback})"
                )
        else:
            n_valid = len(X)

        weighted_proba = np.zeros((n_valid, 3), dtype=np.float64)
        total_weight = 0.0

        for name, model in self.models.items():
            w = self.weights.get(name, 0.0)
            if w <= 0:
                continue

            proba = model.predict_proba(X)

            # Align to n_valid (LSTM output is shorter)
            if len(proba) > n_valid:
                proba = proba[-n_valid:]
            elif len(proba) < n_valid:
                # Pad from the end if a model produces fewer samples
                offset = n_valid - len(proba)
                proba = proba  # keep as-is, just use last portion
                padded = np.full((n_valid, 3), 1 / 3)
                padded[offset:] = proba
                proba = padded

            weighted_proba += w * proba
            total_weight += w

        if total_weight > 0:
            weighted_proba /= total_weight

        return weighted_proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return class predictions (argmax of probabilities)."""
        proba = self.predict_proba(X)
        return proba.argmax(axis=1)
