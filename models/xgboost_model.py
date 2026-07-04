"""
XGBoost Model — Gradient-boosted tree classifier for 3-class
stock movement prediction (DOWN / SIDEWAYS / UP).
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from config.settings import XGBOOST_PARAMS
from models.base_model import BaseModel
from utils.logger import system_logger


class XGBoostModel(BaseModel):
    """XGBoost multi-class classifier wrapper."""

    def __init__(self, params: Optional[dict] = None):
        super().__init__(name="xgboost")
        p = {**XGBOOST_PARAMS, **(params or {})}
        self.model = xgb.XGBClassifier(**p)

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """Train with optional early stopping on validation set."""
        fit_kwargs: dict = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = False

        system_logger.info("Training XGBoost model (%d samples)...", len(X_train))
        self.model.fit(X_train, y_train, **fit_kwargs)
        self.is_trained = True

        # Compute training accuracy
        preds = self.model.predict(X_train)
        train_acc = (preds == y_train).mean()

        metrics = {"train_accuracy": float(train_acc)}
        if X_val is not None:
            val_preds = self.model.predict(X_val)
            val_acc = (val_preds == y_val).mean()
            metrics["val_accuracy"] = float(val_acc)

        system_logger.info("XGBoost metrics: %s", metrics)
        return metrics

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Returns shape (n, 3) — probabilities for [DOWN, SIDEWAYS, UP]."""
        return self.model.predict_proba(X)

    def feature_importance(self) -> dict:
        """Return feature importance scores (gain-based)."""
        return dict(
            zip(
                self.model.get_booster().feature_names,
                self.model.feature_importances_,
            )
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        system_logger.info("XGBoost model saved to %s", path)

    def load(self, path: Path) -> None:
        path = Path(path)
        self.model = joblib.load(path)
        self.is_trained = True
        system_logger.info("XGBoost model loaded from %s", path)
