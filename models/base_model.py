"""
Base Model — Abstract interface for all prediction models.

Every model (XGBoost, LightGBM, LSTM) implements this interface so the
ensemble engine can treat them uniformly.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Abstract base class for all prediction models."""

    def __init__(self, name: str):
        self.name = name
        self.is_trained = False

    @abstractmethod
    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Train the model.

        Args:
            X_train: Training features.
            y_train: Training labels (0=DOWN, 1=SIDEWAYS, 2=UP).
            X_val:   Validation features (optional, used for early stopping).
            y_val:   Validation labels.

        Returns:
            Dict containing training metrics (loss, accuracy, etc.).
        """
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Returns:
            1-D array of predicted class labels.
        """
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Returns:
            2-D array of shape (n_samples, 3) with columns [DOWN, SIDEWAYS, UP].
        """
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist model to disk."""
        ...

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load model from disk."""
        ...

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        return f"<{self.__class__.__name__}('{self.name}') [{status}]>"
