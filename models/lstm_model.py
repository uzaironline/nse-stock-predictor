"""
LSTM Model — PyTorch-based LSTM for sequential stock movement prediction.

Takes a lookback window of feature vectors and outputs class probabilities
for DOWN / SIDEWAYS / UP.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.settings import LSTM_PARAMS, LOOKBACK_WINDOW
from models.base_model import BaseModel
from utils.logger import system_logger


class _LSTMNetwork(nn.Module):
    """PyTorch LSTM network for 3-class time-series classification."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        # Take last hidden state
        last_hidden = lstm_out[:, -1, :]
        out = self.dropout(last_hidden)
        out = self.fc(out)
        return out  # raw logits


class LSTMModel(BaseModel):
    """
    LSTM wrapper that conforms to the BaseModel interface.

    Handles:
      - Sequence creation (lookback windows)
      - Training with early stopping
      - Prediction with softmax probabilities
    """

    def __init__(self, params: Optional[dict] = None):
        super().__init__(name="lstm")
        self.params = {**LSTM_PARAMS, **(params or {})}
        self.lookback = LOOKBACK_WINDOW
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[_LSTMNetwork] = None
        self._feature_count: Optional[int] = None

    # ── Sequence Helpers ─────────────────────────────────────

    @staticmethod
    def create_sequences(
        X: np.ndarray, y: np.ndarray, lookback: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convert flat feature matrix into overlapping sequences.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Labels of shape (n_samples,).
            lookback: Number of past time steps per sequence.

        Returns:
            X_seq: shape (n_sequences, lookback, n_features)
            y_seq: shape (n_sequences,)
        """
        sequences, labels = [], []
        for i in range(lookback, len(X)):
            sequences.append(X[i - lookback : i])
            labels.append(y[i])
        return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.int64)

    def _make_loader(
        self, X: np.ndarray, y: np.ndarray, shuffle: bool = True
    ) -> DataLoader:
        """Create a PyTorch DataLoader from numpy arrays."""
        X_seq, y_seq = self.create_sequences(X, y, self.lookback)
        dataset = TensorDataset(
            torch.tensor(X_seq).to(self.device),
            torch.tensor(y_seq).to(self.device),
        )
        return DataLoader(
            dataset, batch_size=self.params["batch_size"], shuffle=shuffle
        )

    # ── Training ─────────────────────────────────────────────

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[pd.DataFrame | np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> dict:
        """Train LSTM with early stopping on validation loss."""
        X_tr = np.array(X_train, dtype=np.float32)
        y_tr = np.array(y_train, dtype=np.int64)

        self._feature_count = X_tr.shape[1]

        # Build network
        self.model = _LSTMNetwork(
            input_size=self._feature_count,
            hidden_size=self.params["hidden_size"],
            num_layers=self.params["num_layers"],
            dropout=self.params["dropout"],
            num_classes=self.params["num_classes"],
        ).to(self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.params["learning_rate"]
        )

        train_loader = self._make_loader(X_tr, y_tr, shuffle=True)

        val_loader = None
        if X_val is not None and y_val is not None:
            X_v = np.array(X_val, dtype=np.float32)
            y_v = np.array(y_val, dtype=np.int64)
            val_loader = self._make_loader(X_v, y_v, shuffle=False)

        best_val_loss = float("inf")
        patience_counter = 0
        patience = self.params["patience"]
        best_state = None

        system_logger.info(
            "Training LSTM (%d features, lookback=%d, device=%s)...",
            self._feature_count, self.lookback, self.device,
        )

        for epoch in range(1, self.params["epochs"] + 1):
            # ── Train phase ──
            self.model.train()
            total_loss = 0.0
            correct = 0
            total = 0

            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item() * len(y_batch)
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)

            train_loss = total_loss / max(total, 1)
            train_acc = correct / max(total, 1)

            # ── Validation phase ──
            val_loss = None
            val_acc = None
            if val_loader:
                self.model.eval()
                v_loss = 0.0
                v_correct = 0
                v_total = 0
                with torch.no_grad():
                    for X_b, y_b in val_loader:
                        logits = self.model(X_b)
                        v_loss += criterion(logits, y_b).item() * len(y_b)
                        v_correct += (logits.argmax(1) == y_b).sum().item()
                        v_total += len(y_b)
                val_loss = v_loss / max(v_total, 1)
                val_acc = v_correct / max(v_total, 1)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {
                        k: v.clone() for k, v in self.model.state_dict().items()
                    }
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    system_logger.info(
                        "Early stopping at epoch %d (patience=%d)", epoch, patience,
                    )
                    break

            if epoch % 10 == 0 or epoch == 1:
                system_logger.info(
                    "Epoch %d — train_loss=%.4f  train_acc=%.3f  "
                    "val_loss=%s  val_acc=%s",
                    epoch, train_loss, train_acc,
                    f"{val_loss:.4f}" if val_loss else "N/A",
                    f"{val_acc:.3f}" if val_acc else "N/A",
                )

        # Restore best weights
        if best_state:
            self.model.load_state_dict(best_state)

        self.is_trained = True

        metrics = {"train_accuracy": train_acc, "train_loss": train_loss}
        if val_acc is not None:
            metrics["val_accuracy"] = val_acc
            metrics["val_loss"] = val_loss
        system_logger.info("LSTM final metrics: %s", metrics)
        return metrics

    # ── Prediction ───────────────────────────────────────────

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return proba.argmax(axis=1)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Returns probability array of shape (n_samples, 3).

        Note: Because sequences require `lookback` rows, the output length
        is len(X) - lookback. The caller must align indices accordingly.
        """
        self.model.eval()
        X_np = np.array(X, dtype=np.float32)

        # Build sequences with dummy labels (not used for prediction)
        X_seq, _ = self.create_sequences(
            X_np, np.zeros(len(X_np), dtype=np.int64), self.lookback
        )
        X_tensor = torch.tensor(X_seq).to(self.device)

        with torch.no_grad():
            logits = self.model(X_tensor)
            proba = torch.softmax(logits, dim=1).cpu().numpy()
        return proba

    # ── Save / Load ──────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "params": self.params,
                "feature_count": self._feature_count,
                "lookback": self.lookback,
            },
            path,
        )
        system_logger.info("LSTM model saved to %s", path)

    def load(self, path: Path) -> None:
        path = Path(path)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.params = checkpoint["params"]
        self._feature_count = checkpoint["feature_count"]
        self.lookback = checkpoint["lookback"]

        self.model = _LSTMNetwork(
            input_size=self._feature_count,
            hidden_size=self.params["hidden_size"],
            num_layers=self.params["num_layers"],
            dropout=self.params["dropout"],
            num_classes=self.params["num_classes"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.is_trained = True
        system_logger.info("LSTM model loaded from %s", path)
