"""
Model Trainer — Walk-forward training orchestrator.

Handles time-series-aware train/val/test splitting, model training,
and checkpoint management for all models in the system.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config.settings import (
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    LOOKBACK_WINDOW,
    MODEL_DIR,
    NIFTY50_SYMBOLS,
    get_symbol_model_dir,
)
from data.fetcher import DataFetcher
from data.preprocessor import DataPreprocessor
from features.pipeline import FeaturePipeline
from models.base_model import BaseModel
from models.xgboost_model import XGBoostModel
from models.lgbm_model import LightGBMModel
from models.lstm_model import LSTMModel
from utils.logger import system_logger


class ModelTrainer:
    """
    Train all models using a walk-forward methodology.

    Walk-forward ensures NO future data leakage:
      - Train on data[0 : split_train]
      - Validate on data[split_train : split_val]
      - Test on data[split_val : ]

    Usage::

        trainer = ModelTrainer()
        results = trainer.train_all(symbol="RELIANCE.NS")
    """

    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        # test_ratio: float = 0.15  (implied)
    ):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.fetcher = DataFetcher()
        self.preprocessor = DataPreprocessor()
        self.feature_pipeline = FeaturePipeline()
        self.scaler = StandardScaler()

    # ── Data Preparation ─────────────────────────────────────

    def prepare_data(
        self,
        symbol: str,
        period: str = DEFAULT_PERIOD,
        interval: str = DEFAULT_INTERVAL,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Fetch, preprocess, and feature-engineer data for a symbol.

        Returns:
            (enriched_df, feature_columns)
        """
        # 1. Fetch raw OHLCV
        raw_df = self.fetcher.fetch_historical(symbol, period=period, interval=interval)

        # 2. Clean & generate labels
        df = self.preprocessor.prepare(raw_df)

        # 3. Generate features
        df = self.feature_pipeline.generate(df)

        # 4. Drop any remaining NaN
        df.dropna(inplace=True)

        feature_cols = self.feature_pipeline.get_feature_columns(df)
        system_logger.info(
            "Prepared data for %s: %d rows, %d features",
            symbol, len(df), len(feature_cols),
        )
        return df, feature_cols

    # ── Train/Val/Test Split ─────────────────────────────────

    def split_data(
        self, df: pd.DataFrame, feature_cols: list[str]
    ) -> dict:
        """
        Time-ordered split into train / validation / test sets.

        Returns dict with keys:
          X_train, y_train, X_val, y_val, X_test, y_test
        """
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        X = df[feature_cols].values
        y = df["target"].values

        splits = {
            "X_train": X[:train_end],
            "y_train": y[:train_end],
            "X_val": X[train_end:val_end],
            "y_val": y[train_end:val_end],
            "X_test": X[val_end:],
            "y_test": y[val_end:],
        }

        # Fit scaler on training data only
        self.scaler.fit(splits["X_train"])
        splits["X_train"] = self.scaler.transform(splits["X_train"])
        splits["X_val"] = self.scaler.transform(splits["X_val"])
        splits["X_test"] = self.scaler.transform(splits["X_test"])

        system_logger.info(
            "Split: train=%d  val=%d  test=%d",
            len(splits["y_train"]), len(splits["y_val"]), len(splits["y_test"]),
        )
        return splits

    # ── Train Individual Model ───────────────────────────────

    def train_model(
        self,
        model: BaseModel,
        splits: dict,
        save: bool = True,
        model_dir: Path = MODEL_DIR,
    ) -> dict:
        """
        Train a single model and optionally save to disk.

        Returns training metrics dict.
        """
        metrics = model.train(
            X_train=splits["X_train"],
            y_train=splits["y_train"],
            X_val=splits["X_val"],
            y_val=splits["y_val"],
        )

        # Test set evaluation
        if len(splits["X_test"]) > 0:
            if model.name == "lstm":
                # LSTM needs enough rows for lookback sequences
                if len(splits["X_test"]) > LOOKBACK_WINDOW:
                    test_preds = model.predict(splits["X_test"])
                    # Align: LSTM output is shorter by lookback
                    test_labels = splits["y_test"][LOOKBACK_WINDOW:]
                    if len(test_preds) == len(test_labels):
                        test_acc = (test_preds == test_labels).mean()
                        metrics["test_accuracy"] = float(test_acc)
            else:
                test_preds = model.predict(splits["X_test"])
                test_acc = (test_preds == splits["y_test"]).mean()
                metrics["test_accuracy"] = float(test_acc)

        if save:
            model_path = model_dir / f"{model.name}_model.pkl"
            if model.name == "lstm":
                model_path = model_dir / f"{model.name}_model.pt"
            model.save(model_path)

        return metrics

    # ── Train All Models ─────────────────────────────────────

    def train_all(
        self,
        symbol: str,
        period: str = DEFAULT_PERIOD,
        interval: str = DEFAULT_INTERVAL,
    ) -> dict:
        """
        Full training pipeline for all models on a single symbol.

        Returns:
            Dict mapping model_name → metrics dict.
        """
        df, feature_cols = self.prepare_data(symbol, period, interval)
        splits = self.split_data(df, feature_cols)
        model_dir = get_symbol_model_dir(symbol)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save scaler for inference
        import joblib
        scaler_path = model_dir / "scaler.pkl"
        joblib.dump(self.scaler, scaler_path)

        # Save feature column names
        cols_path = model_dir / "feature_columns.pkl"
        joblib.dump(feature_cols, cols_path)

        results = {}

        # XGBoost
        xgb_model = XGBoostModel()
        results["xgboost"] = self.train_model(xgb_model, splits, model_dir=model_dir)

        # LightGBM
        lgbm_model = LightGBMModel()
        results["lightgbm"] = self.train_model(lgbm_model, splits, model_dir=model_dir)

        # LSTM
        lstm_model = LSTMModel()
        results["lstm"] = self.train_model(lstm_model, splits, model_dir=model_dir)

        system_logger.info(
            "All models trained for %s. Results: %s", symbol, results
        )
        return results

    def train_universe(
        self,
        symbols: Optional[list[str]] = None,
        period: str = DEFAULT_PERIOD,
        interval: str = DEFAULT_INTERVAL,
    ) -> dict[str, dict]:
        """Train and save an independent ensemble for each requested stock."""
        if symbols is None:
            symbols = NIFTY50_SYMBOLS
        if not symbols:
            raise ValueError("At least one stock symbol is required")

        results = {}
        for symbol in symbols:
            try:
                results[symbol] = self.train_all(
                    symbol=symbol,
                    period=period,
                    interval=interval,
                )
            except Exception as exc:
                system_logger.exception("Training failed for %s", symbol)
                results[symbol] = {"error": str(exc)}
        return results
