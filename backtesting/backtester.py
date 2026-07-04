"""
Backtester — Event-driven simulation engine.

Simulates trading decisions on historical data with realistic
transaction costs (commission + slippage) and generates a
comprehensive performance report.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from backtesting.metrics import generate_report
from config.settings import (
    COMMISSION_PCT,
    INITIAL_CAPITAL,
    LABEL_MAP_INV,
    SLIPPAGE_PCT,
)
from utils.logger import system_logger, trading_logger


class Backtester:
    """
    Walk-forward backtesting engine.

    For each candle in the test set:
      1. Get ensemble prediction (UP / DOWN / SIDEWAYS)
      2. If BUY signal → enter long at next candle's open + slippage
      3. If SELL signal → exit long (or enter short proxy)
      4. Track equity curve with commissions

    Usage::

        bt = Backtester()
        report = bt.run(df, predictions, probabilities)
    """

    def __init__(
        self,
        initial_capital: float = INITIAL_CAPITAL,
        commission: float = COMMISSION_PCT,
        slippage: float = SLIPPAGE_PCT,
    ):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage

    def run(
        self,
        df: pd.DataFrame,
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Run backtest on historical data.

        Args:
            df:           DataFrame with OHLCV + features, aligned with predictions.
            predictions:  Array of predicted class labels (0=DOWN, 1=SIDEWAYS, 2=UP).
            probabilities: Optional array of shape (n, 3) for confidence filtering.

        Returns:
            Performance report dict.
        """
        n = min(len(df), len(predictions))
        prices = df["Close"].values[:n]
        preds = predictions[:n]

        capital = self.initial_capital
        position = 0  # Number of shares held
        entry_price = 0.0
        equity_curve = [capital]
        trade_returns = []
        actual_labels = df["target"].values[:n] if "target" in df.columns else None

        system_logger.info(
            "Running backtest: %d bars, initial capital=₹%.0f", n, capital,
        )

        for i in range(n - 1):
            pred_label = LABEL_MAP_INV.get(int(preds[i]), "SIDEWAYS")
            next_price = prices[i + 1]

            # Apply slippage to execution price
            if pred_label == "UP" and position == 0:
                # ── BUY signal — enter long ──
                exec_price = next_price * (1 + self.slippage)
                commission_cost = exec_price * self.commission

                shares = int(capital * 0.95 / (exec_price + commission_cost))
                if shares > 0:
                    cost = shares * (exec_price + commission_cost)
                    capital -= cost
                    position = shares
                    entry_price = exec_price

            elif pred_label == "DOWN" and position > 0:
                # ── SELL signal — exit long ──
                exec_price = next_price * (1 - self.slippage)
                commission_cost = exec_price * self.commission

                revenue = position * (exec_price - commission_cost)
                trade_pnl = revenue - (position * entry_price)
                trade_ret = trade_pnl / (position * entry_price + 1e-10)

                capital += revenue
                trade_returns.append(trade_ret)
                position = 0
                entry_price = 0.0

            # Mark to market
            portfolio_value = capital + position * prices[min(i + 1, n - 1)]
            equity_curve.append(portfolio_value)

        # Close any open position at last price
        if position > 0:
            final_price = prices[-1] * (1 - self.slippage)
            revenue = position * (final_price - final_price * self.commission)
            trade_ret = (final_price - entry_price) / (entry_price + 1e-10)
            trade_returns.append(trade_ret)
            capital += revenue

        equity_curve = np.array(equity_curve)
        trade_returns = np.array(trade_returns) if trade_returns else np.array([0.0])

        # Generate performance report
        if actual_labels is not None:
            report = generate_report(
                y_true=actual_labels,
                y_pred=preds,
                trade_returns=trade_returns,
                equity_curve=equity_curve,
            )
        else:
            from backtesting.metrics import (
                sharpe_ratio, max_drawdown, win_rate, profit_factor,
            )
            report = {
                "sharpe_ratio": sharpe_ratio(trade_returns),
                "max_drawdown": max_drawdown(equity_curve),
                "win_rate": win_rate(trade_returns),
                "profit_factor": profit_factor(trade_returns),
                "total_trades": len(trade_returns),
            }

        report["final_equity"] = float(equity_curve[-1])
        report["total_return_pct"] = float(
            (equity_curve[-1] / self.initial_capital - 1) * 100
        )

        trading_logger.info(
            "Backtest complete: %d trades | Return: %.2f%% | Sharpe: %.2f | "
            "Max DD: %.2f%% | Win Rate: %.1f%%",
            report.get("total_trades", 0),
            report["total_return_pct"],
            report.get("sharpe_ratio", 0),
            report.get("max_drawdown", 0) * 100,
            report.get("win_rate", 0) * 100,
        )
        return report

    @staticmethod
    def save_report(report: dict, path: Path) -> None:
        """Save report as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Convert numpy types to native Python for JSON serialization
        def convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        serializable = json.loads(
            json.dumps(report, default=convert)
        )
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        system_logger.info("Backtest report saved to %s", path)
