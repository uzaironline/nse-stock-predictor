"""
Backtesting Metrics — Accuracy, Sharpe, drawdown, and more.

All metric functions take arrays of returns or predictions and return
scalar values or dicts suitable for report generation.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """
    Compute classification metrics for 3-class prediction.

    Returns dict with accuracy, precision, recall, f1, and per-class report.
    """
    labels = [0, 1, 2]
    target_names = ["DOWN", "SIDEWAYS", "UP"]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=target_names,
            zero_division=0, output_dict=True,
        ),
    }


def sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.06,
    periods_per_year: int = 252 * 75,  # ~75 5-min candles per day
) -> float:
    """
    Annualized Sharpe ratio.

    Args:
        returns:          Array of per-period returns.
        risk_free_rate:   Annual risk-free rate (default 6% for India).
        periods_per_year: Number of trading periods per year.
    """
    if len(returns) < 2 or np.std(returns) == 0:
        return 0.0
    excess = returns - (risk_free_rate / periods_per_year)
    return float(np.mean(excess) / np.std(excess) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.06,
    periods_per_year: int = 252 * 75,
) -> float:
    """Sortino ratio — penalizes only downside volatility."""
    if len(returns) < 2:
        return 0.0
    excess = returns - (risk_free_rate / periods_per_year)
    downside = returns[returns < 0]
    if len(downside) < 2 or np.std(downside) == 0:
        return 0.0
    return float(np.mean(excess) / np.std(downside) * np.sqrt(periods_per_year))


def max_drawdown(equity_curve: np.ndarray) -> float:
    """
    Maximum drawdown as a fraction (0 to 1).

    Args:
        equity_curve: Cumulative equity curve array.
    """
    if len(equity_curve) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (peak - equity_curve) / (peak + 1e-10)
    return float(np.max(drawdown))


def calmar_ratio(
    returns: np.ndarray,
    equity_curve: np.ndarray,
    periods_per_year: int = 252 * 75,
) -> float:
    """Calmar ratio = annualized return / max drawdown."""
    mdd = max_drawdown(equity_curve)
    if mdd == 0:
        return 0.0
    annual_return = np.mean(returns) * periods_per_year
    return float(annual_return / mdd)


def win_rate(returns: np.ndarray) -> float:
    """Fraction of trades with positive return."""
    if len(returns) == 0:
        return 0.0
    return float(np.sum(returns > 0) / len(returns))


def profit_factor(returns: np.ndarray) -> float:
    """Sum of profits / sum of losses."""
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def generate_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    trade_returns: np.ndarray,
    equity_curve: np.ndarray,
) -> dict:
    """
    Generate a comprehensive backtesting performance report.

    Returns dict with all metrics.
    """
    clf_metrics = classification_metrics(y_true, y_pred)

    return {
        **clf_metrics,
        "sharpe_ratio": sharpe_ratio(trade_returns),
        "sortino_ratio": sortino_ratio(trade_returns),
        "max_drawdown": max_drawdown(equity_curve),
        "calmar_ratio": calmar_ratio(trade_returns, equity_curve),
        "win_rate": win_rate(trade_returns),
        "profit_factor": profit_factor(trade_returns),
        "total_trades": len(trade_returns),
        "total_return_pct": float(
            (equity_curve[-1] / equity_curve[0] - 1) * 100
        ) if len(equity_curve) > 0 else 0.0,
    }
