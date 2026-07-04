"""
Risk Manager — Stop-loss calculation, position sizing, trade filtering.

Ensures no blind signals reach the user:
  - ATR-based stop-loss levels
  - Position sizing based on risk budget
  - Rejects low-confidence or high-risk trades
"""

import numpy as np
import pandas as pd

from config.settings import (
    ATR_STOP_LOSS_MULTIPLIER,
    INITIAL_CAPITAL,
    MAX_POSITION_SIZE_PCT,
    MAX_RISK_PER_TRADE,
    MIN_CONFIDENCE_THRESHOLD,
    MIN_RISK_REWARD_RATIO,
)
from utils.logger import trading_logger


class RiskManager:
    """
    Risk management layer applied after the decision engine.

    Adds:
      - Stop-loss price
      - Target price (based on risk-reward ratio)
      - Position size (shares)
      - Risk score (0–100)
      - Whether the trade passes risk filters
    """

    def __init__(self, capital: float = INITIAL_CAPITAL):
        self.capital = capital

    def evaluate(
        self,
        decision: dict,
        current_price: float,
        atr: float,
    ) -> dict:
        """
        Enrich a decision dict with risk management parameters.

        Args:
            decision:      Output from DecisionEngine.decide().
            current_price: Latest closing price of the stock.
            atr:           Current ATR (Average True Range) value.

        Returns:
            Enriched decision dict with risk fields added.
        """
        action = decision["suggested_action"]
        confidence = decision["confidence"] / 100.0  # convert back to 0-1

        # ── Stop Loss ────────────────────────────────────────
        stop_distance = atr * ATR_STOP_LOSS_MULTIPLIER

        if action == "BUY":
            stop_loss = current_price - stop_distance
            target = current_price + stop_distance * MIN_RISK_REWARD_RATIO
        elif action == "SELL":
            stop_loss = current_price + stop_distance
            target = current_price - stop_distance * MIN_RISK_REWARD_RATIO
        else:
            stop_loss = None
            target = None

        # ── Position Sizing ──────────────────────────────────
        risk_amount = self.capital * MAX_RISK_PER_TRADE
        if stop_distance > 0 and action in ("BUY", "SELL"):
            shares = int(risk_amount / stop_distance)
            # Cap at max position size
            max_shares = int((self.capital * MAX_POSITION_SIZE_PCT) / current_price)
            shares = min(shares, max_shares)
        else:
            shares = 0

        # ── Risk Score (0–100) ───────────────────────────────
        risk_score = self._compute_risk_score(
            confidence, atr, current_price, decision["risk"]
        )

        # ── Trade Filter ─────────────────────────────────────
        trade_allowed = self._filter_trade(decision, risk_score)

        # Enrich the decision
        decision["stop_loss"] = round(stop_loss, 2) if stop_loss else None
        decision["target_price"] = round(target, 2) if target else None
        decision["position_size"] = shares
        decision["risk_score"] = risk_score
        decision["trade_allowed"] = trade_allowed
        decision["current_price"] = round(current_price, 2)

        if not trade_allowed:
            decision["suggested_action"] = "AVOID"
            trading_logger.warning(
                "Trade REJECTED: risk_score=%d, confidence=%.1f%%",
                risk_score, confidence * 100,
            )
        else:
            trading_logger.info(
                "Trade APPROVED: %s @ ₹%.2f | SL: %s | Target: %s | "
                "Size: %d | Risk Score: %d",
                action, current_price,
                decision["stop_loss"], decision["target_price"],
                shares, risk_score,
            )

        return decision

    # ── Private Helpers ──────────────────────────────────────

    @staticmethod
    def _compute_risk_score(
        confidence: float,
        atr: float,
        price: float,
        risk_level: str,
    ) -> int:
        """
        Compute a composite risk score 0–100.

        Higher = riskier. Factors:
          - Inverse of confidence (low confidence → high risk)
          - ATR / price ratio (high volatility → higher risk)
          - Risk level mapping
        """
        # Confidence component (0–40): lower confidence = higher risk
        conf_risk = (1 - confidence) * 40

        # Volatility component (0–40): higher ATR/price ratio = riskier
        vol_ratio = atr / (price + 1e-10)
        vol_risk = min(vol_ratio * 4000, 40)  # scale to 0-40 range

        # Level component (0–20)
        level_map = {"LOW": 5, "MEDIUM": 12, "HIGH": 20}
        level_risk = level_map.get(risk_level, 15)

        return int(min(conf_risk + vol_risk + level_risk, 100))

    @staticmethod
    def _filter_trade(decision: dict, risk_score: int) -> bool:
        """
        Determine if a trade should be allowed through.

        Reject if:
          - Action is HOLD or AVOID
          - Confidence below threshold
          - Risk score above 75
        """
        action = decision["suggested_action"]
        confidence = decision["confidence"] / 100.0

        if action in ("HOLD", "AVOID"):
            return False
        if confidence < MIN_CONFIDENCE_THRESHOLD:
            return False
        if risk_score > 75:
            return False

        return True
