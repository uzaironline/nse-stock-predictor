"""
Decision Engine — Maps ensemble probabilities to actionable trading signals.

Produces structured predictions with:
  - Direction (UP / DOWN / SIDEWAYS)
  - Confidence score (0–100%)
  - Risk level (LOW / MEDIUM / HIGH)
  - Suggested action (BUY / SELL / HOLD / AVOID)
"""

from typing import Optional

import numpy as np

from config.settings import (
    ACTION_THRESHOLDS,
    HIGH_CONFIDENCE_THRESHOLD,
    LABEL_MAP_INV,
    MIN_CONFIDENCE_THRESHOLD,
)
from utils.logger import trading_logger


class DecisionEngine:
    """
    Convert raw model probabilities into human-readable trading decisions.

    Usage::

        engine = DecisionEngine()
        decision = engine.decide(proba_vector)
        # → {"prediction": "UP", "confidence": 67.3, "risk": "MEDIUM",
        #    "suggested_action": "BUY"}
    """

    def decide(self, proba: np.ndarray) -> dict:
        """
        Make a trading decision from a single probability vector.

        Args:
            proba: Array of shape (3,) — [P(DOWN), P(SIDEWAYS), P(UP)].

        Returns:
            Dict with keys: prediction, confidence, risk, suggested_action.
        """
        p_down, p_sideways, p_up = float(proba[0]), float(proba[1]), float(proba[2])
        predicted_class = int(np.argmax(proba))
        predicted_label = LABEL_MAP_INV[predicted_class]
        confidence = float(np.max(proba))

        # ── Determine action ─────────────────────────────────
        action = self._determine_action(p_up, p_down, confidence)

        # ── Determine risk level ─────────────────────────────
        risk = self._assess_risk(confidence, p_sideways)

        decision = {
            "prediction": predicted_label,
            "confidence": round(confidence * 100, 1),
            "risk": risk,
            "suggested_action": action,
            "probabilities": {
                "DOWN": round(p_down, 4),
                "SIDEWAYS": round(p_sideways, 4),
                "UP": round(p_up, 4),
            },
        }

        trading_logger.info(
            "Decision: %s | Confidence: %.1f%% | Risk: %s | Action: %s",
            predicted_label, confidence * 100, risk, action,
        )
        return decision

    def decide_batch(self, proba: np.ndarray) -> list[dict]:
        """
        Make decisions for multiple samples.

        Args:
            proba: Array of shape (n, 3).

        Returns:
            List of decision dicts.
        """
        return [self.decide(p) for p in proba]

    # ── Private Helpers ──────────────────────────────────────

    @staticmethod
    def _determine_action(p_up: float, p_down: float, confidence: float) -> str:
        """
        Map probabilities to action, enforcing minimum confidence.

        Rules:
          1. If confidence < MIN_CONFIDENCE_THRESHOLD → AVOID
          2. If P(UP) > threshold → BUY
          3. If P(DOWN) > threshold → SELL
          4. Otherwise → HOLD
        """
        if confidence < MIN_CONFIDENCE_THRESHOLD:
            return "AVOID"

        if p_up > ACTION_THRESHOLDS["BUY"] and p_up > p_down:
            return "BUY"
        elif p_down > ACTION_THRESHOLDS["SELL"] and p_down > p_up:
            return "SELL"
        else:
            return "HOLD"

    @staticmethod
    def _assess_risk(confidence: float, p_sideways: float) -> str:
        """
        Assign risk level based on signal clarity.

        LOW:    High confidence, low ambiguity
        MEDIUM: Moderate confidence
        HIGH:   Low confidence or high sideways probability
        """
        if confidence >= HIGH_CONFIDENCE_THRESHOLD and p_sideways < 0.3:
            return "LOW"
        elif confidence >= MIN_CONFIDENCE_THRESHOLD:
            return "MEDIUM"
        else:
            return "HIGH"
