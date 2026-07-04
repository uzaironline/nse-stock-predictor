"""
Telegram Bot — Interactive bot for receiving stock predictions,
running scans, and getting alerts.

Commands:
  /start       — Welcome message
  /predict SYM — Get prediction for a stock
  /scan        — Scan for opportunities
  /watchlist   — Predictions for watchlist stocks
  /help        — Show help
"""

import asyncio
from pathlib import Path
from typing import Optional

from config.settings import (
    DEFAULT_WATCHLIST,
    TELEGRAM_BOT_TOKEN,
    ALERT_INTERVAL_SEC,
)
from utils.logger import system_logger

# Attempt to import telegram — graceful fallback if not installed
try:
    from telegram import Update
    from telegram.ext import (
        Application,
        CommandHandler,
        ContextTypes,
    )
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    system_logger.warning(
        "python-telegram-bot not installed. Telegram bot will not be available."
    )


class TelegramBot:
    """
    Async Telegram bot for stock prediction alerts.

    Requires TELEGRAM_BOT_TOKEN env variable.
    """

    def __init__(self, token: Optional[str] = None):
        self.token = token or TELEGRAM_BOT_TOKEN
        self._predictor = None  # Lazy-loaded prediction pipeline

        if not TELEGRAM_AVAILABLE:
            raise RuntimeError(
                "python-telegram-bot is not installed. "
                "Install it with: pip install python-telegram-bot"
            )
        if not self.token:
            raise ValueError(
                "TELEGRAM_BOT_TOKEN not set. "
                "Set it as an environment variable or pass it to the constructor."
            )

    def _get_predictor(self):
        """Lazy-load the prediction pipeline to avoid circular imports."""
        if self._predictor is None:
            from _prediction_pipeline import PredictionPipeline
            self._predictor = PredictionPipeline()
        return self._predictor

    # ── Command Handlers ─────────────────────────────────────

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command."""
        msg = (
            "🤖 *NSE Stock Predictor Bot*\n\n"
            "I predict short-term (10-15 min) price movements for NSE stocks "
            "using ensemble ML models.\n\n"
            "*Commands:*\n"
            "/predict SYMBOL — Get prediction (e.g. /predict RELIANCE)\n"
            "/scan — Scan NIFTY50 for opportunities\n"
            "/watchlist — Get predictions for watchlist\n"
            "/help — Show this help message\n\n"
            "⚠️ _Predictions are probabilistic and NOT financial advice._"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command."""
        await self.cmd_start(update, context)

    async def cmd_predict(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /predict SYMBOL command."""
        if not context.args:
            await update.message.reply_text(
                "Usage: /predict SYMBOL\nExample: /predict RELIANCE"
            )
            return

        symbol = context.args[0].upper()
        if not symbol.endswith(".NS"):
            symbol += ".NS"

        await update.message.reply_text(f"⏳ Analyzing {symbol}...")

        try:
            predictor = self._get_predictor()
            result = predictor.predict_single(symbol)

            from bot.alert_formatter import format_telegram_alert
            alert = format_telegram_alert(result)
            await update.message.reply_text(alert, parse_mode="Markdown")

        except Exception as exc:
            system_logger.error("Prediction error for %s: %s", symbol, exc)
            await update.message.reply_text(
                f"❌ Error analyzing {symbol}: {str(exc)}"
            )

    async def cmd_scan(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /scan command."""
        await update.message.reply_text("🔍 Scanning NIFTY50 stocks...")

        try:
            from scanner.stock_scanner import StockScanner
            from bot.alert_formatter import format_scan_results

            scanner = StockScanner()
            results = scanner.scan()
            msg = format_scan_results(results)
            await update.message.reply_text(msg, parse_mode="Markdown")

        except Exception as exc:
            system_logger.error("Scan error: %s", exc)
            await update.message.reply_text(f"❌ Scan error: {str(exc)}")

    async def cmd_watchlist(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /watchlist command."""
        await update.message.reply_text("📋 Analyzing watchlist...")

        try:
            predictor = self._get_predictor()
            results = []
            for symbol in DEFAULT_WATCHLIST[:5]:  # Limit to 5 for speed
                try:
                    result = predictor.predict_single(symbol)
                    result["stock"] = symbol.replace(".NS", "")
                    results.append(result)
                except Exception:
                    continue

            if not results:
                await update.message.reply_text("No predictions available.")
                return

            msg = "📊 *WATCHLIST PREDICTIONS*\n━━━━━━━━━━━━━━━━━━━\n\n"
            for r in results:
                emoji = {"UP": "🟢", "DOWN": "🔴", "SIDEWAYS": "🟡"}.get(
                    r.get("prediction", ""), "⚪"
                )
                msg += (
                    f"{emoji} *{r.get('stock', 'N/A')}* — "
                    f"{r.get('prediction', 'N/A')} "
                    f"({r.get('confidence', 0)}%)\n"
                )
            msg += "\n━━━━━━━━━━━━━━━━━━━"
            await update.message.reply_text(msg, parse_mode="Markdown")

        except Exception as exc:
            system_logger.error("Watchlist error: %s", exc)
            await update.message.reply_text(f"❌ Error: {str(exc)}")

    # ── Run ──────────────────────────────────────────────────

    def run(self) -> None:
        """Start the Telegram bot (blocking)."""
        system_logger.info("Starting Telegram bot...")

        app = Application.builder().token(self.token).build()

        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("help", self.cmd_help))
        app.add_handler(CommandHandler("predict", self.cmd_predict))
        app.add_handler(CommandHandler("scan", self.cmd_scan))
        app.add_handler(CommandHandler("watchlist", self.cmd_watchlist))

        system_logger.info("Telegram bot is running. Send /start to begin.")
        app.run_polling(drop_pending_updates=True)
