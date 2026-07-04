"""
Alert Formatter — Formats trading signals as rich Telegram messages
and plain-text alerts.
"""


def format_telegram_alert(prediction: dict) -> str:
    """
    Format a prediction dict as a Telegram message with emojis.

    Args:
        prediction: Enriched dict from DecisionEngine + RiskManager.

    Returns:
        Formatted string suitable for Telegram.
    """
    # Direction emoji
    direction_emoji = {
        "UP": "🟢 UP",
        "DOWN": "🔴 DOWN",
        "SIDEWAYS": "🟡 SIDEWAYS",
    }

    # Action emoji
    action_emoji = {
        "BUY": "✅ BUY",
        "SELL": "🛑 SELL",
        "HOLD": "⏸ HOLD",
        "AVOID": "⚠️ AVOID",
    }

    # Risk emoji
    risk_emoji = {
        "LOW": "🟢 LOW",
        "MEDIUM": "🟡 MEDIUM",
        "HIGH": "🔴 HIGH",
    }

    symbol = prediction.get("stock", "N/A")
    direction = prediction.get("prediction", "N/A")
    confidence = prediction.get("confidence", 0)
    risk = prediction.get("risk", "N/A")
    action = prediction.get("suggested_action", "N/A")
    price = prediction.get("current_price", "N/A")
    stop_loss = prediction.get("stop_loss", None)
    target = prediction.get("target_price", None)
    risk_score = prediction.get("risk_score", None)

    msg = (
        f"📊 *STOCK SIGNAL*\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"📈 *{symbol}*\n\n"
        f"Direction: {direction_emoji.get(direction, direction)}\n"
        f"Confidence: *{confidence}%*\n"
        f"Risk Level: {risk_emoji.get(risk, risk)}\n"
        f"Action: {action_emoji.get(action, action)}\n\n"
        f"💰 Price: ₹{price}\n"
    )

    if stop_loss:
        msg += f"🛡 Stop Loss: ₹{stop_loss}\n"
    if target:
        msg += f"🎯 Target: ₹{target}\n"
    if risk_score is not None:
        msg += f"📉 Risk Score: {risk_score}/100\n"

    msg += (
        f"\n━━━━━━━━━━━━━━━━━━━\n"
        f"⏰ _Prediction valid for next 10-15 min_\n"
        f"⚠️ _Not financial advice. Trade at your own risk._"
    )

    return msg


def format_scan_results(opportunities: list[dict]) -> str:
    """Format scanner results as a Telegram message."""
    if not opportunities:
        return "🔍 *SCANNER RESULTS*\n\nNo opportunities found at this time."

    msg = "🔍 *SCANNER RESULTS*\n━━━━━━━━━━━━━━━━━━━\n\n"

    for i, opp in enumerate(opportunities[:10], 1):
        signals_str = ", ".join(opp.get("signals", []))
        msg += (
            f"{i}. *{opp['symbol'].replace('.NS', '')}*\n"
            f"   Score: {opp['score']}/100 | ₹{opp['current_price']}\n"
            f"   RSI: {opp.get('rsi', 'N/A')} | Vol: {opp.get('volume_ratio', 'N/A')}×\n"
            f"   Signals: _{signals_str}_\n\n"
        )

    msg += "━━━━━━━━━━━━━━━━━━━\n"
    msg += f"_Showing top {min(len(opportunities), 10)} of {len(opportunities)} results_"
    return msg


def format_backtest_report(report: dict) -> str:
    """Format backtest report as a Telegram message."""
    msg = (
        f"📋 *BACKTEST REPORT*\n"
        f"━━━━━━━━━━━━━━━━━━━\n\n"
        f"Total Trades: {report.get('total_trades', 0)}\n"
        f"Accuracy: {report.get('accuracy', 0):.1%}\n"
        f"Win Rate: {report.get('win_rate', 0):.1%}\n"
        f"Return: {report.get('total_return_pct', 0):.2f}%\n\n"
        f"Sharpe Ratio: {report.get('sharpe_ratio', 0):.2f}\n"
        f"Max Drawdown: {report.get('max_drawdown', 0):.1%}\n"
        f"Profit Factor: {report.get('profit_factor', 0):.2f}\n\n"
        f"Final Equity: ₹{report.get('final_equity', 0):,.0f}\n"
        f"━━━━━━━━━━━━━━━━━━━"
    )
    return msg
