#!/usr/bin/env python3
"""
NSE Stock Predictor — Main Entry Point

CLI interface for all system operations:
  python main.py train       RELIANCE    — Train models on a stock
  python main.py train-universe           — Train one ensemble per NIFTY50 stock
  python main.py predict     RELIANCE    — Get prediction
  python main.py scan                    — Scan for opportunities
  python main.py backtest    RELIANCE    — Run backtest
  python main.py serve                   — Start FastAPI server
  python main.py bot                     — Start Telegram bot
"""

import argparse
import json
import sys
from pathlib import Path

from config.settings import (
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    NIFTY50_SYMBOLS,
    get_symbol_model_dir,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import system_logger


def cmd_train(args):
    """Train all models on a stock."""
    from models.trainer import ModelTrainer

    symbol = args.symbol
    if not symbol.endswith(".NS"):
        symbol += ".NS"

    system_logger.info("=== TRAINING PIPELINE START (%s) ===", symbol)
    trainer = ModelTrainer()
    results = trainer.train_all(
        symbol=symbol,
        period=args.period,
        interval=args.interval,
    )

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    for model_name, metrics in results.items():
        print(f"\n  {model_name.upper()}:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")
    print("=" * 60)
    print("\nModels saved to:", get_symbol_model_dir(symbol).resolve())


def cmd_train_universe(args):
    """Train independent models for every configured NIFTY50 stock."""
    from models.trainer import ModelTrainer

    trainer = ModelTrainer()
    results = trainer.train_universe(
        symbols=NIFTY50_SYMBOLS,
        period=args.period,
        interval=args.interval,
    )

    failed = []
    print("\n" + "=" * 60)
    print("NIFTY50 TRAINING RESULTS")
    print("=" * 60)
    for symbol, metrics in results.items():
        if "error" in metrics:
            failed.append(symbol)
            print(f"\n  {symbol}: FAILED — {metrics['error']}")
            continue

        print(f"\n  {symbol}:")
        for model_name, model_metrics in metrics.items():
            test_accuracy = model_metrics.get("test_accuracy")
            if test_accuracy is not None:
                print(f"    {model_name}: test accuracy {test_accuracy:.4f}")
            else:
                print(f"    {model_name}: trained")
    print("=" * 60)
    print(f"\nTrained: {len(results) - len(failed)}/{len(results)}")
    if failed:
        print("Failed: " + ", ".join(failed))
        sys.exit(1)


def cmd_predict(args):
    """Get prediction for a stock."""
    from _prediction_pipeline import PredictionPipeline

    symbol = args.symbol
    if not symbol.endswith(".NS"):
        symbol += ".NS"

    pipeline = PredictionPipeline()
    result = pipeline.predict_single(symbol)

    print("\n" + "=" * 60)
    print(f"PREDICTION: {result.get('stock', symbol)}")
    print("=" * 60)
    print(json.dumps(result, indent=2, default=str))
    print("=" * 60)


def cmd_scan(args):
    """Scan for trading opportunities."""
    from scanner.stock_scanner import StockScanner

    scanner = StockScanner()
    results = scanner.scan()

    print("\n" + "=" * 60)
    print(f"SCANNER: Found {len(results)} opportunities")
    print("=" * 60)

    for i, opp in enumerate(results[:15], 1):
        signals = ", ".join(opp.get("signals", []))
        print(
            f"  {i:2d}. {opp['symbol']:20s} | "
            f"Score: {opp['score']:3d} | "
            f"₹{opp['current_price']:>10.2f} | "
            f"RSI: {opp.get('rsi', 0):5.1f} | "
            f"Vol: {opp.get('volume_ratio', 0):.1f}× | "
            f"{signals}"
        )
    print("=" * 60)


def cmd_backtest(args):
    """Run backtesting."""
    from _prediction_pipeline import PredictionPipeline
    from backtesting.backtester import Backtester

    symbol = args.symbol
    if not symbol.endswith(".NS"):
        symbol += ".NS"

    pipeline = PredictionPipeline()
    df, predictions, probabilities = pipeline.prepare_backtest_data(
        symbol, period=args.period, interval=args.interval
    )

    bt = Backtester()
    report = bt.run(df, predictions, probabilities)

    print("\n" + "=" * 60)
    print(f"BACKTEST REPORT: {symbol}")
    print("=" * 60)

    key_metrics = [
        ("Accuracy", report.get("accuracy"), ".1%"),
        ("Win Rate", report.get("win_rate"), ".1%"),
        ("Total Return", report.get("total_return_pct"), ".2f"),
        ("Sharpe Ratio", report.get("sharpe_ratio"), ".2f"),
        ("Sortino Ratio", report.get("sortino_ratio"), ".2f"),
        ("Max Drawdown", report.get("max_drawdown"), ".1%"),
        ("Profit Factor", report.get("profit_factor"), ".2f"),
        ("Total Trades", report.get("total_trades"), "d"),
        ("Final Equity", report.get("final_equity"), ",.0f"),
    ]

    for name, value, fmt in key_metrics:
        if value is not None:
            if fmt.endswith("%"):
                print(f"  {name:20s}: {value:{fmt}}")
            elif fmt == "d":
                print(f"  {name:20s}: {int(value)}")
            elif fmt == ",.0f":
                print(f"  {name:20s}: ₹{value:{fmt}}")
            else:
                print(f"  {name:20s}: {value:{fmt}}")

    print("=" * 60)

    # Save report
    report_path = Path("saved_data") / f"backtest_{symbol.replace('.NS', '')}.json"
    Backtester.save_report(report, report_path)
    print(f"\nReport saved to: {report_path.resolve()}")


def cmd_serve(args):
    """Start the FastAPI server."""
    import uvicorn
    from config.settings import API_HOST, API_PORT

    print(f"\n🚀 Starting API server at http://{API_HOST}:{API_PORT}")
    print(f"   Swagger UI: http://localhost:{API_PORT}/docs\n")
    uvicorn.run(
        "api.main:app",
        host=API_HOST,
        port=args.port or API_PORT,
        reload=False,
    )


def cmd_bot(args):
    """Start the Telegram bot."""
    from bot.telegram_bot import TelegramBot

    bot = TelegramBot()
    bot.run()


def main():
    parser = argparse.ArgumentParser(
        description="NSE Stock Predictor — Quant-level Trading Intelligence System",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── train ─────────────────────────────────────────────
    p_train = subparsers.add_parser("train", help="Train models on a stock")
    p_train.add_argument("symbol", help="Stock symbol (e.g. RELIANCE)")
    p_train.add_argument(
        "--period", default=DEFAULT_PERIOD, help=f"Data period (default: {DEFAULT_PERIOD})"
    )
    p_train.add_argument(
        "--interval",
        default=DEFAULT_INTERVAL,
        help=f"Candle interval (default: {DEFAULT_INTERVAL})",
    )

    p_universe = subparsers.add_parser(
        "train-universe", help="Train one ensemble for each NIFTY50 stock"
    )
    p_universe.add_argument(
        "--period", default=DEFAULT_PERIOD, help=f"Data period (default: {DEFAULT_PERIOD})"
    )
    p_universe.add_argument(
        "--interval",
        default=DEFAULT_INTERVAL,
        help=f"Candle interval (default: {DEFAULT_INTERVAL})",
    )

    # ── predict ───────────────────────────────────────────
    p_predict = subparsers.add_parser("predict", help="Get prediction for a stock")
    p_predict.add_argument("symbol", help="Stock symbol (e.g. RELIANCE)")

    # ── scan ──────────────────────────────────────────────
    subparsers.add_parser("scan", help="Scan NIFTY50 for opportunities")

    # ── backtest ──────────────────────────────────────────
    p_bt = subparsers.add_parser("backtest", help="Run backtesting")
    p_bt.add_argument("symbol", help="Stock symbol (e.g. RELIANCE)")
    p_bt.add_argument(
        "--period", default=DEFAULT_PERIOD, help=f"Data period (default: {DEFAULT_PERIOD})"
    )
    p_bt.add_argument(
        "--interval",
        default=DEFAULT_INTERVAL,
        help=f"Candle interval (default: {DEFAULT_INTERVAL})",
    )

    # ── serve ─────────────────────────────────────────────
    p_serve = subparsers.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--port", type=int, help="Port number")

    # ── bot ───────────────────────────────────────────────
    subparsers.add_parser("bot", help="Start Telegram bot")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    command_map = {
        "train": cmd_train,
        "train-universe": cmd_train_universe,
        "predict": cmd_predict,
        "scan": cmd_scan,
        "backtest": cmd_backtest,
        "serve": cmd_serve,
        "bot": cmd_bot,
    }

    try:
        command_map[args.command](args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(0)
    except Exception as exc:
        system_logger.error("Fatal error: %s", exc, exc_info=True)
        print(f"\n❌ Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
