"""
API Routes — REST endpoints for predictions, scanning, and backtesting.
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel as PydanticModel

from config.settings import (
    DEFAULT_INTERVAL,
    DEFAULT_WATCHLIST,
    NIFTY50_SYMBOLS,
    RECENT_DATA_PERIOD,
    get_symbol_model_dir,
)
from utils.logger import system_logger

router = APIRouter()


# ── Response Models ──────────────────────────────────────────

class PredictionResponse(PydanticModel):
    stock: str
    prediction: str
    confidence: float
    risk: str
    suggested_action: str
    probabilities: dict
    stop_loss: Optional[float] = None
    target_price: Optional[float] = None
    risk_score: Optional[int] = None
    current_price: Optional[float] = None


class ScanResult(PydanticModel):
    symbol: str
    score: int
    signals: list[str]
    current_price: float
    volume_ratio: float
    rsi: float


class HealthResponse(PydanticModel):
    status: str
    models_loaded: bool
    trained_stocks: int
    total_stocks: int
    version: str


# ── Endpoints ────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and count complete per-stock model sets."""
    model_files = (
        "xgboost_model.pkl",
        "lightgbm_model.pkl",
        "lstm_model.pt",
        "scaler.pkl",
        "feature_columns.pkl",
    )
    trained_stocks = sum(
        all((get_symbol_model_dir(symbol) / name).is_file() for name in model_files)
        for symbol in NIFTY50_SYMBOLS
    )
    return HealthResponse(
        status="healthy",
        models_loaded=trained_stocks > 0,
        trained_stocks=trained_stocks,
        total_stocks=len(NIFTY50_SYMBOLS),
        version="1.0.0",
    )


@router.get("/predict/{symbol}", response_model=PredictionResponse)
async def predict(symbol: str, request: Request):
    """
    Get short-term prediction for a stock.

    Args:
        symbol: NSE stock symbol (e.g. RELIANCE). Automatically appends .NS.
    """
    if not symbol.endswith(".NS"):
        symbol += ".NS"

    try:
        from _prediction_pipeline import PredictionPipeline
        pipeline = PredictionPipeline(
            ensemble_engine=getattr(request.app.state, "ensemble_engine", None)
        )
        result = pipeline.predict_single(symbol)
        result["stock"] = symbol.replace(".NS", "")
        return PredictionResponse(**result)

    except Exception as exc:
        system_logger.error("Prediction API error for %s: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/scan", response_model=list[ScanResult])
async def scan_stocks():
    """Scan NIFTY50 for trading opportunities."""
    try:
        from scanner.stock_scanner import StockScanner
        scanner = StockScanner()
        results = scanner.scan()
        return [ScanResult(**r) for r in results]

    except Exception as exc:
        system_logger.error("Scan API error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/watchlist", response_model=list[PredictionResponse])
async def watchlist_predictions(request: Request):
    """Get predictions for all watchlist stocks."""
    try:
        from _prediction_pipeline import PredictionPipeline
        pipeline = PredictionPipeline(
            ensemble_engine=getattr(request.app.state, "ensemble_engine", None)
        )

        results = []
        for symbol in DEFAULT_WATCHLIST:
            try:
                result = pipeline.predict_single(symbol)
                result["stock"] = symbol.replace(".NS", "")
                results.append(PredictionResponse(**result))
            except Exception as exc:
                system_logger.warning("Skipping %s: %s", symbol, exc)
                continue

        return results

    except Exception as exc:
        system_logger.error("Watchlist API error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/recommendations")
async def get_recommendations(request: Request):
    """
    Get AI-curated stock recommendations.

    Combines scanner signals with ML predictions to surface the best
    opportunities ranked by a composite score.
    """
    try:
        from scanner.stock_scanner import StockScanner
        from _prediction_pipeline import PredictionPipeline

        # Step 1: Scan for technically interesting stocks
        scanner = StockScanner()
        scan_results = scanner.scan()

        # Step 2: Run ML predictions on top scanner picks
        pipeline = PredictionPipeline(
            ensemble_engine=getattr(request.app.state, "ensemble_engine", None)
        )

        recommendations = []
        for opp in scan_results[:20]:  # Limit to top 20 scanner picks
            try:
                symbol = opp["symbol"]
                pred = pipeline.predict_single(symbol)
                pred["stock"] = symbol.replace(".NS", "")

                # Composite recommendation score:
                #   scanner_score (0-100) * 0.4 + ml_confidence (0-100) * 0.4
                #   + action_bonus * 0.2
                action_bonus = {
                    "BUY": 100, "SELL": 80, "HOLD": 30, "AVOID": 0
                }.get(pred.get("suggested_action", "AVOID"), 0)

                composite = (
                    opp["score"] * 0.4
                    + pred.get("confidence", 0) * 0.4
                    + action_bonus * 0.2
                )

                recommendations.append({
                    "stock": pred["stock"],
                    "current_price": pred.get("current_price"),
                    "prediction": pred.get("prediction", "SIDEWAYS"),
                    "confidence": pred.get("confidence", 0),
                    "risk": pred.get("risk", "HIGH"),
                    "suggested_action": pred.get("suggested_action", "AVOID"),
                    "stop_loss": pred.get("stop_loss"),
                    "target_price": pred.get("target_price"),
                    "risk_score": pred.get("risk_score"),
                    "scanner_score": opp["score"],
                    "composite_score": round(composite, 1),
                    "signals": opp.get("signals", []),
                    "rsi": opp.get("rsi", 0),
                    "volume_ratio": opp.get("volume_ratio", 0),
                    "probabilities": pred.get("probabilities", {}),
                    "category": _categorize(pred, opp),
                })
            except Exception as exc:
                system_logger.warning("Recommendation skip %s: %s", opp["symbol"], exc)
                continue

        # Sort by composite score
        recommendations.sort(key=lambda x: x["composite_score"], reverse=True)
        return recommendations

    except Exception as exc:
        system_logger.error("Recommendations API error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


def _categorize(pred: dict, scan: dict) -> str:
    """Assign a human-readable category to a recommendation."""
    action = pred.get("suggested_action", "AVOID")
    signals = scan.get("signals", [])
    rsi = scan.get("rsi", 50)

    if action == "BUY" and any("VOLUME_SPIKE" in s for s in signals):
        return "🔥 Hot Buy — Volume Surge"
    elif action == "BUY" and any("BULLISH" in s for s in signals):
        return "📈 Bullish Momentum"
    elif action == "BUY" and rsi < 35:
        return "💎 Oversold Bounce"
    elif action == "SELL" and any("BEARISH" in s for s in signals):
        return "📉 Bearish Breakdown"
    elif action == "SELL" and rsi > 70:
        return "⚡ Overbought Reversal"
    elif any("BB_SQUEEZE" in s for s in signals):
        return "🎯 Breakout Setup"
    elif any("STRONG_TREND" in s for s in signals):
        return "💪 Strong Trend"
    elif any("RSI_OVERSOLD" in s for s in signals):
        return "💎 Oversold — Watch"
    elif any("RSI_OVERBOUGHT" in s for s in signals):
        return "⚡ Overbought — Watch"
    else:
        return "👀 Monitor"


@router.get("/index/{symbol}")
async def index_prediction(symbol: str, request: Request):
    """
    Get prediction + chart data for NIFTY/BANKNIFTY indices.

    Args:
        symbol: 'NIFTY' or 'BANKNIFTY'
    """
    symbol_map = {
        "NIFTY": "^NSEI",
        "NIFTY50": "^NSEI",
        "BANKNIFTY": "^NSEBANK",
    }
    ticker = symbol_map.get(symbol.upper(), f"^{symbol.upper()}")

    try:
        from data.fetcher import DataFetcher
        from features.pipeline import FeaturePipeline
        from _prediction_pipeline import PredictionPipeline
        import numpy as np

        fetcher = DataFetcher()

        # Fetch recent data for the chart
        df = fetcher.fetch_historical(
            ticker, period=RECENT_DATA_PERIOD, interval=DEFAULT_INTERVAL
        )
        if df.empty:
            raise ValueError(f"No data for {ticker}")

        # Build chart data (last 100 candles)
        chart_df = df.tail(100).copy()
        chart_data = []
        for _, row in chart_df.iterrows():
            chart_data.append({
                "time": str(row.name) if hasattr(row, 'name') else "",
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row.get("Volume", 0)),
            })

        # Support/resistance from recent highs/lows
        recent = df.tail(200)
        current_price = float(df["Close"].iloc[-1])
        high_20 = float(recent["High"].rolling(20).max().iloc[-1])
        low_20 = float(recent["Low"].rolling(20).min().iloc[-1])
        high_50 = float(recent["High"].rolling(50).max().iloc[-1])
        low_50 = float(recent["Low"].rolling(50).min().iloc[-1])

        # SMA for trend
        sma_20 = float(recent["Close"].rolling(20).mean().iloc[-1])
        sma_50 = float(recent["Close"].rolling(50).mean().iloc[-1])

        # Day change
        day_open = float(df[df.index.date == df.index[-1].date()]["Open"].iloc[0])
        day_change = current_price - day_open
        day_change_pct = (day_change / day_open) * 100

        # Run ML prediction
        pipeline = PredictionPipeline(
            ensemble_engine=getattr(request.app.state, "ensemble_engine", None)
        )
        prediction = pipeline.predict_single(ticker)

        return {
            "symbol": symbol.upper(),
            "ticker": ticker,
            "current_price": round(current_price, 2),
            "day_change": round(day_change, 2),
            "day_change_pct": round(day_change_pct, 2),
            "day_open": round(day_open, 2),
            "day_high": round(float(df[df.index.date == df.index[-1].date()]["High"].max()), 2),
            "day_low": round(float(df[df.index.date == df.index[-1].date()]["Low"].min()), 2),
            "prediction": prediction.get("prediction", "SIDEWAYS"),
            "confidence": prediction.get("confidence", 0),
            "risk": prediction.get("risk", "HIGH"),
            "suggested_action": prediction.get("suggested_action", "HOLD"),
            "probabilities": prediction.get("probabilities", {}),
            "support_resistance": {
                "resistance_1": round(high_20, 2),
                "resistance_2": round(high_50, 2),
                "support_1": round(low_20, 2),
                "support_2": round(low_50, 2),
                "sma_20": round(sma_20, 2),
                "sma_50": round(sma_50, 2),
            },
            "chart_data": chart_data,
        }

    except Exception as exc:
        system_logger.error("Index prediction error for %s: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/backtest/{symbol}")
async def run_backtest(symbol: str):
    """Run backtesting on historical data for a symbol."""
    if not symbol.endswith(".NS"):
        symbol += ".NS"

    try:
        from _prediction_pipeline import PredictionPipeline
        from backtesting.backtester import Backtester

        pipeline = PredictionPipeline()
        df, predictions, probabilities = pipeline.prepare_backtest_data(symbol)

        bt = Backtester()
        report = bt.run(df, predictions, probabilities)
        return report

    except Exception as exc:
        system_logger.error("Backtest API error for %s: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=str(exc))
