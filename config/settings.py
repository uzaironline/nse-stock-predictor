"""
Central Configuration for NSE Stock Prediction System.

All system-wide settings, hyperparameters, and API configurations
are centralized here. Override via environment variables where noted.
"""

import os
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "saved_data"
MODEL_DIR = BASE_DIR / "saved_models"
LOG_DIR = BASE_DIR / "logs"

# Create dirs if missing
for d in [DATA_DIR, MODEL_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def get_symbol_model_dir(symbol: str) -> Path:
    """Return a filesystem-safe model directory for an NSE symbol."""
    normalized = symbol.strip().upper()
    if normalized.endswith(".NS"):
        normalized = normalized[:-3]
    slug = re.sub(r"[^A-Z0-9_-]", "_", normalized)
    if not slug:
        raise ValueError("Stock symbol must contain at least one alphanumeric character")
    return MODEL_DIR / "stocks" / slug


# ──────────────────────────────────────────────────────────────
# Stock Universe (NSE)
# ──────────────────────────────────────────────────────────────
DEFAULT_WATCHLIST = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "BHARTIARTL.NS",
    "WIPRO.NS",
    "MARUTI.NS",
]

# NIFTY50 index for scanning
NIFTY50_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "ITC.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "MARUTI.NS", "WIPRO.NS",
    "HCLTECH.NS", "ASIANPAINT.NS", "TITAN.NS", "SUNPHARMA.NS", "ULTRACEMCO.NS",
    "NESTLEIND.NS", "BAJAJFINSV.NS", "TATAMOTORS.NS", "NTPC.NS", "POWERGRID.NS",
    "M&M.NS", "TECHM.NS", "TATASTEEL.NS", "ONGC.NS", "JSWSTEEL.NS",
    "ADANIENT.NS", "ADANIPORTS.NS", "COALINDIA.NS", "GRASIM.NS", "DIVISLAB.NS",
    "BPCL.NS", "BRITANNIA.NS", "CIPLA.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "INDUSINDBK.NS", "APOLLOHOSP.NS",
    "TATACONSUM.NS", "SBILIFE.NS", "HDFCLIFE.NS", "UPL.NS", "BAJAJ-AUTO.NS",
    "SHRIRAMFIN.NS",
]

# ──────────────────────────────────────────────────────────────
# Data Settings
# ──────────────────────────────────────────────────────────────
DEFAULT_INTERVAL = "5m"           # Default candle interval for training, prediction, and backtesting
DEFAULT_PERIOD = "60d"            # Default training/backtest lookback (Yahoo Finance 5m history limit)
RECENT_DATA_PERIOD = "5d"         # Recent history fetched for predictions and scanning
LIVE_POLL_INTERVAL_SEC = 30       # How often to poll for live data

# ──────────────────────────────────────────────────────────────
# Feature Engineering
# ──────────────────────────────────────────────────────────────
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BB_PERIOD = 20
BB_STD = 2
EMA_PERIODS = [9, 21, 50]
SMA_PERIODS = [20, 50]
ATR_PERIOD = 14
STOCH_PERIOD = 14
VOLUME_SMA_PERIOD = 20

# ──────────────────────────────────────────────────────────────
# Target Label Generation
# ──────────────────────────────────────────────────────────────
# Price change threshold for UP/DOWN classification
# If abs(pct_change) < threshold → SIDEWAYS
PREDICTION_HORIZON = 3           # Number of future candles (15 min at the default 5m interval)
SIDEWAYS_THRESHOLD = 0.002       # 0.2% threshold for sideways classification

# Label encoding
LABEL_MAP = {"DOWN": 0, "SIDEWAYS": 1, "UP": 2}
LABEL_MAP_INV = {v: k for k, v in LABEL_MAP.items()}

# ──────────────────────────────────────────────────────────────
# Model Settings
# ──────────────────────────────────────────────────────────────
LOOKBACK_WINDOW = 30             # Number of past candles for LSTM input

# XGBoost
XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "random_state": 42,
    "n_jobs": -1,
}

# LightGBM
LGBM_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

# LSTM
LSTM_PARAMS = {
    "input_size": None,           # Set dynamically from feature count
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.3,
    "num_classes": 3,
    "learning_rate": 0.001,
    "batch_size": 64,
    "epochs": 50,
    "patience": 10,               # Early stopping patience
}

# ──────────────────────────────────────────────────────────────
# Ensemble Weights (initial — can be optimized)
# ──────────────────────────────────────────────────────────────
ENSEMBLE_WEIGHTS = {
    "xgboost": 0.35,
    "lightgbm": 0.35,
    "lstm": 0.30,
}

# ──────────────────────────────────────────────────────────────
# Decision Engine Thresholds
# ──────────────────────────────────────────────────────────────
MIN_CONFIDENCE_THRESHOLD = 0.45   # Minimum probability to act
HIGH_CONFIDENCE_THRESHOLD = 0.65  # High confidence level
ACTION_THRESHOLDS = {
    "BUY": 0.50,    # Probability of UP must exceed this
    "SELL": 0.50,   # Probability of DOWN must exceed this
}

# ──────────────────────────────────────────────────────────────
# Risk Management
# ──────────────────────────────────────────────────────────────
MAX_RISK_PER_TRADE = 0.02        # 2% max capital risk per trade
ATR_STOP_LOSS_MULTIPLIER = 1.5   # Stop loss = ATR × multiplier
MIN_RISK_REWARD_RATIO = 1.5      # Minimum reward-to-risk ratio
MAX_POSITION_SIZE_PCT = 0.10     # Max 10% of capital per position

# ──────────────────────────────────────────────────────────────
# Backtesting
# ──────────────────────────────────────────────────────────────
INITIAL_CAPITAL = 1_000_000      # ₹10L starting capital
COMMISSION_PCT = 0.0003          # 0.03% brokerage
SLIPPAGE_PCT = 0.0005            # 0.05% slippage

# ──────────────────────────────────────────────────────────────
# Scanner
# ──────────────────────────────────────────────────────────────
VOLUME_SPIKE_THRESHOLD = 2.0     # Volume > 2× average
ADX_TREND_THRESHOLD = 25         # ADX > 25 indicates strong trend
VOLATILITY_BREAKOUT_FACTOR = 1.5 # Price move > 1.5× ATR

# ──────────────────────────────────────────────────────────────
# Telegram Bot
# ──────────────────────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
ALERT_INTERVAL_SEC = 60          # Seconds between alert checks

# ──────────────────────────────────────────────────────────────
# API Server
# ──────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = int(os.getenv("PORT", 8000))

# ──────────────────────────────────────────────────────────────
# Market Hours (IST)
# ──────────────────────────────────────────────────────────────
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MINUTE = 30
