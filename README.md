# 📈 NSE Stock Predictor

A **quant-level stock prediction system** for the Indian National Stock Exchange (NSE), powered by an ensemble of XGBoost, LightGBM, and LSTM deep learning models. Features real-time predictions, technical analysis, backtesting, and a beautiful web dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **Ensemble ML Models** | XGBoost + LightGBM + LSTM for robust predictions |
| 📊 **Technical Analysis** | RSI, MACD, Bollinger Bands, EMA, ATR, Stochastic & more |
| 🔍 **Stock Scanner** | Scans NIFTY50 for high-probability trading opportunities |
| 📈 **Backtesting Engine** | Full historical simulation with realistic slippage & commissions |
| 🌐 **Web Dashboard** | Real-time interactive dashboard with charts and analytics |
| ⚡ **FastAPI Backend** | High-performance REST API with Swagger documentation |
| 🤖 **Telegram Bot** | Real-time alerts and predictions via Telegram |
| 🛡️ **Risk Management** | ATR-based stop losses, position sizing, and risk-reward filtering |

---

## 🏗️ Architecture

```
stock-predictor/
├── api/                    # FastAPI server & routes
├── backtesting/            # Backtesting engine
├── bot/                    # Telegram bot
├── config/                 # System configuration & hyperparameters
├── data/                   # Data fetching, preprocessing, live feed
├── ensemble/               # Ensemble model combiner
├── features/               # Feature engineering pipeline
│   ├── technical_indicators.py
│   ├── microstructure.py
│   ├── time_features.py
│   └── pipeline.py
├── models/                 # ML models (XGBoost, LightGBM, LSTM)
├── risk/                   # Risk management module
├── scanner/                # Stock scanner for opportunities
├── static/                 # Web dashboard (HTML/CSS/JS)
├── utils/                  # Logging utilities
├── main.py                 # CLI entry point
└── requirements.txt        # Python dependencies
```

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/soumya095/nse-stock-predictor.git
cd nse-stock-predictor
```

### 2. Install Dependencies

On Windows, create and activate the virtual environment using the instructions in
[Windows setup](#windows-setup). Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

### 3. Train Models

```bash
# Run these commands from the activated project virtual environment
# Train one stock
python main.py train RELIANCE

# Or train a separate ensemble for every stock in the configured NIFTY50 list
python main.py train-universe
```

### 4. Start the Server

```bash
python main.py serve
```

Then open **http://localhost:8000** for the web dashboard and **http://localhost:8000/docs** for API documentation.

---

## 💻 CLI Commands

| Command | Description | Example |
|---------|-------------|---------|
| `train` | Train all models on a stock | `python main.py train RELIANCE` |
| `train-universe` | Train a separate ensemble for every NIFTY50 stock | `python main.py train-universe` |
| `predict` | Get prediction for a stock | `python main.py predict TCS` |
| `scan` | Scan NIFTY50 for opportunities | `python main.py scan` |
| `backtest` | Run historical backtest | `python main.py backtest INFY` |
| `serve` | Start FastAPI web server | `python main.py serve` |
| `bot` | Start Telegram bot | `python main.py bot` |

Trained ticker-specific model files are stored under `saved_models/stocks/<ticker>/`.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/predict/{symbol}` | Get stock prediction |
| `GET` | `/api/scan` | Scan for opportunities |
| `GET` | `/api/backtest/{symbol}` | Run backtest |
| `GET` | `/api/health` | Server health check |

Full API documentation available at `/docs` (Swagger UI) when the server is running.

---

## 🧠 How It Works

1. **Data Fetching** — Historical OHLCV data from Yahoo Finance (via `yfinance`)
2. **Feature Engineering** — 40+ technical indicators including RSI, MACD, Bollinger Bands, ATR, volume microstructure, and time-based features
3. **Model Training** — Three models trained sequentially for each selected stock:
   - **XGBoost** — Gradient boosted trees (fast, accurate)
   - **LightGBM** — Light gradient boosting (handles large datasets)
   - **LSTM** — Deep learning for sequential pattern recognition
4. **Ensemble Prediction** — Weighted combination (35% XGB + 35% LGBM + 30% LSTM)
5. **Decision Engine** — Converts probabilities into actionable BUY/SELL/HOLD signals
6. **Risk Management** — ATR-based stop losses with position sizing

---

## ⚙️ Configuration

All hyperparameters and settings are centralized in [`config/settings.py`](config/settings.py):

- **Stock universe** — NIFTY50 watchlist
- **Model hyperparameters** — XGBoost, LightGBM, LSTM configs
- **Risk parameters** — Stop loss multipliers, position sizing
- **Feature settings** — Indicator periods, lookback windows

---

## 📋 Requirements

- Python 3.10–3.12 (Python 3.12 is recommended)
- ~2GB RAM for model training
- Internet connection for live data

### Windows setup

Create an isolated environment with Python 3.12.7:

```powershell
py -3.12.7 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

With the environment activated, retrain one ensemble for every symbol in
`NIFTY50_SYMBOLS`:

```powershell
python main.py train-universe
```

Alternatively, run the environment's interpreter directly without activating it:

```powershell
.\.venv\Scripts\python.exe main.py train-universe
```

Start the API server directly from the virtual environment without activating it:

```powershell
.\.venv\Scripts\python.exe main.py serve
```

This uses the configured training defaults (`60d` of `5m` candles) and saves each
stock's XGBoost, LightGBM, and LSTM models under `saved_models/stocks/<ticker>/`.

If importing pandas fails with `An Application Control policy has blocked this file`, contact your
organization's IT administrator or add the project virtual environment's package DLLs to the
approved Application Control policy. Python dependencies should not be bypassed or disabled.

---

## 🛠️ Tech Stack

- **ML**: scikit-learn, XGBoost, LightGBM, PyTorch
- **Data**: pandas, NumPy, yfinance, TA-Lib
- **API**: FastAPI, Uvicorn, Pydantic
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Bot**: python-telegram-bot

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Yahoo Finance](https://finance.yahoo.com/) for market data
- [FastAPI](https://fastapi.tiangolo.com/) for the high-performance API framework
- [PyTorch](https://pytorch.org/) for deep learning capabilities

---

<p align="center">
  Made with ❤️ for the Indian Stock Market
</p>
