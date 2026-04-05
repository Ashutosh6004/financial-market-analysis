"""
Central configuration for the Financial Market Analysis project.
Override any value by setting the corresponding environment variable.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

for d in (CACHE_DIR, REPORTS_DIR, MODELS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ─── Data ─────────────────────────────────────────────────────────────────────
DEFAULT_PERIOD = os.getenv("DEFAULT_PERIOD", "2y")       # yfinance period string
DEFAULT_INTERVAL = os.getenv("DEFAULT_INTERVAL", "1d")   # 1m, 5m, 15m, 1h, 1d
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() == "true"
CACHE_EXPIRY_HOURS = int(os.getenv("CACHE_EXPIRY_HOURS", "24"))

# ─── Universe of symbols ──────────────────────────────────────────────────────
WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",   # Mega-cap tech
    "META", "TSLA", "BRK-B", "JPM", "V",         # Mixed large-cap
    "SPY", "QQQ", "IWM",                           # ETFs
    "BTC-USD", "ETH-USD",                          # Crypto
    "GLD", "SLV",                                  # Commodities
    "^GSPC", "^DJI", "^VIX",                       # Indices
]

# ─── Technical Analysis ───────────────────────────────────────────────────────
TA_CONFIG = {
    "sma_periods": [20, 50, 200],
    "ema_periods": [9, 21, 55],
    "rsi_period": 14,
    "rsi_overbought": 70,
    "rsi_oversold": 30,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "bb_period": 20,
    "bb_std": 2,
    "atr_period": 14,
    "stoch_k": 14,
    "stoch_d": 3,
    "adx_period": 14,
    "volume_sma": 20,
}

# ─── Pattern Recognition ──────────────────────────────────────────────────────
PATTERN_CONFIG = {
    "lookback": 120,          # candles to look back for patterns
    "min_pattern_bars": 5,    # minimum bars for a valid pattern
    "pivot_window": 5,        # bars each side for a pivot point
    "tolerance": 0.02,        # 2% price tolerance for pattern matching
}

# ─── Machine Learning ─────────────────────────────────────────────────────────
ML_CONFIG = {
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "forward_window": 5,      # days ahead to predict
    "features_lag": [1, 3, 5, 10, 20],
    "random_state": 42,
    "cv_folds": 5,
}

# ─── Portfolio ────────────────────────────────────────────────────────────────
PORTFOLIO_CONFIG = {
    "initial_capital": 100_000,
    "risk_free_rate": 0.045,      # annualised, use current T-bill rate
    "max_position_pct": 0.20,     # max 20% in any single asset
    "min_position_pct": 0.01,
    "rebalance_frequency": "monthly",
    "target_volatility": 0.15,    # annualised
}

# ─── Backtesting ─────────────────────────────────────────────────────────────
BACKTEST_CONFIG = {
    "commission": 0.001,      # 0.1% per trade
    "slippage": 0.0005,       # 0.05% slippage
    "initial_capital": 100_000,
}

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = LOGS_DIR / "market_analysis.log"
