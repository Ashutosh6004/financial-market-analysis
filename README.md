# Financial Market Analysis

A comprehensive Python framework for algorithmic trading research, pattern recognition, portfolio optimization, and backtesting.

---

## Features

| Module | What it does |
|--------|-------------|
| **Data Fetcher** | Downloads OHLCV data from Yahoo Finance with local disk caching |
| **Technical Analysis** | 30+ indicators: RSI, MACD, Bollinger Bands, ADX, ATR, Stochastic, OBV, MFI, VWAP … |
| **Pattern Recognition** | Head & Shoulders, Double Top/Bottom, Triangles, Flags, Cup & Handle, 10 candlestick patterns |
| **ML Strategy** | XGBoost + LightGBM + Random Forest ensemble, walk-forward validated |
| **Rule-Based Strategies** | Momentum, Mean Reversion, Breakout, Trend Following, Composite voting |
| **Portfolio Optimizer** | Min Variance, Max Sharpe, Risk Parity, Max Diversification, Black-Litterman |
| **Risk Management** | ATR position sizing, VaR / CVaR (historical, parametric, Monte Carlo), drawdown analysis |
| **Backtesting Engine** | Event-driven with commission, slippage, ATR stops & take-profits |
| **Visualization** | Interactive Plotly charts + Matplotlib heatmaps |
| **CLI** | Typer-based command-line interface |

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/<your-username>/financial-market-analysis.git
cd financial-market-analysis

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python main.py --help
```

---

## CLI Usage

### Analyze a symbol
```bash
python main.py analyze AAPL MSFT NVDA
```
Prints RSI, MACD, ADX, Signal Score and opens an interactive candlestick chart.

### Detect chart patterns
```bash
python main.py patterns AAPL --period 1y --min-confidence 0.65
```

### Backtest a strategy
```bash
# Available strategies: momentum | mean_reversion | breakout | trend | composite | ml
python main.py backtest AAPL --strategy composite --period 2y
python main.py backtest TSLA --strategy ml --period 3y
```

### Portfolio optimization
```bash
python main.py optimize --symbols AAPL MSFT GOOGL AMZN NVDA --method all
```

### Scan the watchlist
```bash
python main.py scan --min-score 1.5 --top-n 10
```
Scans all symbols in `WATCHLIST` and surfaces the strongest buy/sell setups.

### Train ML model
```bash
python main.py train AAPL --period 5y
```

### Generate HTML report
```bash
python main.py report AAPL --period 1y
```

---

## Project Structure

```
financial-market-analysis/
├── config/
│   └── settings.py          # All configurable parameters
├── data/
│   └── fetcher.py           # Yahoo Finance + caching
├── analysis/
│   ├── technical.py         # 30+ technical indicators
│   └── patterns.py          # Chart pattern recognition
├── strategies/
│   ├── momentum.py          # Rule-based strategies
│   └── ml_strategy.py       # ML ensemble (XGB + LGB + RF)
├── portfolio/
│   ├── optimizer.py         # MPT + Black-Litterman
│   └── risk.py              # VaR, CVaR, drawdown, position sizing
├── backtesting/
│   └── engine.py            # Event-driven backtester
├── visualization/
│   └── charts.py            # Plotly + Matplotlib charts
├── reports/                 # Generated HTML reports
├── models/                  # Saved ML models
├── main.py                  # CLI entry point
└── requirements.txt
```

---

## Configuration

Edit `config/settings.py` to adjust:

- **Watchlist** — add/remove symbols
- **TA parameters** — RSI period, MACD windows, Bollinger Band settings, etc.
- **Portfolio limits** — max position size, risk-free rate, target volatility
- **Backtest parameters** — commission, slippage, initial capital

Or set environment variables (see `.env.example`):
```
DEFAULT_PERIOD=2y
DEFAULT_INTERVAL=1d
CACHE_EXPIRY_HOURS=24
LOG_LEVEL=INFO
```

---

## Technical Indicators

| Category | Indicators |
|----------|-----------|
| Trend | SMA (20/50/200), EMA (9/21/55), Golden/Death Cross |
| Momentum | RSI, MACD, Stochastic %K/%D, ROC, Williams %R |
| Volatility | Bollinger Bands, ATR, BB Squeeze |
| Volume | OBV, VWAP, MFI, Volume Ratio |
| Trend Strength | ADX, +DI / -DI |
| Support/Resistance | Rolling 20-bar S/R, proximity flags |
| Composite | Signal Score (−3 to +3), Signal Label |

---

## Pattern Recognition

**Reversal patterns:** Head & Shoulders, Inverse H&S, Double Top, Double Bottom
**Continuation patterns:** Symmetrical / Ascending / Descending Triangle, Bull/Bear Flag, Cup & Handle
**Candlestick patterns:** Doji, Hammer, Shooting Star, Bullish/Bearish Engulfing, Morning Star, Three White Soldiers, Three Black Crows

Each pattern includes a **confidence score** and **price target**.

---

## ML Strategy

The ensemble model predicts 5-day forward return direction:

1. **Feature engineering** — 27+ technical features + lagged returns + volatility regime
2. **Time-series split** — 70% train / 15% val / 15% test (no look-ahead leakage)
3. **Ensemble** — XGBoost + LightGBM + Random Forest (soft voting)
4. **Output** — `ML_Signal` (Buy/Hold), `ML_Prob_Up`, `ML_Confidence`

Typical AUC on out-of-sample data: **0.54 – 0.62** (markets are hard!).

---

## Portfolio Optimization

| Method | Description |
|--------|-------------|
| Max Sharpe | Tangency portfolio — maximise risk-adjusted return |
| Min Variance | Global minimum variance portfolio |
| Risk Parity | Equal risk contribution from each asset |
| Max Diversification | Maximise diversification ratio |
| Black-Litterman | Blend market equilibrium with analyst views |
| Equal Weight | 1/N benchmark |

Constraints: per-asset min/max weight, fully invested.

---

## Risk Metrics

- **VaR** — Historical, Parametric, Monte Carlo (95% & 99%, 1-day and scaled)
- **CVaR / Expected Shortfall** — Average loss in the tail
- **Drawdown analysis** — Max drawdown, duration, recovery period, Calmar ratio
- **Position sizing** — ATR-based and fixed-percentage

---

## Disclaimer

> **This project is for educational and research purposes only.**
> Nothing in this repository constitutes financial advice.
> Past performance of any strategy does not guarantee future results.
> Always do your own research before making investment decisions.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
