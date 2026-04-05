"""
Financial Market Analysis — Main Entry Point
=============================================
A single CLI that wires together all modules.

Commands
--------
  analyze   — Run full technical analysis on one or more symbols
  patterns  — Detect chart patterns
  backtest  — Run a strategy backtest
  optimize  — Portfolio optimization
  train     — Train the ML model
  scan      — Scan the entire watchlist for signals
  report    — Generate HTML report for a symbol

Usage:
    python main.py analyze AAPL MSFT
    python main.py backtest AAPL --strategy momentum
    python main.py optimize --symbols AAPL MSFT GOOGL
    python main.py scan
    python main.py train AAPL
    python main.py report AAPL
"""

import sys
from pathlib import Path
from typing import Optional

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich import print as rprint

from config.settings import (
    WATCHLIST, LOG_LEVEL, LOG_FILE, REPORTS_DIR, DEFAULT_PERIOD, DEFAULT_INTERVAL
)

# Configure logger
logger.remove()
logger.add(sys.stderr, level=LOG_LEVEL, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
logger.add(LOG_FILE, level="DEBUG", rotation="10 MB", retention="30 days")

app = typer.Typer(
    name="market-analysis",
    help="Financial Market Analysis & Algorithmic Trading Framework",
    rich_markup_mode="rich",
)
console = Console()


# ── analyze ───────────────────────────────────────────────────────────────────

@app.command()
def analyze(
    symbols: list[str] = typer.Argument(..., help="Ticker symbols, e.g. AAPL MSFT"),
    period: str = typer.Option(DEFAULT_PERIOD, help="yfinance period (1y, 2y, 5y …)"),
    interval: str = typer.Option(DEFAULT_INTERVAL, help="Bar interval (1d, 1h …)"),
    chart: bool = typer.Option(True, help="Open interactive chart"),
    save: bool = typer.Option(False, help="Save chart HTML to reports/"),
):
    """Run full technical analysis and display a signal summary."""
    from data.fetcher import DataFetcher
    from analysis.technical import TechnicalAnalysis

    fetcher = DataFetcher()
    for sym in symbols:
        console.rule(f"[bold cyan]{sym}[/bold cyan]")
        df = fetcher.get(sym, period=period, interval=interval)
        if df.empty:
            logger.warning(f"No data for {sym}")
            continue

        df = TechnicalAnalysis(df).compute_all()
        latest = df.iloc[-1]

        # Print summary table
        table = Table(title=f"{sym} — Latest Signals", show_header=True)
        table.add_column("Indicator", style="dim")
        table.add_column("Value", justify="right")
        table.add_column("Status", justify="center")

        def _status(val, lo, hi, invert=False):
            if val < lo:
                return "[green]Oversold[/green]" if not invert else "[red]Overbought[/red]"
            if val > hi:
                return "[red]Overbought[/red]" if not invert else "[green]Oversold[/green]"
            return "[yellow]Neutral[/yellow]"

        rsi = latest.get("RSI", float("nan"))
        macd = latest.get("MACD", float("nan"))
        macd_sig = latest.get("MACD_Signal", float("nan"))
        adx = latest.get("ADX", float("nan"))
        score = latest.get("Signal_Score", float("nan"))
        signal = str(latest.get("Signal", "N/A"))

        table.add_row("Close", f"${latest['Close']:.2f}", "")
        table.add_row("RSI (14)", f"{rsi:.1f}", _status(rsi, 30, 70))
        table.add_row("MACD", f"{macd:.3f}", "[green]Bullish[/green]" if macd > macd_sig else "[red]Bearish[/red]")
        table.add_row("ADX", f"{adx:.1f}", "[green]Trending[/green]" if adx > 25 else "[yellow]Ranging[/yellow]")
        table.add_row("Signal Score", f"{score:.2f}", f"[bold]{signal}[/bold]")
        if "SMA_50" in latest and "SMA_200" in latest:
            gc = latest["Golden_Cross"]
            table.add_row("MA Cross", "", "[green]Golden Cross[/green]" if gc else "[red]Death Cross[/red]")

        console.print(table)

        # Charts
        if chart or save:
            from visualization.charts import candlestick_with_indicators
            save_path = REPORTS_DIR / f"{sym}_analysis.html" if save else None
            candlestick_with_indicators(df, show=chart, save_path=save_path)


# ── patterns ──────────────────────────────────────────────────────────────────

@app.command()
def patterns(
    symbol: str = typer.Argument(..., help="Ticker symbol"),
    period: str = typer.Option("1y"),
    chart: bool = typer.Option(True),
    min_confidence: float = typer.Option(0.6, help="Minimum confidence threshold"),
):
    """Detect chart patterns and display results."""
    from data.fetcher import DataFetcher
    from analysis.technical import TechnicalAnalysis
    from analysis.patterns import PatternRecognizer

    fetcher = DataFetcher()
    df = fetcher.get(symbol, period=period)
    if df.empty:
        logger.error(f"No data for {symbol}")
        raise typer.Exit(1)

    df = TechnicalAnalysis(df).compute_all()
    found = PatternRecognizer(df).detect_all()
    found = [p for p in found if p.confidence >= min_confidence]

    console.rule(f"[bold cyan]{symbol} — Pattern Detection[/bold cyan]")
    if not found:
        console.print("[yellow]No patterns found above confidence threshold.[/yellow]")
        return

    table = Table(show_header=True, title=f"{len(found)} patterns detected")
    for col in ["Pattern", "Type", "Direction", "Start", "End", "Confidence", "Target"]:
        table.add_column(col, justify="center" if col in ("Confidence", "Target") else "left")

    dir_color = {"bullish": "green", "bearish": "red", "neutral": "yellow"}
    for p in sorted(found, key=lambda x: x.end_date, reverse=True):
        color = dir_color.get(p.direction, "white")
        table.add_row(
            p.name, p.pattern_type,
            f"[{color}]{p.direction}[/{color}]",
            str(p.start_date.date()), str(p.end_date.date()),
            f"{p.confidence:.0%}",
            f"${p.price_target:.2f}" if p.price_target else "—",
        )
    console.print(table)

    if chart:
        from visualization.charts import pattern_overlay
        pattern_overlay(df, found, show=True)


# ── backtest ──────────────────────────────────────────────────────────────────

@app.command()
def backtest(
    symbol: str = typer.Argument(..., help="Ticker symbol"),
    strategy: str = typer.Option("composite", help="momentum|mean_reversion|breakout|trend|composite|ml"),
    period: str = typer.Option("2y"),
    chart: bool = typer.Option(True),
    save: bool = typer.Option(False),
):
    """Backtest a strategy on historical data."""
    from data.fetcher import DataFetcher
    from analysis.technical import TechnicalAnalysis
    from backtesting.engine import Backtester

    fetcher = DataFetcher()
    df = fetcher.get(symbol, period=period)
    if df.empty:
        logger.error(f"No data for {symbol}")
        raise typer.Exit(1)

    df = TechnicalAnalysis(df).compute_all()

    # Apply strategy
    if strategy == "momentum":
        from strategies.momentum import MomentumStrategy
        df = MomentumStrategy().generate_signals(df)
    elif strategy == "mean_reversion":
        from strategies.momentum import MeanReversionStrategy
        df = MeanReversionStrategy().generate_signals(df)
    elif strategy == "breakout":
        from strategies.momentum import BreakoutStrategy
        df = BreakoutStrategy().generate_signals(df)
    elif strategy == "trend":
        from strategies.momentum import TrendFollowingStrategy
        df = TrendFollowingStrategy().generate_signals(df)
    elif strategy == "ml":
        from strategies.ml_strategy import MLStrategy
        ml = MLStrategy()
        metrics = ml.train(df)
        logger.info(f"ML AUC: {metrics['auc']}")
        df = ml.predict(df)
        df["Position"] = df["ML_Signal"].map({"Buy": 1}).fillna(0).astype(int)
    else:
        from strategies.momentum import CompositeStrategy
        df = CompositeStrategy().generate_signals(df)

    result = Backtester(df, signal_col="Position").run()
    summary = result.summary()

    console.rule(f"[bold cyan]{symbol} — Backtest: {strategy.title()}[/bold cyan]")
    table = Table(show_header=True)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    for k, v in summary.items():
        color = "green" if "Return" in k and "%" in str(v) and "-" not in str(v) else "white"
        table.add_row(k, f"[{color}]{v}[/{color}]")
    console.print(table)

    # Trade log (last 10)
    tlog = result.trade_log()
    if not tlog.empty:
        console.print(f"\n[dim]Last 10 trades:[/dim]")
        console.print(tlog.tail(10).to_string(index=False))

    if chart or save:
        from visualization.charts import equity_curve
        save_path = REPORTS_DIR / f"{symbol}_backtest_{strategy}.html" if save else None
        equity_curve(result, show=chart, save_path=save_path)


# ── optimize ──────────────────────────────────────────────────────────────────

@app.command()
def optimize(
    symbols: list[str] = typer.Option(None, "--symbols", "-s", help="Symbols to optimize"),
    period: str = typer.Option("2y"),
    method: str = typer.Option("all", help="max_sharpe|min_variance|risk_parity|all"),
    chart: bool = typer.Option(True),
):
    """Optimize a portfolio using MPT."""
    from data.fetcher import DataFetcher
    from portfolio.optimizer import PortfolioOptimizer
    from portfolio.risk import RiskManager

    symbols = symbols or WATCHLIST[:10]
    console.print(f"Optimizing portfolio: {symbols}")

    fetcher = DataFetcher()
    all_data = fetcher.get_multiple(symbols, period=period)

    # Build returns DataFrame
    returns_frames = {}
    for sym, df in all_data.items():
        if not df.empty:
            returns_frames[sym] = df["Close"].pct_change().dropna()

    if len(returns_frames) < 2:
        console.print("[red]Need at least 2 symbols with data.[/red]")
        raise typer.Exit(1)

    returns_df = pd.DataFrame(returns_frames).dropna()
    opt = PortfolioOptimizer(returns_df)
    rm = RiskManager(returns_df)

    portfolios = {}
    if method in ("max_sharpe", "all"):
        portfolios["Max Sharpe"] = opt.max_sharpe()
    if method in ("min_variance", "all"):
        portfolios["Min Variance"] = opt.min_variance()
    if method in ("risk_parity", "all"):
        portfolios["Risk Parity"] = opt.risk_parity()
    if method == "all":
        portfolios["Equal Weight"] = opt.equal_weight()

    console.rule("[bold cyan]Portfolio Optimization Results[/bold cyan]")
    for name, weights in portfolios.items():
        console.print(f"\n[bold]{name}[/bold]")
        summary = opt.summary(weights)
        for k, v in summary.items():
            console.print(f"  {k}: [cyan]{v}[/cyan]")
        console.print("  Top allocations:")
        top = weights.sort_values(ascending=False).head(5)
        for sym, w in top.items():
            console.print(f"    {sym}: {w:.1%}")

        # Risk metrics
        w_arr = weights.values
        risk = rm.risk_report(w_arr)
        console.print(f"  VaR 95% (1-day): [red]${risk['VaR 95% (1-day, $)']:,}[/red]")
        console.print(f"  Max Drawdown: [red]{risk['max_drawdown_pct']}[/red]")

    if chart and method == "all":
        frontier = opt.efficient_frontier()
        from visualization.charts import efficient_frontier_plot
        import pandas as pd
        efficient_frontier_plot(frontier, portfolios, show=True)


# ── scan ──────────────────────────────────────────────────────────────────────

@app.command()
def scan(
    period: str = typer.Option("6mo"),
    min_score: float = typer.Option(1.0, help="Minimum Signal_Score to show"),
    top_n: int = typer.Option(10, help="Show top N signals"),
):
    """Scan the full watchlist for high-conviction signals."""
    import pandas as pd
    from data.fetcher import DataFetcher
    from analysis.technical import TechnicalAnalysis

    fetcher = DataFetcher()
    results = []

    with console.status("[bold green]Scanning watchlist..."):
        for sym in WATCHLIST:
            try:
                df = fetcher.get(sym, period=period)
                if df.empty:
                    continue
                df = TechnicalAnalysis(df).compute_all()
                latest = df.iloc[-1]
                results.append({
                    "Symbol": sym,
                    "Close": round(latest["Close"], 2),
                    "Signal": str(latest.get("Signal", "N/A")),
                    "Score": round(float(latest.get("Signal_Score", 0)), 2),
                    "RSI": round(float(latest.get("RSI", 50)), 1),
                    "MACD": "Bull" if latest.get("MACD", 0) > latest.get("MACD_Signal", 0) else "Bear",
                    "Trend": "Strong" if latest.get("ADX", 0) > 25 else "Weak",
                    "Return_5d": f"{latest.get('Return_5d', 0):.1%}",
                })
            except Exception as e:
                logger.debug(f"Skip {sym}: {e}")

    if not results:
        console.print("[red]No data retrieved.[/red]")
        return

    scan_df = pd.DataFrame(results)
    buys = scan_df[scan_df["Score"] >= min_score].sort_values("Score", ascending=False).head(top_n)
    sells = scan_df[scan_df["Score"] <= -min_score].sort_values("Score").head(top_n)

    console.rule("[bold green]BUY Signals[/bold green]")
    if not buys.empty:
        _print_scan_table(buys, "green")
    else:
        console.print("[dim]No buy signals above threshold.[/dim]")

    console.rule("[bold red]SELL Signals[/bold red]")
    if not sells.empty:
        _print_scan_table(sells, "red")
    else:
        console.print("[dim]No sell signals above threshold.[/dim]")

    # Market breadth chart
    from data.fetcher import DataFetcher as _F
    from analysis.technical import TechnicalAnalysis as _TA
    multi_dfs = {}
    for sym in WATCHLIST[:12]:
        try:
            d = fetcher.get(sym, period="3mo")
            if not d.empty:
                multi_dfs[sym] = TechnicalAnalysis(d).compute_all()
        except Exception:
            pass
    if multi_dfs:
        from visualization.charts import market_breadth
        market_breadth(multi_dfs, show=True)


def _print_scan_table(df, color):
    table = Table(show_header=True)
    for col in df.columns:
        table.add_column(col)
    for _, row in df.iterrows():
        table.add_row(*[f"[{color}]{str(v)}[/{color}]" if col == "Signal" else str(v)
                        for col, v in row.items()])
    console.print(table)


# ── train ─────────────────────────────────────────────────────────────────────

@app.command()
def train(
    symbol: str = typer.Argument(...),
    period: str = typer.Option("5y"),
    save_model: bool = typer.Option(True),
):
    """Train the ML strategy model on historical data."""
    from data.fetcher import DataFetcher
    from analysis.technical import TechnicalAnalysis
    from strategies.ml_strategy import MLStrategy

    fetcher = DataFetcher()
    df = fetcher.get(symbol, period=period)
    if df.empty:
        logger.error(f"No data for {symbol}")
        raise typer.Exit(1)

    df = TechnicalAnalysis(df).compute_all()
    ml = MLStrategy()

    with console.status(f"Training ML model on {symbol} ({period}) ..."):
        metrics = ml.train(df)

    console.print(f"\n[bold cyan]Training Complete — {symbol}[/bold cyan]")
    console.print(f"  AUC: [green]{metrics['auc']}[/green]")
    console.print(f"  Train samples: {metrics['n_train']}")
    console.print(f"  Test samples:  {metrics['n_test']}")
    console.print(f"\n[bold]Classification Report:[/bold]\n{metrics['classification_report']}")

    imp = ml.get_feature_importance()
    console.print("\n[bold]Top 10 Features:[/bold]")
    for feat, score in imp.head(10).items():
        bar = "█" * int(score * 100)
        console.print(f"  {feat:<30} {score:.4f}  {bar}")

    if save_model:
        path = ml.save()
        console.print(f"\n[green]Model saved:[/green] {path}")


# ── report ────────────────────────────────────────────────────────────────────

@app.command()
def report(
    symbol: str = typer.Argument(...),
    period: str = typer.Option("1y"),
    open_browser: bool = typer.Option(True),
):
    """Generate a full HTML report for a symbol."""
    from data.fetcher import DataFetcher
    from analysis.technical import TechnicalAnalysis
    from analysis.patterns import PatternRecognizer
    from visualization.charts import candlestick_with_indicators, pattern_overlay

    fetcher = DataFetcher()
    df = fetcher.get(symbol, period=period)
    if df.empty:
        logger.error(f"No data for {symbol}")
        raise typer.Exit(1)

    df = TechnicalAnalysis(df).compute_all()
    pats = PatternRecognizer(df).detect_all()

    out = REPORTS_DIR / f"{symbol}_report.html"
    fig = pattern_overlay(df, pats, save_path=out, show=False)

    console.print(f"[green]Report saved:[/green] {out}")
    if open_browser:
        import webbrowser
        webbrowser.open(str(out))


# ── entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pandas as pd  # ensure pandas available in scan command
    app()
