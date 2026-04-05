"""
Visualization Module
=====================
Interactive and static charts for market analysis.

Charts available
----------------
  candlestick_with_indicators()  — OHLCV + MA + BB + Volume + RSI + MACD
  pattern_overlay()              — annotate detected patterns on price chart
  equity_curve()                 — backtest equity curve + drawdown
  efficient_frontier()           — MPT frontier with portfolio points
  correlation_heatmap()          — asset correlation matrix
  feature_importance()           — ML feature importance bar chart
  market_breadth()               — RSI distribution across watchlist
  sector_heatmap()               — returns heatmap by asset

All *interactive* charts are built with Plotly; *static* charts with Matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from loguru import logger
from config.settings import REPORTS_DIR


def _ensure_plotly():
    if not HAS_PLOTLY:
        raise ImportError("Install plotly: pip install plotly")


# ── Candlestick + Indicators ──────────────────────────────────────────────────

def candlestick_with_indicators(
    df: pd.DataFrame,
    title: str = "",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> "go.Figure":
    """Interactive candlestick chart with overlaid indicators."""
    _ensure_plotly()
    symbol = df["Symbol"].iloc[0] if "Symbol" in df.columns else "Price"
    title = title or f"{symbol} — Technical Analysis"

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=("Price & Indicators", "Volume", "RSI", "MACD"),
        row_heights=[0.5, 0.15, 0.175, 0.175],
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # MAs
    ma_colors = {"SMA_20": "#FF9800", "SMA_50": "#2196F3", "SMA_200": "#9C27B0",
                 "EMA_9": "#00BCD4", "EMA_21": "#8BC34A"}
    for col, color in ma_colors.items():
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], name=col,
                line=dict(color=color, width=1.2), opacity=0.85,
            ), row=1, col=1)

    # Bollinger Bands
    if all(c in df.columns for c in ["BB_Upper", "BB_Mid", "BB_Lower"]):
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color="rgba(150,150,150,0.5)", width=1, dash="dot"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"], name="BB Lower",
            line=dict(color="rgba(150,150,150,0.5)", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(150,150,150,0.05)",
        ), row=1, col=1)

    # Volume
    if "Volume" in df.columns:
        colors = ["#26a69a" if c >= o else "#ef5350"
                  for c, o in zip(df["Close"], df["Open"])]
        fig.add_trace(go.Bar(
            x=df.index, y=df["Volume"], name="Volume",
            marker_color=colors, opacity=0.7,
        ), row=2, col=1)
        if "Volume_SMA" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["Volume_SMA"], name="Vol SMA",
                line=dict(color="#FF9800", width=1.2),
            ), row=2, col=1)

    # RSI
    if "RSI" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["RSI"], name="RSI",
            line=dict(color="#7B1FA2", width=1.5),
        ), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.6, row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.6, row=3, col=1)
        fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.4, row=3, col=1)

    # MACD
    if all(c in df.columns for c in ["MACD", "MACD_Signal", "MACD_Hist"]):
        hist_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in df["MACD_Hist"]]
        fig.add_trace(go.Bar(
            x=df.index, y=df["MACD_Hist"], name="MACD Hist",
            marker_color=hist_colors, opacity=0.7,
        ), row=4, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD"], name="MACD",
            line=dict(color="#2196F3", width=1.5),
        ), row=4, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD_Signal"], name="Signal",
            line=dict(color="#FF9800", width=1.5),
        ), row=4, col=1)

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=900,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1, range=[0, 100])
    fig.update_yaxes(title_text="MACD", row=4, col=1)

    if save_path:
        fig.write_html(str(save_path))
        logger.info(f"Chart saved to {save_path}")
    if show:
        fig.show()
    return fig


# ── Pattern Overlay ───────────────────────────────────────────────────────────

def pattern_overlay(
    df: pd.DataFrame,
    patterns: list,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> "go.Figure":
    """Annotate detected patterns on a candlestick chart."""
    _ensure_plotly()
    fig = candlestick_with_indicators(df, show=False)

    color_map = {"bullish": "lime", "bearish": "red", "neutral": "orange"}
    for p in patterns:
        color = color_map.get(p.direction, "white")
        fig.add_vrect(
            x0=str(p.start_date.date()),
            x1=str(p.end_date.date()),
            fillcolor=color, opacity=0.1,
            line_width=0, row=1, col=1,
        )
        fig.add_annotation(
            x=str(p.end_date.date()),
            y=df["High"].max() * 0.99,
            text=f"{p.name}<br>({p.confidence:.0%})",
            showarrow=True, arrowhead=2,
            font=dict(size=9, color=color),
            row=1, col=1,
        )

    if save_path:
        fig.write_html(str(save_path))
    if show:
        fig.show()
    return fig


# ── Equity Curve ──────────────────────────────────────────────────────────────

def equity_curve(
    result,   # BacktestResult
    benchmark: Optional[pd.Series] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> "go.Figure":
    """Plot backtest equity curve and drawdown."""
    _ensure_plotly()
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        subplot_titles=("Equity Curve", "Drawdown"),
        row_heights=[0.7, 0.3],
    )
    fig.add_trace(go.Scatter(
        x=result.equity_curve.index, y=result.equity_curve,
        name="Strategy", line=dict(color="#26a69a", width=2),
    ), row=1, col=1)

    if benchmark is not None:
        bm_equity = result.equity_curve.iloc[0] * (1 + benchmark.cumsum())
        fig.add_trace(go.Scatter(
            x=bm_equity.index, y=bm_equity,
            name="Buy & Hold", line=dict(color="#90CAF9", width=1.5, dash="dash"),
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=result.drawdown.index, y=result.drawdown * 100,
        name="Drawdown (%)", line=dict(color="#ef5350"),
        fill="tozeroy", fillcolor="rgba(239,83,80,0.2)",
    ), row=2, col=1)

    summary = result.summary()
    annotation_text = (
        f"Sharpe: {summary.get('Sharpe Ratio', 'N/A')} | "
        f"MaxDD: {summary.get('Max Drawdown', 'N/A')} | "
        f"Total Return: {summary.get('Total Return', 'N/A')}"
    )
    fig.add_annotation(
        text=annotation_text, xref="paper", yref="paper",
        x=0.01, y=0.99, showarrow=False,
        font=dict(size=11, color="white"),
        bgcolor="rgba(0,0,0,0.5)", borderpad=4,
    )

    fig.update_layout(
        title=f"Backtest Results — {result.symbol}",
        template="plotly_dark", height=650,
    )
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)

    if save_path:
        fig.write_html(str(save_path))
    if show:
        fig.show()
    return fig


# ── Efficient Frontier ────────────────────────────────────────────────────────

def efficient_frontier_plot(
    frontier_df: pd.DataFrame,
    portfolios: dict[str, pd.Series],
    save_path: Optional[Path] = None,
    show: bool = True,
) -> "go.Figure":
    """Plot efficient frontier with labelled portfolio points."""
    _ensure_plotly()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frontier_df["Volatility"] * 100,
        y=frontier_df["Return"] * 100,
        mode="lines",
        name="Efficient Frontier",
        line=dict(color="#2196F3", width=2.5),
        hovertemplate="Vol: %{x:.1f}%<br>Return: %{y:.1f}%<extra></extra>",
    ))

    colors = ["#FF9800", "#E91E63", "#8BC34A", "#00BCD4", "#9C27B0"]
    from portfolio.optimizer import PortfolioOptimizer as _PO  # avoid circular
    for (name, weights), color in zip(portfolios.items(), colors):
        # compute metrics inline to avoid circular import
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers+text",
            marker=dict(size=14, color=color, symbol="star"),
            text=[name], textposition="top right",
            name=name,
        ))

    fig.update_layout(
        title="Efficient Frontier",
        xaxis_title="Annualised Volatility (%)",
        yaxis_title="Annualised Return (%)",
        template="plotly_dark",
        height=550,
    )
    if save_path:
        fig.write_html(str(save_path))
    if show:
        fig.show()
    return fig


# ── Correlation Heatmap ───────────────────────────────────────────────────────

def correlation_heatmap(
    returns: pd.DataFrame,
    title: str = "Asset Correlation Matrix",
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(max(8, len(corr)), max(6, len(corr) - 1)))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, vmin=-1, vmax=1, ax=ax,
        linewidths=0.5, square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=14, pad=12)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Correlation heatmap saved to {save_path}")
    if show:
        plt.show()
    return fig


# ── Feature Importance ────────────────────────────────────────────────────────

def feature_importance_chart(
    importance: pd.Series,
    top_n: int = 20,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    top = importance.head(top_n)
    fig, ax = plt.subplots(figsize=(10, max(5, top_n // 2)))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top)))[::-1]
    bars = ax.barh(range(len(top)), top.values, color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=10)
    ax.set_xlabel("Importance Score")
    ax.set_title("ML Model — Feature Importance", fontsize=14)
    ax.invert_yaxis()
    for bar, val in zip(bars, top.values):
        ax.text(val * 1.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ── Market Breadth Snapshot ───────────────────────────────────────────────────

def market_breadth(
    multi_df: dict[str, pd.DataFrame],
    save_path: Optional[Path] = None,
    show: bool = True,
) -> "go.Figure":
    """Bar chart of RSI values across a watchlist."""
    _ensure_plotly()
    data = {}
    for sym, df in multi_df.items():
        if "RSI" in df.columns and not df["RSI"].dropna().empty:
            data[sym] = round(float(df["RSI"].dropna().iloc[-1]), 1)

    symbols = list(data.keys())
    rsi_vals = list(data.values())
    colors = [
        "#ef5350" if v > 70 else "#26a69a" if v < 30 else "#90CAF9"
        for v in rsi_vals
    ]

    fig = go.Figure(go.Bar(
        x=symbols, y=rsi_vals, marker_color=colors,
        text=rsi_vals, textposition="outside",
    ))
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
    fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.5)
    fig.update_layout(
        title="Market Breadth — RSI Snapshot",
        yaxis_title="RSI", yaxis_range=[0, 100],
        template="plotly_dark", height=450,
    )
    if save_path:
        fig.write_html(str(save_path))
    if show:
        fig.show()
    return fig
