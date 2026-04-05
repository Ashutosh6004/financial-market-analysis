"""
Backtesting Engine
===================
Event-driven backtester with realistic trade simulation:
  - Per-trade commission + slippage
  - ATR-based stop losses and take profits
  - Position sizing integration
  - Full trade log and equity curve
  - Performance metrics (Sharpe, Sortino, Calmar, Win rate, etc.)

Usage:
    from backtesting.engine import Backtester, BacktestResult
    result = Backtester(df, strategy_fn).run()
    result.summary()
    result.plot()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import BACKTEST_CONFIG


@dataclass
class Trade:
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    direction: int          # +1 long, -1 short
    shares: float
    stop_loss: float
    take_profit: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    pnl: float = 0.0
    return_pct: float = 0.0

    @property
    def is_open(self) -> bool:
        return self.exit_date is None

    def close(self, date: pd.Timestamp, price: float, reason: str, commission: float):
        self.exit_date = date
        self.exit_price = price
        self.exit_reason = reason
        gross = (price - self.entry_price) * self.direction * self.shares
        cost = (self.entry_price + price) * self.shares * commission
        self.pnl = gross - cost
        self.return_pct = (price / self.entry_price - 1) * self.direction


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.Series
    drawdown: pd.Series
    config: dict
    symbol: str = ""

    def summary(self) -> dict:
        if not self.trades:
            return {"error": "No trades executed"}

        closed = [t for t in self.trades if not t.is_open]
        if not closed:
            return {"error": "No closed trades"}

        pnls = np.array([t.pnl for t in closed])
        rets = np.array([t.return_pct for t in closed])
        winners = pnls[pnls > 0]
        losers = pnls[pnls <= 0]

        equity = self.equity_curve
        daily_ret = equity.pct_change().dropna()
        ann_ret = daily_ret.mean() * 252
        ann_vol = daily_ret.std() * np.sqrt(252)
        sharpe = (ann_ret - 0.045) / (ann_vol + 1e-10)
        sortino_downside = daily_ret[daily_ret < 0].std() * np.sqrt(252)
        sortino = (ann_ret - 0.045) / (sortino_downside + 1e-10)
        max_dd = self.drawdown.min()
        calmar = ann_ret / (-max_dd + 1e-10)

        return {
            "Symbol": self.symbol,
            "Total Trades": len(closed),
            "Win Rate": f"{len(winners)/len(closed):.1%}",
            "Total PnL ($)": round(float(pnls.sum()), 2),
            "Avg Trade PnL ($)": round(float(pnls.mean()), 2),
            "Best Trade ($)": round(float(pnls.max()), 2),
            "Worst Trade ($)": round(float(pnls.min()), 2),
            "Avg Win ($)": round(float(winners.mean()), 2) if len(winners) else 0,
            "Avg Loss ($)": round(float(losers.mean()), 2) if len(losers) else 0,
            "Profit Factor": round(float(winners.sum() / (-losers.sum() + 1e-10)), 3),
            "Annual Return": f"{ann_ret:.2%}",
            "Annual Volatility": f"{ann_vol:.2%}",
            "Sharpe Ratio": round(sharpe, 3),
            "Sortino Ratio": round(sortino, 3),
            "Max Drawdown": f"{max_dd:.2%}",
            "Calmar Ratio": round(calmar, 3),
            "Final Equity ($)": round(float(equity.iloc[-1]), 2),
            "Total Return": f"{(equity.iloc[-1]/equity.iloc[0]-1):.2%}",
        }

    def trade_log(self) -> pd.DataFrame:
        closed = [t for t in self.trades if not t.is_open]
        if not closed:
            return pd.DataFrame()
        rows = []
        for t in closed:
            rows.append({
                "Symbol": t.symbol,
                "Entry Date": t.entry_date,
                "Exit Date": t.exit_date,
                "Direction": "Long" if t.direction == 1 else "Short",
                "Entry Price": t.entry_price,
                "Exit Price": t.exit_price,
                "Shares": t.shares,
                "PnL ($)": round(t.pnl, 2),
                "Return (%)": f"{t.return_pct:.2%}",
                "Exit Reason": t.exit_reason,
            })
        return pd.DataFrame(rows)


class Backtester:
    """Event-driven backtester with ATR stops and take-profits."""

    def __init__(
        self,
        df: pd.DataFrame,
        signal_col: str = "Position",
        config: dict = BACKTEST_CONFIG,
        atr_stop_mult: float = 2.0,
        atr_tp_mult: float = 3.0,
        max_position_pct: float = 0.10,
    ):
        """
        Args:
            df:               OHLCV DataFrame with a 'Position' column (+1/-1/0)
                              and 'ATR' column (from TechnicalAnalysis).
            signal_col:       Column name for signals.
            config:           Backtest config dict.
            atr_stop_mult:    Stop loss = ATR * this multiplier.
            atr_tp_mult:      Take profit = ATR * this multiplier.
            max_position_pct: Max % of capital in a single position.
        """
        self.df = df.reset_index(drop=False).copy()
        if "Date" not in self.df.columns and self.df.index.name == "Date":
            self.df = self.df.reset_index()
        self.signal_col = signal_col
        self.cfg = config
        self.capital = float(config["initial_capital"])
        self.commission = config["commission"]
        self.slippage = config["slippage"]
        self.atr_stop = atr_stop_mult
        self.atr_tp = atr_tp_mult
        self.max_pos_pct = max_position_pct
        self.symbol = str(df["Symbol"].iloc[0]) if "Symbol" in df.columns else "Unknown"

    def run(self) -> BacktestResult:
        df = self.df
        equity = self.capital
        equity_curve = []
        trades: list[Trade] = []
        open_trade: Optional[Trade] = None

        for i, row in df.iterrows():
            date = pd.Timestamp(row["Date"])
            open_p = row["Open"]
            high_p = row["High"]
            low_p = row["Low"]
            close_p = row["Close"]
            atr = row.get("ATR", close_p * 0.02)
            signal = row.get(self.signal_col, 0)

            # Check stops/TP on open trade
            if open_trade is not None and open_trade.is_open:
                sl = open_trade.stop_loss
                tp = open_trade.take_profit
                direction = open_trade.direction

                hit_stop = (direction == 1 and low_p <= sl) or (direction == -1 and high_p >= sl)
                hit_tp = (direction == 1 and high_p >= tp) or (direction == -1 and low_p <= tp)

                if hit_stop:
                    exit_price = sl * (1 + self.slippage * direction)
                    open_trade.close(date, exit_price, "Stop Loss", self.commission)
                    equity += open_trade.pnl
                    open_trade = None
                elif hit_tp:
                    exit_price = tp * (1 - self.slippage * direction)
                    open_trade.close(date, exit_price, "Take Profit", self.commission)
                    equity += open_trade.pnl
                    open_trade = None

            # Close on opposite signal
            if open_trade is not None and open_trade.is_open:
                if (open_trade.direction == 1 and signal == -1) or \
                   (open_trade.direction == -1 and signal == 1):
                    exit_price = open_p * (1 + self.slippage * -open_trade.direction)
                    open_trade.close(date, exit_price, "Signal Reversal", self.commission)
                    equity += open_trade.pnl
                    open_trade = None

            # Open new trade
            if open_trade is None and signal != 0 and not np.isnan(atr):
                position_value = min(equity * self.max_pos_pct, equity * 0.95)
                entry_price = open_p * (1 + self.slippage * signal)
                shares = position_value / (entry_price + 1e-10)

                stop = entry_price - signal * atr * self.atr_stop
                take_profit = entry_price + signal * atr * self.atr_tp

                trade = Trade(
                    symbol=self.symbol,
                    entry_date=date,
                    entry_price=entry_price,
                    direction=int(signal),
                    shares=shares,
                    stop_loss=round(stop, 4),
                    take_profit=round(take_profit, 4),
                )
                trades.append(trade)
                open_trade = trade

            # Mark-to-market equity
            if open_trade is not None and open_trade.is_open:
                unrealised = (close_p - open_trade.entry_price) * open_trade.direction * open_trade.shares
                equity_curve.append(equity + unrealised)
            else:
                equity_curve.append(equity)

        # Close any remaining open trade at last close
        if open_trade is not None and open_trade.is_open:
            last_row = df.iloc[-1]
            open_trade.close(
                pd.Timestamp(last_row["Date"]),
                last_row["Close"],
                "End of Period",
                self.commission,
            )
            equity += open_trade.pnl

        eq_series = pd.Series(equity_curve, index=pd.to_datetime(df["Date"]))
        running_max = eq_series.cummax()
        drawdown = (eq_series - running_max) / (running_max + 1e-10)

        logger.success(
            f"Backtest complete | {self.symbol} | "
            f"{len([t for t in trades if not t.is_open])} trades | "
            f"Final equity: ${equity_curve[-1]:,.0f}"
        )
        return BacktestResult(
            trades=trades,
            equity_curve=eq_series,
            drawdown=drawdown,
            config=self.cfg,
            symbol=self.symbol,
        )
