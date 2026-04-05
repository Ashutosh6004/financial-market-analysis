"""
Risk Management
================
Position sizing, stop-loss, VaR/CVaR, and drawdown analysis.

Usage:
    from portfolio.risk import RiskManager
    rm = RiskManager(df, capital=100_000)
    size = rm.position_size("AAPL")
    report = rm.risk_report()
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import PORTFOLIO_CONFIG


class RiskManager:
    """Compute position sizes and risk metrics for a portfolio."""

    def __init__(
        self,
        returns: pd.DataFrame,
        capital: float = PORTFOLIO_CONFIG["initial_capital"],
        risk_per_trade: float = 0.01,   # 1% of capital per trade
        config: dict = PORTFOLIO_CONFIG,
    ):
        self.returns = returns
        self.capital = capital
        self.risk_per_trade = risk_per_trade
        self.cfg = config

    # ── position sizing ───────────────────────────────────────────────────────

    def position_size_atr(
        self,
        symbol: str,
        current_price: float,
        atr: float,
        atr_multiplier: float = 2.0,
    ) -> dict:
        """Kelly/ATR position sizing: risk = capital * risk_pct / (ATR * multiplier)."""
        stop_distance = atr * atr_multiplier
        dollar_risk = self.capital * self.risk_per_trade
        shares = dollar_risk / (stop_distance + 1e-10)
        position_value = shares * current_price
        pct_of_portfolio = position_value / self.capital

        # Cap at max_position_pct
        max_val = self.capital * self.cfg["max_position_pct"]
        if position_value > max_val:
            shares = max_val / current_price
            position_value = max_val
            pct_of_portfolio = self.cfg["max_position_pct"]

        return {
            "symbol": symbol,
            "shares": int(shares),
            "position_value": round(position_value, 2),
            "pct_of_portfolio": round(pct_of_portfolio, 4),
            "stop_loss": round(current_price - stop_distance, 2),
            "stop_distance_pct": round(stop_distance / current_price, 4),
        }

    def position_size_fixed_pct(
        self, symbol: str, current_price: float, pct: float = 0.05
    ) -> dict:
        """Simple fixed-percentage position sizing."""
        position_value = self.capital * pct
        shares = position_value / current_price
        return {
            "symbol": symbol,
            "shares": int(shares),
            "position_value": round(position_value, 2),
            "pct_of_portfolio": pct,
        }

    # ── value at risk ─────────────────────────────────────────────────────────

    def var(
        self,
        weights: np.ndarray | None = None,
        confidence: float = 0.95,
        horizon_days: int = 1,
        method: str = "historical",
    ) -> float:
        """Calculate portfolio Value at Risk.

        Args:
            weights:    asset weights (equal if None)
            confidence: VaR confidence level
            horizon_days: holding period
            method:     "historical" | "parametric" | "monte_carlo"

        Returns:
            VaR as a positive dollar loss at *confidence* level.
        """
        if weights is None:
            weights = np.ones(self.returns.shape[1]) / self.returns.shape[1]

        port_returns = self.returns.values @ weights

        if method == "historical":
            var_pct = np.percentile(port_returns, (1 - confidence) * 100)
        elif method == "parametric":
            from scipy.stats import norm
            mu = port_returns.mean()
            sigma = port_returns.std()
            var_pct = norm.ppf(1 - confidence, mu, sigma)
        elif method == "monte_carlo":
            mu = port_returns.mean()
            sigma = port_returns.std()
            sims = np.random.normal(mu, sigma, 100_000)
            var_pct = np.percentile(sims, (1 - confidence) * 100)
        else:
            raise ValueError(f"Unknown method: {method}")

        var_dollar = -var_pct * self.capital * np.sqrt(horizon_days)
        return round(var_dollar, 2)

    def cvar(
        self,
        weights: np.ndarray | None = None,
        confidence: float = 0.95,
    ) -> float:
        """Conditional VaR (Expected Shortfall) — average loss beyond VaR."""
        if weights is None:
            weights = np.ones(self.returns.shape[1]) / self.returns.shape[1]

        port_returns = self.returns.values @ weights
        cutoff = np.percentile(port_returns, (1 - confidence) * 100)
        tail = port_returns[port_returns <= cutoff]
        cvar_pct = tail.mean() if len(tail) > 0 else cutoff
        return round(-cvar_pct * self.capital, 2)

    # ── drawdown ──────────────────────────────────────────────────────────────

    def drawdown_analysis(self, weights: np.ndarray | None = None) -> dict:
        """Return max drawdown, drawdown duration, and recovery period."""
        if weights is None:
            weights = np.ones(self.returns.shape[1]) / self.returns.shape[1]

        port_returns = self.returns.values @ weights
        cum = np.cumprod(1 + port_returns)
        running_max = np.maximum.accumulate(cum)
        dd = (cum - running_max) / running_max

        max_dd = dd.min()
        max_dd_idx = dd.argmin()

        # Duration: bars from peak to trough
        peak_idx = running_max[:max_dd_idx].argmax() if max_dd_idx > 0 else 0
        duration = max_dd_idx - peak_idx

        # Recovery: bars from trough to new high
        post_trough = dd[max_dd_idx:]
        recovery = int(np.argmax(post_trough >= 0)) if (post_trough >= 0).any() else -1

        return {
            "max_drawdown": round(float(max_dd), 4),
            "max_drawdown_pct": f"{max_dd:.2%}",
            "drawdown_duration_days": int(duration),
            "recovery_days": recovery if recovery > 0 else "Not recovered",
            "calmar_ratio": round(
                (port_returns.mean() * 252) / (-max_dd + 1e-10), 3
            ),
        }

    # ── comprehensive report ──────────────────────────────────────────────────

    def risk_report(self, weights: np.ndarray | None = None) -> dict:
        """Full risk report for the portfolio."""
        if weights is None:
            weights = np.ones(self.returns.shape[1]) / self.returns.shape[1]

        port_returns = self.returns.values @ weights
        ann_ret = port_returns.mean() * 252
        ann_vol = port_returns.std() * np.sqrt(252)
        sharpe = (ann_ret - self.cfg["risk_free_rate"]) / (ann_vol + 1e-10)
        skew = float(pd.Series(port_returns).skew())
        kurt = float(pd.Series(port_returns).kurtosis())

        dd = self.drawdown_analysis(weights)

        return {
            "Annual Return": f"{ann_ret:.2%}",
            "Annual Volatility": f"{ann_vol:.2%}",
            "Sharpe Ratio": round(sharpe, 3),
            "Skewness": round(skew, 3),
            "Excess Kurtosis": round(kurt, 3),
            "VaR 95% (1-day, $)": self.var(weights, 0.95),
            "CVaR 95% (1-day, $)": self.cvar(weights, 0.95),
            "VaR 99% (1-day, $)": self.var(weights, 0.99),
            **dd,
        }
