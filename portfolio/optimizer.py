"""
Portfolio Optimizer
====================
Implements Modern Portfolio Theory (MPT) plus several practical extensions:

  - Minimum Variance portfolio
  - Maximum Sharpe Ratio portfolio (Tangency portfolio)
  - Risk Parity (equal risk contribution)
  - Maximum Diversification
  - Black-Litterman blending (market + views)
  - Efficient Frontier generation

Usage:
    from portfolio.optimizer import PortfolioOptimizer
    opt = PortfolioOptimizer(returns_df)
    weights = opt.max_sharpe()
    frontier = opt.efficient_frontier()
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from loguru import logger
from scipy.optimize import minimize

from config.settings import PORTFOLIO_CONFIG


class PortfolioOptimizer:
    """Mean-variance and risk-based portfolio optimizer."""

    def __init__(
        self,
        returns: pd.DataFrame,
        config: dict = PORTFOLIO_CONFIG,
    ):
        """
        Args:
            returns: DataFrame of daily log/simple returns.
                     Columns = assets, rows = dates.
        """
        self.returns = returns.dropna()
        self.cfg = config
        self.n = len(returns.columns)
        self.assets = list(returns.columns)
        self.mu = self._annualised_returns()
        self.cov = self._annualised_covariance()
        self.rf = config["risk_free_rate"]

    # ── public API ────────────────────────────────────────────────────────────

    def min_variance(self) -> pd.Series:
        """Global minimum-variance portfolio."""
        weights = self._optimise(objective="min_variance")
        return self._to_series(weights, "Min Variance")

    def max_sharpe(self) -> pd.Series:
        """Maximum Sharpe Ratio (tangency) portfolio."""
        weights = self._optimise(objective="max_sharpe")
        return self._to_series(weights, "Max Sharpe")

    def risk_parity(self) -> pd.Series:
        """Equal Risk Contribution portfolio."""
        weights = self._risk_parity_weights()
        return self._to_series(weights, "Risk Parity")

    def max_diversification(self) -> pd.Series:
        """Maximum diversification ratio."""
        weights = self._optimise(objective="max_diversification")
        return self._to_series(weights, "Max Diversification")

    def equal_weight(self) -> pd.Series:
        """1/N benchmark."""
        w = np.ones(self.n) / self.n
        return self._to_series(w, "Equal Weight")

    def efficient_frontier(self, n_points: int = 50) -> pd.DataFrame:
        """Generate the efficient frontier curve.

        Returns a DataFrame with columns:
            Return, Volatility, Sharpe, *asset_weights
        """
        target_returns = np.linspace(self.mu.min(), self.mu.max(), n_points)
        frontier_rows = []
        for target in target_returns:
            w = self._optimise(objective="min_variance", target_return=target)
            if w is None:
                continue
            ret, vol, sharpe = self._portfolio_metrics(w)
            row = {"Return": ret, "Volatility": vol, "Sharpe": sharpe}
            row.update(dict(zip(self.assets, w)))
            frontier_rows.append(row)
        df = pd.DataFrame(frontier_rows)
        logger.info(f"Generated efficient frontier with {len(df)} points")
        return df

    def summary(self, weights: pd.Series) -> dict:
        """Return key metrics for a given weight vector."""
        w = weights.values
        ret, vol, sharpe = self._portfolio_metrics(w)
        max_dd = self._max_drawdown(w)
        return {
            "Expected Return (annual)": f"{ret:.2%}",
            "Volatility (annual)": f"{vol:.2%}",
            "Sharpe Ratio": f"{sharpe:.3f}",
            "Max Drawdown": f"{max_dd:.2%}",
            "Diversification Ratio": f"{self._diversification_ratio(w):.3f}",
        }

    # ── Black-Litterman ───────────────────────────────────────────────────────

    def black_litterman(
        self,
        views: dict[str, float],  # {asset: expected_return_view}
        view_confidence: float = 0.5,
        market_cap_weights: Optional[np.ndarray] = None,
    ) -> pd.Series:
        """Blend market equilibrium with investor views.

        Args:
            views:            {ticker: annualised expected return}
            view_confidence:  0 = ignore views, 1 = full confidence
            market_cap_weights: if None, use equal weight as market proxy
        """
        tau = 0.05
        w_mkt = market_cap_weights if market_cap_weights is not None else np.ones(self.n) / self.n
        pi = tau * self.cov @ w_mkt  # implied equilibrium excess returns

        # Build P (pick matrix) and Q (views vector)
        view_assets = [a for a in views if a in self.assets]
        if not view_assets:
            logger.warning("No valid view assets found; returning Max Sharpe.")
            return self.max_sharpe()

        k = len(view_assets)
        P = np.zeros((k, self.n))
        Q = np.zeros(k)
        for i, asset in enumerate(view_assets):
            j = self.assets.index(asset)
            P[i, j] = 1
            Q[i] = views[asset]

        omega = (1 / view_confidence - 1) * P @ (tau * self.cov) @ P.T
        cov_pi = tau * self.cov
        bl_mean = np.linalg.inv(
            np.linalg.inv(cov_pi) + P.T @ np.linalg.inv(omega) @ P
        ) @ (np.linalg.inv(cov_pi) @ pi + P.T @ np.linalg.inv(omega) @ Q)
        bl_cov = np.linalg.inv(
            np.linalg.inv(cov_pi) + P.T @ np.linalg.inv(omega) @ P
        )

        # Re-optimise on BL estimates
        bl_mu = bl_mean + self.mu  # add back base returns
        old_mu = self.mu.copy()
        self.mu = pd.Series(bl_mu, index=self.assets)
        weights = self._optimise("max_sharpe")
        self.mu = old_mu
        return self._to_series(weights, "Black-Litterman")

    # ── internals ─────────────────────────────────────────────────────────────

    def _annualised_returns(self) -> pd.Series:
        return self.returns.mean() * 252

    def _annualised_covariance(self) -> np.ndarray:
        return self.returns.cov().values * 252

    def _portfolio_metrics(self, w: np.ndarray) -> tuple[float, float, float]:
        ret = float(self.mu.values @ w)
        vol = float(np.sqrt(w @ self.cov @ w))
        sharpe = (ret - self.rf) / (vol + 1e-10)
        return ret, vol, sharpe

    def _diversification_ratio(self, w: np.ndarray) -> float:
        asset_vols = np.sqrt(np.diag(self.cov))
        weighted_avg_vol = w @ asset_vols
        port_vol = np.sqrt(w @ self.cov @ w)
        return weighted_avg_vol / (port_vol + 1e-10)

    def _max_drawdown(self, w: np.ndarray) -> float:
        port_returns = self.returns.values @ w
        cum = np.cumprod(1 + port_returns)
        running_max = np.maximum.accumulate(cum)
        dd = (cum - running_max) / (running_max + 1e-10)
        return float(dd.min())

    def _constraints(self, target_return: Optional[float] = None) -> list[dict]:
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        if target_return is not None:
            constraints.append({
                "type": "eq",
                "fun": lambda w: self.mu.values @ w - target_return,
            })
        return constraints

    def _bounds(self) -> list[tuple]:
        lo = self.cfg["min_position_pct"]
        hi = self.cfg["max_position_pct"]
        return [(lo, hi)] * self.n

    def _optimise(
        self,
        objective: Literal["min_variance", "max_sharpe", "max_diversification"],
        target_return: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        w0 = np.ones(self.n) / self.n

        if objective == "min_variance":
            fun = lambda w: w @ self.cov @ w
        elif objective == "max_sharpe":
            fun = lambda w: -self._portfolio_metrics(w)[2]
        else:  # max_diversification
            fun = lambda w: -self._diversification_ratio(w)

        result = minimize(
            fun,
            w0,
            method="SLSQP",
            bounds=self._bounds(),
            constraints=self._constraints(target_return),
            options={"maxiter": 500, "ftol": 1e-9},
        )
        if not result.success:
            return None
        return result.x

    def _risk_parity_weights(self) -> np.ndarray:
        def risk_parity_obj(w):
            w = np.abs(w)
            sigma = np.sqrt(w @ self.cov @ w)
            mrc = self.cov @ w / (sigma + 1e-10)
            rc = w * mrc
            target = sigma / self.n
            return np.sum((rc - target) ** 2)

        result = minimize(
            risk_parity_obj,
            np.ones(self.n) / self.n,
            method="SLSQP",
            bounds=self._bounds(),
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
            options={"maxiter": 1000},
        )
        w = np.abs(result.x)
        return w / w.sum()

    def _to_series(self, w: np.ndarray, name: str) -> pd.Series:
        s = pd.Series(w, index=self.assets, name=name)
        ret, vol, sharpe = self._portfolio_metrics(w)
        logger.info(f"{name}: Return={ret:.2%} Vol={vol:.2%} Sharpe={sharpe:.2f}")
        return s
