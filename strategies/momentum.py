"""
Momentum & Mean-Reversion Strategies
======================================
Rule-based strategies that work directly on the enriched DataFrame
produced by TechnicalAnalysis.compute_all().

Each strategy's .generate_signals(df) method returns the same df with
a "Position" column: +1 (long), -1 (short), 0 (flat).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


class MomentumStrategy:
    """Trend-following strategy using MACD + RSI + ADX confluence."""

    def __init__(
        self,
        rsi_low: float = 40,
        rsi_high: float = 60,
        adx_threshold: float = 20,
    ):
        self.rsi_low = rsi_low
        self.rsi_high = rsi_high
        self.adx_threshold = adx_threshold

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        buy = (
            (df["MACD"] > df["MACD_Signal"]) &
            (df["RSI"] > self.rsi_low) & (df["RSI"] < 70) &
            (df["ADX"] > self.adx_threshold) &
            (df["DI_Plus"] > df["DI_Minus"]) &
            (df["Golden_Cross"] == 1)
        )
        sell = (
            (df["MACD"] < df["MACD_Signal"]) &
            (df["RSI"] < self.rsi_high) & (df["RSI"] > 30) &
            (df["ADX"] > self.adx_threshold) &
            (df["DI_Plus"] < df["DI_Minus"])
        )
        df["Position"] = np.where(buy, 1, np.where(sell, -1, 0))
        df["Strategy"] = "Momentum"
        logger.debug(f"Momentum signals: {buy.sum()} buys, {sell.sum()} sells")
        return df


class MeanReversionStrategy:
    """Mean-reversion using Bollinger Bands + RSI."""

    def __init__(self, rsi_low: float = 30, rsi_high: float = 70):
        self.rsi_low = rsi_low
        self.rsi_high = rsi_high

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        buy = (
            (df["Close"] < df["BB_Lower"]) &
            (df["RSI"] < self.rsi_low) &
            (df["Volume_Ratio"] > 1.2)
        )
        sell = (
            (df["Close"] > df["BB_Upper"]) &
            (df["RSI"] > self.rsi_high) &
            (df["Volume_Ratio"] > 1.2)
        )
        df["Position"] = np.where(buy, 1, np.where(sell, -1, 0))
        df["Strategy"] = "Mean Reversion"
        return df


class BreakoutStrategy:
    """Breakout strategy: buy on high-volume close above resistance."""

    def __init__(self, volume_threshold: float = 1.5, lookback: int = 20):
        self.vol_thresh = volume_threshold
        self.lookback = lookback

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        res = df["Close"].rolling(self.lookback).max().shift(1)
        sup = df["Close"].rolling(self.lookback).min().shift(1)
        buy = (
            (df["Close"] > res) &
            (df["Volume_Ratio"] > self.vol_thresh)
        )
        sell = (
            (df["Close"] < sup) &
            (df["Volume_Ratio"] > self.vol_thresh)
        )
        df["Position"] = np.where(buy, 1, np.where(sell, -1, 0))
        df["Strategy"] = "Breakout"
        return df


class TrendFollowingStrategy:
    """Dual moving-average crossover with ATR-based position sizing."""

    def __init__(self, fast: int = 20, slow: int = 50):
        self.fast = fast
        self.slow = slow

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        fast_col = f"SMA_{self.fast}"
        slow_col = f"SMA_{self.slow}"
        if fast_col not in df.columns:
            df[fast_col] = df["Close"].rolling(self.fast).mean()
        if slow_col not in df.columns:
            df[slow_col] = df["Close"].rolling(self.slow).mean()

        df["Position"] = np.where(df[fast_col] > df[slow_col], 1, -1)
        df["Strategy"] = "Trend Following"
        return df


class CompositeStrategy:
    """Combines multiple strategies via majority voting."""

    def __init__(self):
        self.strategies = [
            MomentumStrategy(),
            MeanReversionStrategy(),
            BreakoutStrategy(),
        ]

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        votes = pd.DataFrame(index=df.index)
        for s in self.strategies:
            out = s.generate_signals(df)
            votes[s.__class__.__name__] = out["Position"]

        total = votes.sum(axis=1)
        df = df.copy()
        df["Position"] = np.sign(total).astype(int)
        df["Signal_Votes"] = total
        df["Strategy"] = "Composite"
        return df
