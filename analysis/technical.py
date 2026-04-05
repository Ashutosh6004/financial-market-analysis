"""
Technical Indicators Module
============================
Computes a full suite of indicators directly on a price DataFrame.

All functions accept a DataFrame with at minimum columns:
    Open, High, Low, Close, Volume

and return the same DataFrame with new indicator columns appended.

Usage:
    from analysis.technical import TechnicalAnalysis
    df = TechnicalAnalysis(df).compute_all()
"""

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import TA_CONFIG


class TechnicalAnalysis:
    """Adds technical indicators to an OHLCV DataFrame."""

    def __init__(self, df: pd.DataFrame, config: dict = TA_CONFIG):
        self.df = df.copy()
        self.cfg = config

    # ── entry point ───────────────────────────────────────────────────────────

    def compute_all(self) -> pd.DataFrame:
        """Compute every indicator and return the enriched DataFrame."""
        self._moving_averages()
        self._rsi()
        self._macd()
        self._bollinger_bands()
        self._atr()
        self._stochastic()
        self._adx()
        self._volume_indicators()
        self._momentum()
        self._support_resistance()
        self._generate_signals()
        logger.info(f"Computed {len(self.df.columns)} columns for {self.df['Symbol'].iloc[0] if 'Symbol' in self.df else 'unknown'}")
        return self.df

    # ── trend ─────────────────────────────────────────────────────────────────

    def _moving_averages(self):
        close = self.df["Close"]
        for p in self.cfg["sma_periods"]:
            self.df[f"SMA_{p}"] = close.rolling(p).mean()
        for p in self.cfg["ema_periods"]:
            self.df[f"EMA_{p}"] = close.ewm(span=p, adjust=False).mean()

        # Price relative to key MAs
        sma50 = self.df.get("SMA_50", close.rolling(50).mean())
        sma200 = self.df.get("SMA_200", close.rolling(200).mean())
        self.df["Price_vs_SMA50"] = (close - sma50) / sma50
        self.df["Price_vs_SMA200"] = (close - sma200) / sma200
        self.df["Golden_Cross"] = (sma50 > sma200).astype(int)   # 1 = bullish regime

    # ── momentum ──────────────────────────────────────────────────────────────

    def _rsi(self):
        p = self.cfg["rsi_period"]
        delta = self.df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=p - 1, min_periods=p).mean()
        avg_loss = loss.ewm(com=p - 1, min_periods=p).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        self.df["RSI"] = 100 - (100 / (1 + rs))
        self.df["RSI_Overbought"] = (self.df["RSI"] > self.cfg["rsi_overbought"]).astype(int)
        self.df["RSI_Oversold"] = (self.df["RSI"] < self.cfg["rsi_oversold"]).astype(int)

    def _macd(self):
        fast = self.cfg["macd_fast"]
        slow = self.cfg["macd_slow"]
        sig = self.cfg["macd_signal"]
        close = self.df["Close"]
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        self.df["MACD"] = ema_fast - ema_slow
        self.df["MACD_Signal"] = self.df["MACD"].ewm(span=sig, adjust=False).mean()
        self.df["MACD_Hist"] = self.df["MACD"] - self.df["MACD_Signal"]
        self.df["MACD_Crossover"] = np.where(
            (self.df["MACD"] > self.df["MACD_Signal"]) &
            (self.df["MACD"].shift(1) <= self.df["MACD_Signal"].shift(1)), 1,
            np.where(
                (self.df["MACD"] < self.df["MACD_Signal"]) &
                (self.df["MACD"].shift(1) >= self.df["MACD_Signal"].shift(1)), -1, 0
            )
        )

    def _stochastic(self):
        k_period = self.cfg["stoch_k"]
        d_period = self.cfg["stoch_d"]
        low_min = self.df["Low"].rolling(k_period).min()
        high_max = self.df["High"].rolling(k_period).max()
        self.df["Stoch_K"] = 100 * (self.df["Close"] - low_min) / (high_max - low_min + 1e-10)
        self.df["Stoch_D"] = self.df["Stoch_K"].rolling(d_period).mean()

    def _momentum(self):
        for lag in [1, 5, 10, 20, 60]:
            self.df[f"Return_{lag}d"] = self.df["Close"].pct_change(lag)
        self.df["ROC_10"] = (self.df["Close"] / self.df["Close"].shift(10) - 1) * 100
        self.df["Williams_R"] = (
            (self.df["High"].rolling(14).max() - self.df["Close"]) /
            (self.df["High"].rolling(14).max() - self.df["Low"].rolling(14).min() + 1e-10)
        ) * -100

    # ── volatility ────────────────────────────────────────────────────────────

    def _bollinger_bands(self):
        p = self.cfg["bb_period"]
        std = self.cfg["bb_std"]
        mid = self.df["Close"].rolling(p).mean()
        sigma = self.df["Close"].rolling(p).std()
        self.df["BB_Upper"] = mid + std * sigma
        self.df["BB_Mid"] = mid
        self.df["BB_Lower"] = mid - std * sigma
        self.df["BB_Width"] = (self.df["BB_Upper"] - self.df["BB_Lower"]) / mid
        self.df["BB_Pct"] = (self.df["Close"] - self.df["BB_Lower"]) / (
            self.df["BB_Upper"] - self.df["BB_Lower"] + 1e-10
        )
        # Squeeze: BB narrows inside Keltner
        kelt_mid = self.df["Close"].ewm(span=20).mean()
        kelt_range = self.df["ATR"] if "ATR" in self.df else sigma
        self.df["BB_Squeeze"] = (self.df["BB_Width"] < (kelt_range * 2 / mid)).astype(int)

    def _atr(self):
        p = self.cfg["atr_period"]
        h, l, c = self.df["High"], self.df["Low"], self.df["Close"]
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        self.df["ATR"] = tr.ewm(com=p - 1, min_periods=p).mean()
        self.df["ATR_Pct"] = self.df["ATR"] / self.df["Close"]

    # ── trend strength ────────────────────────────────────────────────────────

    def _adx(self):
        p = self.cfg["adx_period"]
        h, l, c = self.df["High"], self.df["Low"], self.df["Close"]
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        up_move = h.diff()
        dn_move = -l.diff()
        plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)

        def wilder(s, n):
            return pd.Series(s).ewm(com=n - 1, min_periods=n).mean()

        atr = wilder(tr, p)
        plus_di = 100 * wilder(plus_dm, p) / (atr + 1e-10)
        minus_di = 100 * wilder(minus_dm, p) / (atr + 1e-10)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        self.df["ADX"] = wilder(dx, p).values
        self.df["DI_Plus"] = plus_di.values
        self.df["DI_Minus"] = minus_di.values
        self.df["Strong_Trend"] = (self.df["ADX"] > 25).astype(int)

    # ── volume ────────────────────────────────────────────────────────────────

    def _volume_indicators(self):
        vol = self.df["Volume"]
        close = self.df["Close"]
        sma_vol = self.cfg["volume_sma"]

        self.df["Volume_SMA"] = vol.rolling(sma_vol).mean()
        self.df["Volume_Ratio"] = vol / (self.df["Volume_SMA"] + 1e-10)
        self.df["High_Volume"] = (self.df["Volume_Ratio"] > 1.5).astype(int)

        # On-Balance Volume
        direction = np.where(close > close.shift(1), 1, np.where(close < close.shift(1), -1, 0))
        self.df["OBV"] = (direction * vol).cumsum()

        # VWAP (rolling 20-day)
        tp = (self.df["High"] + self.df["Low"] + close) / 3
        self.df["VWAP"] = (tp * vol).rolling(20).sum() / vol.rolling(20).sum()

        # MFI — Money Flow Index
        mf = tp * vol
        pos_mf = np.where(tp > tp.shift(1), mf, 0.0)
        neg_mf = np.where(tp < tp.shift(1), mf, 0.0)
        mfr = pd.Series(pos_mf).rolling(14).sum() / (pd.Series(neg_mf).rolling(14).sum() + 1e-10)
        self.df["MFI"] = (100 - (100 / (1 + mfr))).values

    # ── support / resistance ──────────────────────────────────────────────────

    def _support_resistance(self, window: int = 20):
        self.df["Resistance"] = self.df["High"].rolling(window).max()
        self.df["Support"] = self.df["Low"].rolling(window).min()
        close = self.df["Close"]
        self.df["Near_Resistance"] = (
            (self.df["Resistance"] - close) / close < 0.02
        ).astype(int)
        self.df["Near_Support"] = (
            (close - self.df["Support"]) / close < 0.02
        ).astype(int)

    # ── composite signal ──────────────────────────────────────────────────────

    def _generate_signals(self):
        """Score each bar −3 … +3 based on indicator confluence."""
        score = pd.Series(0.0, index=self.df.index)

        # RSI
        score += np.where(self.df["RSI"] < 30, 1, np.where(self.df["RSI"] > 70, -1, 0))
        # MACD histogram direction
        score += np.where(self.df["MACD_Hist"] > 0, 0.5, -0.5)
        # Price vs 50 SMA
        score += np.where(self.df["Price_vs_SMA50"] > 0, 0.5, -0.5)
        # Golden / death cross
        score += np.where(self.df["Golden_Cross"] == 1, 0.5, -0.5)
        # ADX + DI
        score += np.where(
            (self.df["Strong_Trend"] == 1) & (self.df["DI_Plus"] > self.df["DI_Minus"]), 0.5,
            np.where(
                (self.df["Strong_Trend"] == 1) & (self.df["DI_Plus"] < self.df["DI_Minus"]), -0.5, 0
            )
        )

        self.df["Signal_Score"] = score.clip(-3, 3)
        self.df["Signal"] = pd.cut(
            score,
            bins=[-4, -1.5, -0.5, 0.5, 1.5, 4],
            labels=["Strong Sell", "Sell", "Neutral", "Buy", "Strong Buy"],
        )
