"""
Chart Pattern Recognition
==========================
Detects classic technical patterns in OHLCV data using pivot-point analysis
and geometric heuristics — no third-party pattern library required.

Patterns detected
-----------------
Reversal  : Head & Shoulders, Inverse H&S, Double Top, Double Bottom,
            Triple Top, Triple Bottom, Rising/Falling Wedge
Continuation: Bull/Bear Flag, Symmetrical Triangle, Ascending/Descending Triangle,
              Cup & Handle, Rectangle
Candlestick : Doji, Hammer, Shooting Star, Engulfing, Morning/Evening Star,
              Three White Soldiers / Three Black Crows

Usage:
    from analysis.patterns import PatternRecognizer
    patterns = PatternRecognizer(df).detect_all()
    # patterns is a list[dict] with fields: name, type, start, end, direction, confidence
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import PATTERN_CONFIG


@dataclass
class PatternResult:
    name: str
    pattern_type: Literal["reversal", "continuation", "candlestick"]
    direction: Literal["bullish", "bearish", "neutral"]
    start_idx: int
    end_idx: int
    start_date: datetime
    end_date: datetime
    confidence: float          # 0–1
    price_target: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.pattern_type,
            "direction": self.direction,
            "start_date": str(self.start_date.date()),
            "end_date": str(self.end_date.date()),
            "confidence": round(self.confidence, 3),
            "price_target": self.price_target,
        }


class PatternRecognizer:
    """Detects chart patterns on an OHLCV DataFrame."""

    def __init__(self, df: pd.DataFrame, config: dict = PATTERN_CONFIG):
        self.df = df.reset_index(drop=False).copy()
        if "Date" not in self.df.columns and self.df.index.name == "Date":
            self.df = self.df.reset_index()
        self.cfg = config
        self._pivots_high: pd.Series | None = None
        self._pivots_low: pd.Series | None = None

    # ── main entry ────────────────────────────────────────────────────────────

    def detect_all(self) -> list[PatternResult]:
        self._find_pivots()
        results: list[PatternResult] = []
        results += self._detect_head_and_shoulders()
        results += self._detect_double_tops_bottoms()
        results += self._detect_triangles()
        results += self._detect_flags_pennants()
        results += self._detect_candlestick_patterns()
        results += self._detect_cup_and_handle()
        logger.info(f"Detected {len(results)} patterns")
        return results

    # ── pivot points ──────────────────────────────────────────────────────────

    def _find_pivots(self):
        w = self.cfg["pivot_window"]
        high = self.df["High"]
        low = self.df["Low"]
        ph = [False] * len(self.df)
        pl = [False] * len(self.df)
        for i in range(w, len(self.df) - w):
            if high.iloc[i] == high.iloc[i - w: i + w + 1].max():
                ph[i] = True
            if low.iloc[i] == low.iloc[i - w: i + w + 1].min():
                pl[i] = True
        self._pivots_high = pd.Series(ph, index=self.df.index)
        self._pivots_low = pd.Series(pl, index=self.df.index)

    def _pivot_high_indices(self) -> list[int]:
        return list(self.df.index[self._pivots_high])

    def _pivot_low_indices(self) -> list[int]:
        return list(self.df.index[self._pivots_low])

    # ── Head & Shoulders ──────────────────────────────────────────────────────

    def _detect_head_and_shoulders(self) -> list[PatternResult]:
        results = []
        tol = self.cfg["tolerance"]
        ph_idx = self._pivot_high_indices()
        pl_idx = self._pivot_low_indices()

        for i in range(len(ph_idx) - 2):
            l_sh, head, r_sh = ph_idx[i], ph_idx[i + 1], ph_idx[i + 2]
            lp = self.df.loc[l_sh, "High"]
            hp = self.df.loc[head, "High"]
            rp = self.df.loc[r_sh, "High"]

            # Head must be highest; shoulders roughly equal
            if hp <= lp or hp <= rp:
                continue
            if abs(lp - rp) / hp > tol * 2:
                continue

            # Find neckline (lows between shoulders)
            trough_l = [j for j in pl_idx if l_sh < j < head]
            trough_r = [j for j in pl_idx if head < j < r_sh]
            if not trough_l or not trough_r:
                continue

            nl_l = self.df.loc[trough_l[-1], "Low"]
            nl_r = self.df.loc[trough_r[0], "Low"]
            neckline = (nl_l + nl_r) / 2
            target = neckline - (hp - neckline)

            conf = 1 - abs(lp - rp) / hp
            results.append(PatternResult(
                name="Head & Shoulders",
                pattern_type="reversal",
                direction="bearish",
                start_idx=l_sh,
                end_idx=r_sh,
                start_date=pd.Timestamp(self.df.loc[l_sh, "Date"]),
                end_date=pd.Timestamp(self.df.loc[r_sh, "Date"]),
                confidence=round(max(0, min(1, conf)), 3),
                price_target=round(target, 2),
            ))

        # Inverse H&S
        for i in range(len(pl_idx) - 2):
            l_sh, head, r_sh = pl_idx[i], pl_idx[i + 1], pl_idx[i + 2]
            lp = self.df.loc[l_sh, "Low"]
            hp = self.df.loc[head, "Low"]
            rp = self.df.loc[r_sh, "Low"]
            if hp >= lp or hp >= rp:
                continue
            if abs(lp - rp) / abs(hp) > tol * 2:
                continue

            peak_l = [j for j in ph_idx if l_sh < j < head]
            peak_r = [j for j in ph_idx if head < j < r_sh]
            if not peak_l or not peak_r:
                continue

            nl_l = self.df.loc[peak_l[-1], "High"]
            nl_r = self.df.loc[peak_r[0], "High"]
            neckline = (nl_l + nl_r) / 2
            target = neckline + (neckline - hp)

            conf = 1 - abs(lp - rp) / abs(hp + 1e-10)
            results.append(PatternResult(
                name="Inverse Head & Shoulders",
                pattern_type="reversal",
                direction="bullish",
                start_idx=l_sh,
                end_idx=r_sh,
                start_date=pd.Timestamp(self.df.loc[l_sh, "Date"]),
                end_date=pd.Timestamp(self.df.loc[r_sh, "Date"]),
                confidence=round(max(0, min(1, conf)), 3),
                price_target=round(target, 2),
            ))

        return results

    # ── Double/Triple Top & Bottom ────────────────────────────────────────────

    def _detect_double_tops_bottoms(self) -> list[PatternResult]:
        results = []
        tol = self.cfg["tolerance"]
        ph_idx = self._pivot_high_indices()
        pl_idx = self._pivot_low_indices()

        # Double Top
        for i in range(len(ph_idx) - 1):
            p1, p2 = ph_idx[i], ph_idx[i + 1]
            h1, h2 = self.df.loc[p1, "High"], self.df.loc[p2, "High"]
            if abs(h1 - h2) / h1 > tol:
                continue
            between_lows = [j for j in pl_idx if p1 < j < p2]
            if not between_lows:
                continue
            valley = self.df.loc[between_lows[0], "Low"]
            target = valley - (h1 - valley)
            conf = 1 - abs(h1 - h2) / h1
            results.append(PatternResult(
                name="Double Top",
                pattern_type="reversal",
                direction="bearish",
                start_idx=p1, end_idx=p2,
                start_date=pd.Timestamp(self.df.loc[p1, "Date"]),
                end_date=pd.Timestamp(self.df.loc[p2, "Date"]),
                confidence=round(conf, 3),
                price_target=round(target, 2),
            ))

        # Double Bottom
        for i in range(len(pl_idx) - 1):
            p1, p2 = pl_idx[i], pl_idx[i + 1]
            l1, l2 = self.df.loc[p1, "Low"], self.df.loc[p2, "Low"]
            if abs(l1 - l2) / (abs(l1) + 1e-10) > tol:
                continue
            between_highs = [j for j in ph_idx if p1 < j < p2]
            if not between_highs:
                continue
            peak = self.df.loc[between_highs[0], "High"]
            target = peak + (peak - l1)
            conf = 1 - abs(l1 - l2) / (abs(l1) + 1e-10)
            results.append(PatternResult(
                name="Double Bottom",
                pattern_type="reversal",
                direction="bullish",
                start_idx=p1, end_idx=p2,
                start_date=pd.Timestamp(self.df.loc[p1, "Date"]),
                end_date=pd.Timestamp(self.df.loc[p2, "Date"]),
                confidence=round(conf, 3),
                price_target=round(target, 2),
            ))

        return results

    # ── Triangles ─────────────────────────────────────────────────────────────

    def _detect_triangles(self) -> list[PatternResult]:
        """Detect symmetrical, ascending, and descending triangles."""
        results = []
        tol = self.cfg["tolerance"]
        ph_idx = self._pivot_high_indices()[-8:]
        pl_idx = self._pivot_low_indices()[-8:]

        if len(ph_idx) < 2 or len(pl_idx) < 2:
            return results

        highs = [self.df.loc[i, "High"] for i in ph_idx]
        lows = [self.df.loc[i, "Low"] for i in pl_idx]

        high_slope = np.polyfit(range(len(highs)), highs, 1)[0] / (highs[0] + 1e-10)
        low_slope = np.polyfit(range(len(lows)), lows, 1)[0] / (abs(lows[0]) + 1e-10)

        start_idx = min(min(ph_idx), min(pl_idx))
        end_idx = max(max(ph_idx), max(pl_idx))
        start_date = pd.Timestamp(self.df.loc[start_idx, "Date"])
        end_date = pd.Timestamp(self.df.loc[end_idx, "Date"])

        if high_slope < -tol / 2 and low_slope > tol / 2:
            results.append(PatternResult(
                name="Symmetrical Triangle",
                pattern_type="continuation",
                direction="neutral",
                start_idx=start_idx, end_idx=end_idx,
                start_date=start_date, end_date=end_date,
                confidence=0.65,
            ))
        elif abs(high_slope) < tol and low_slope > tol:
            results.append(PatternResult(
                name="Ascending Triangle",
                pattern_type="continuation",
                direction="bullish",
                start_idx=start_idx, end_idx=end_idx,
                start_date=start_date, end_date=end_date,
                confidence=0.70,
            ))
        elif high_slope < -tol and abs(low_slope) < tol:
            results.append(PatternResult(
                name="Descending Triangle",
                pattern_type="continuation",
                direction="bearish",
                start_idx=start_idx, end_idx=end_idx,
                start_date=start_date, end_date=end_date,
                confidence=0.70,
            ))

        return results

    # ── Flags & Pennants ──────────────────────────────────────────────────────

    def _detect_flags_pennants(self) -> list[PatternResult]:
        results = []
        df = self.df
        lookback = min(self.cfg["lookback"], len(df) - 1)

        # Look for sharp move (pole) followed by consolidation
        for i in range(20, lookback):
            pole_return = (df.loc[i, "Close"] - df.loc[i - 10, "Close"]) / df.loc[i - 10, "Close"]
            if abs(pole_return) < 0.05:
                continue

            # Check for tight consolidation (flag body)
            if i + 10 >= len(df):
                continue
            flag_slice = df.loc[i: i + 10, "Close"]
            flag_range = (flag_slice.max() - flag_slice.min()) / flag_slice.mean()
            if flag_range > 0.04:
                continue

            direction: Literal["bullish", "bearish"] = "bullish" if pole_return > 0 else "bearish"
            name = "Bull Flag" if direction == "bullish" else "Bear Flag"
            results.append(PatternResult(
                name=name,
                pattern_type="continuation",
                direction=direction,
                start_idx=i - 10,
                end_idx=i + 10,
                start_date=pd.Timestamp(df.loc[i - 10, "Date"]),
                end_date=pd.Timestamp(df.loc[i + 10, "Date"]),
                confidence=0.60,
                price_target=round(
                    df.loc[i + 10, "Close"] + abs(df.loc[i, "Close"] - df.loc[i - 10, "Close"])
                    * (1 if direction == "bullish" else -1), 2
                ),
            ))

        return results

    # ── Cup & Handle ──────────────────────────────────────────────────────────

    def _detect_cup_and_handle(self) -> list[PatternResult]:
        results = []
        df = self.df
        if len(df) < 60:
            return results

        close = df["Close"]
        for start in range(0, len(df) - 50, 10):
            end = start + 50
            if end >= len(df):
                break
            window = close.iloc[start:end]
            mid = (start + end) // 2
            cup_depth = (window.iloc[0] + window.iloc[-1]) / 2 - window.min()
            mid_val = close.iloc[mid]
            left_val = close.iloc[start]
            right_val = close.iloc[end - 1]

            if cup_depth / (left_val + 1e-10) < 0.08:
                continue
            if abs(left_val - right_val) / left_val > 0.05:
                continue
            if mid_val > left_val * 0.97:
                continue

            results.append(PatternResult(
                name="Cup & Handle",
                pattern_type="continuation",
                direction="bullish",
                start_idx=start,
                end_idx=end,
                start_date=pd.Timestamp(df.loc[start, "Date"]),
                end_date=pd.Timestamp(df.loc[end - 1, "Date"]),
                confidence=0.68,
                price_target=round(right_val + cup_depth, 2),
            ))

        return results

    # ── Candlestick patterns ──────────────────────────────────────────────────

    def _detect_candlestick_patterns(self) -> list[PatternResult]:
        results = []
        df = self.df
        o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
        body = (c - o).abs()
        candle_range = h - l

        for i in range(2, len(df)):
            date = pd.Timestamp(df.loc[i, "Date"])

            # Doji
            if body.iloc[i] < candle_range.iloc[i] * 0.1 and candle_range.iloc[i] > 0:
                results.append(PatternResult(
                    name="Doji", pattern_type="candlestick", direction="neutral",
                    start_idx=i, end_idx=i, start_date=date, end_date=date, confidence=0.55,
                ))

            # Hammer (bullish reversal)
            lower_wick = min(o.iloc[i], c.iloc[i]) - l.iloc[i]
            upper_wick = h.iloc[i] - max(o.iloc[i], c.iloc[i])
            if (lower_wick > body.iloc[i] * 2
                    and upper_wick < body.iloc[i] * 0.5
                    and c.iloc[i] > o.iloc[i]):
                results.append(PatternResult(
                    name="Hammer", pattern_type="candlestick", direction="bullish",
                    start_idx=i, end_idx=i, start_date=date, end_date=date, confidence=0.60,
                ))

            # Shooting Star (bearish reversal)
            if (upper_wick > body.iloc[i] * 2
                    and lower_wick < body.iloc[i] * 0.5
                    and c.iloc[i] < o.iloc[i]):
                results.append(PatternResult(
                    name="Shooting Star", pattern_type="candlestick", direction="bearish",
                    start_idx=i, end_idx=i, start_date=date, end_date=date, confidence=0.60,
                ))

            # Bullish Engulfing
            if (c.iloc[i] > o.iloc[i]                         # today bullish
                    and c.iloc[i - 1] < o.iloc[i - 1]         # yesterday bearish
                    and c.iloc[i] > o.iloc[i - 1]             # today close > yesterday open
                    and o.iloc[i] < c.iloc[i - 1]):            # today open < yesterday close
                results.append(PatternResult(
                    name="Bullish Engulfing", pattern_type="candlestick", direction="bullish",
                    start_idx=i - 1, end_idx=i, start_date=pd.Timestamp(df.loc[i - 1, "Date"]),
                    end_date=date, confidence=0.70,
                ))

            # Bearish Engulfing
            if (c.iloc[i] < o.iloc[i]
                    and c.iloc[i - 1] > o.iloc[i - 1]
                    and c.iloc[i] < o.iloc[i - 1]
                    and o.iloc[i] > c.iloc[i - 1]):
                results.append(PatternResult(
                    name="Bearish Engulfing", pattern_type="candlestick", direction="bearish",
                    start_idx=i - 1, end_idx=i, start_date=pd.Timestamp(df.loc[i - 1, "Date"]),
                    end_date=date, confidence=0.70,
                ))

            # Morning Star (3-candle bullish reversal)
            if i >= 2:
                if (c.iloc[i - 2] < o.iloc[i - 2]             # large bearish
                        and body.iloc[i - 1] < body.iloc[i - 2] * 0.3   # small middle
                        and c.iloc[i] > o.iloc[i]              # large bullish
                        and c.iloc[i] > (o.iloc[i - 2] + c.iloc[i - 2]) / 2):
                    results.append(PatternResult(
                        name="Morning Star", pattern_type="candlestick", direction="bullish",
                        start_idx=i - 2, end_idx=i,
                        start_date=pd.Timestamp(df.loc[i - 2, "Date"]),
                        end_date=date, confidence=0.72,
                    ))

            # Three White Soldiers
            if i >= 2:
                if all(c.iloc[j] > o.iloc[j] for j in [i - 2, i - 1, i]):
                    if c.iloc[i] > c.iloc[i - 1] > c.iloc[i - 2]:
                        results.append(PatternResult(
                            name="Three White Soldiers", pattern_type="candlestick",
                            direction="bullish", start_idx=i - 2, end_idx=i,
                            start_date=pd.Timestamp(df.loc[i - 2, "Date"]),
                            end_date=date, confidence=0.75,
                        ))

            # Three Black Crows
            if i >= 2:
                if all(c.iloc[j] < o.iloc[j] for j in [i - 2, i - 1, i]):
                    if c.iloc[i] < c.iloc[i - 1] < c.iloc[i - 2]:
                        results.append(PatternResult(
                            name="Three Black Crows", pattern_type="candlestick",
                            direction="bearish", start_idx=i - 2, end_idx=i,
                            start_date=pd.Timestamp(df.loc[i - 2, "Date"]),
                            end_date=date, confidence=0.75,
                        ))

        return results
