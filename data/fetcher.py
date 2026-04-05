"""
Data fetcher — downloads OHLCV data from Yahoo Finance with local disk caching.

Usage:
    from data.fetcher import DataFetcher
    df = DataFetcher().get("AAPL", period="1y")
"""

import hashlib
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
from loguru import logger

from config.settings import CACHE_DIR, CACHE_ENABLED, CACHE_EXPIRY_HOURS


class DataFetcher:
    """Downloads and caches market data from Yahoo Finance."""

    def __init__(self, cache_dir: Path = CACHE_DIR, use_cache: bool = CACHE_ENABLED):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache

    # ── public API ────────────────────────────────────────────────────────────

    def get(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Return OHLCV DataFrame for *symbol*.

        Args:
            symbol:   Ticker symbol, e.g. "AAPL", "BTC-USD", "^GSPC"
            period:   yfinance period string ("1d","5d","1mo","3mo","6mo",
                      "1y","2y","5y","10y","ytd","max") — ignored when
                      both *start* and *end* are provided.
            interval: "1m","2m","5m","15m","30m","60m","90m","1h",
                      "1d","5d","1wk","1mo","3mo"
            start:    "YYYY-MM-DD" start date (overrides *period*)
            end:      "YYYY-MM-DD" end date

        Returns:
            DataFrame with columns: Open, High, Low, Close, Volume, Symbol
        """
        cache_key = self._cache_key(symbol, period, interval, start, end)
        if self.use_cache:
            cached = self._load_cache(cache_key)
            if cached is not None:
                logger.debug(f"[cache hit] {symbol}")
                return cached

        df = self._download(symbol, period, interval, start, end)
        if self.use_cache and not df.empty:
            self._save_cache(cache_key, df)
        return df

    def get_multiple(
        self,
        symbols: list[str],
        period: str = "2y",
        interval: str = "1d",
    ) -> dict[str, pd.DataFrame]:
        """Fetch several symbols, return {symbol: DataFrame}."""
        result: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                result[sym] = self.get(sym, period=period, interval=interval)
            except Exception as exc:
                logger.warning(f"Failed to fetch {sym}: {exc}")
        return result

    def get_fundamentals(self, symbol: str) -> dict:
        """Return key fundamental metrics from yfinance Ticker.info."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            keys = [
                "marketCap", "trailingPE", "forwardPE", "priceToBook",
                "dividendYield", "beta", "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
                "revenueGrowth", "earningsGrowth", "profitMargins",
                "debtToEquity", "currentRatio", "returnOnEquity",
                "freeCashflow", "operatingCashflow",
            ]
            return {k: info.get(k) for k in keys}
        except Exception as exc:
            logger.warning(f"Could not fetch fundamentals for {symbol}: {exc}")
            return {}

    # ── internals ─────────────────────────────────────────────────────────────

    def _download(
        self,
        symbol: str,
        period: str,
        interval: str,
        start: Optional[str],
        end: Optional[str],
    ) -> pd.DataFrame:
        logger.info(f"Downloading {symbol} [{interval}] ...")
        kwargs: dict = dict(progress=False, auto_adjust=True)
        if start:
            kwargs["start"] = start
            if end:
                kwargs["end"] = end
        else:
            kwargs["period"] = period

        ticker = yf.Ticker(symbol)
        df = ticker.history(interval=interval, **kwargs)

        if df.empty:
            logger.warning(f"No data returned for {symbol}")
            return df

        df.index = pd.to_datetime(df.index)
        df.index.name = "Date"

        # Normalise column names
        df.columns = [c.capitalize() for c in df.columns]
        keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[keep].copy()
        df["Symbol"] = symbol
        df.dropna(subset=["Close"], inplace=True)
        logger.success(f"Downloaded {len(df)} rows for {symbol}")
        return df

    # ── cache helpers ─────────────────────────────────────────────────────────

    def _cache_key(self, *args) -> str:
        raw = "_".join(str(a) for a in args if a)
        return hashlib.md5(raw.encode()).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.parquet"

    def _meta_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.meta.json"

    def _load_cache(self, key: str) -> Optional[pd.DataFrame]:
        meta_path = self._meta_path(key)
        cache_path = self._cache_path(key)
        if not cache_path.exists() or not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text())
        saved_at = datetime.fromisoformat(meta["saved_at"])
        if datetime.utcnow() - saved_at > timedelta(hours=CACHE_EXPIRY_HOURS):
            return None
        return pd.read_parquet(cache_path)

    def _save_cache(self, key: str, df: pd.DataFrame) -> None:
        self._cache_path(key).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self._cache_path(key))
        self._meta_path(key).write_text(
            json.dumps({"saved_at": datetime.utcnow().isoformat()})
        )
