from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import CONFIG, DATA_DIR


def _cache_path(ticker: str) -> Path:
    safe = ticker.replace("=", "_").replace("/", "_")
    return DATA_DIR / f"{safe}.parquet"


def load_prices(
    ticker: str = CONFIG.ticker,
    years_back: int = CONFIG.years_back,
    interval: str = CONFIG.interval,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    cache = _cache_path(ticker)

    if use_cache and cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        max_age_days = 2 if interval == "1d" else 1
        if (datetime.utcnow() - df.index.max().to_pydatetime()).days <= max_age_days + 5:
            return df

    end = datetime.utcnow().date()
    start = end - timedelta(days=int(years_back * 365.25) + 5)

    raw = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if raw.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"

    if use_cache:
        df.to_parquet(cache)

    return df


def describe(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "start": df.index.min().date().isoformat(),
        "end": df.index.max().date().isoformat(),
        "first_close": float(df["Close"].iloc[0]),
        "last_close": float(df["Close"].iloc[-1]),
    }
