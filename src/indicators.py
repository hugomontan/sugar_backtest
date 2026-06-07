from __future__ import annotations

import numpy as np
import pandas as pd


def hilo_activator(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Krausz HiLo Activator.

    sma_high = SMA(High, n) acts as resistance / short trailing stop.
    sma_low  = SMA(Low,  n) acts as support / long trailing stop.

    Trend state (stateful flip on close vs. those bands):
      - Close crosses ABOVE sma_high -> trend up; activator follows sma_low.
      - Close crosses BELOW sma_low  -> trend down; activator follows sma_high.

    Returns a frame with columns: sma_high, sma_low, trend (+1/-1), activator.
    """
    out = pd.DataFrame(index=df.index)
    out["sma_high"] = df["High"].rolling(n, min_periods=n).mean()
    out["sma_low"] = df["Low"].rolling(n, min_periods=n).mean()

    close = df["Close"].to_numpy()
    sh = out["sma_high"].to_numpy()
    sl = out["sma_low"].to_numpy()

    trend = np.zeros(len(df), dtype=np.int8)
    state = 0
    for i in range(len(df)):
        if np.isnan(sh[i]) or np.isnan(sl[i]):
            trend[i] = 0
            continue
        if close[i] > sh[i]:
            state = 1
        elif close[i] < sl[i]:
            state = -1
        trend[i] = state

    out["trend"] = trend
    out["activator"] = np.where(out["trend"] == 1, out["sma_low"],
                         np.where(out["trend"] == -1, out["sma_high"], np.nan))
    return out


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's ATR using EMA-style smoothing (alpha = 1/period)."""
    high = df["High"]
    low = df["Low"]
    close_prev = df["Close"].shift(1)

    tr = pd.concat([
        (high - low),
        (high - close_prev).abs(),
        (low - close_prev).abs(),
    ], axis=1).max(axis=1)

    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
