from __future__ import annotations

import numpy as np
import pandas as pd

from config import CONFIG
from src.indicators import atr, hilo_activator
from src.seasonality import monthly_bias


def build_signal_frame(
    df: pd.DataFrame,
    hilo_n: int,
    atr_period: int,
    seasonality_enabled: bool | None = None,
    seasonality_min_years: int | None = None,
    seasonality_threshold: float | None = None,
    precomputed_bias: pd.Series | None = None,
) -> pd.DataFrame:
    """Combine OHLC, HiLo state, ATR and seasonal bias into one frame.

    The signal at row t is derived from data up to and INCLUDING t (close-of-day).
    Execution happens on the OPEN of t+1 inside the backtest engine.

    Seasonal filter (when enabled): longs blocked in bearish months,
    shorts blocked in bullish months. The bias is walk-forward (only
    prior-year same-month returns), so it is look-ahead-free.
    """
    if seasonality_enabled is None:
        seasonality_enabled = CONFIG.seasonality_enabled
    if seasonality_min_years is None:
        seasonality_min_years = CONFIG.seasonality_min_years
    if seasonality_threshold is None:
        seasonality_threshold = CONFIG.seasonality_threshold

    h = hilo_activator(df, hilo_n)
    a = atr(df, atr_period)

    out = df[["Open", "High", "Low", "Close"]].copy()
    out["sma_high"] = h["sma_high"]
    out["sma_low"] = h["sma_low"]
    out["trend"] = h["trend"]
    out["atr"] = a

    if seasonality_enabled:
        if precomputed_bias is not None:
            bias = precomputed_bias.reindex(df.index).fillna(0.0)
        else:
            bias = monthly_bias(
                df,
                min_years=seasonality_min_years,
                threshold=seasonality_threshold,
            )
        out["seasonal_bias"] = bias
        target = out["trend"].to_numpy().astype(np.int8)
        b = bias.to_numpy()
        # Block longs in bearish months, shorts in bullish months.
        target = np.where((target == 1) & (b < 0), 0, target)
        target = np.where((target == -1) & (b > 0), 0, target)
        out["target_pos"] = target
    else:
        out["seasonal_bias"] = 0.0
        out["target_pos"] = out["trend"]

    return out.dropna(subset=["sma_high", "sma_low", "atr"])
