from __future__ import annotations

import numpy as np
import pandas as pd


def monthly_bias(
    df: pd.DataFrame,
    min_years: int = 5,
    threshold: float = 0.0,
) -> pd.Series:
    """Walk-forward monthly seasonal bias for each bar.

    For bar at date d, computes the mean of past full-month log-returns
    that share the same calendar month as d, using ONLY years strictly
    before d.year. This keeps the bias free of look-ahead.

    Returns a Series aligned to df.index with values in {-1, 0, +1}:
      +1 if the historical mean for that month is > +threshold
      -1 if the historical mean for that month is < -threshold
       0 otherwise (insufficient history or in the dead-band)
    """
    log_ret = np.log(df["Close"] / df["Close"].shift(1))

    # Aggregate to monthly totals, indexed by (year, month).
    monthly = log_ret.groupby([df.index.year, df.index.month]).sum()
    monthly.index.set_names(["year", "month"], inplace=True)

    # For each (year, month) compute the expanding mean of PRIOR years
    # for the same calendar month.
    pivot = monthly.unstack(level="month").sort_index()
    prior_mean = pivot.shift(1).expanding(min_periods=min_years).mean()
    prior_count = pivot.shift(1).expanding(min_periods=1).count()

    bias = pivot.copy() * 0.0
    bias = bias.where(prior_count >= min_years, np.nan)
    bias = np.sign(prior_mean.where(prior_mean.abs() > threshold, 0.0))

    bias_long = bias.stack().rename("bias")
    bias_long.index.set_names(["year", "month"], inplace=True)

    # Broadcast monthly bias back to daily bars.
    key = pd.MultiIndex.from_arrays([df.index.year, df.index.month], names=["year", "month"])
    daily = pd.Series(bias_long.reindex(key).to_numpy(), index=df.index, name="seasonal_bias")
    return daily.fillna(0.0).astype(float)
