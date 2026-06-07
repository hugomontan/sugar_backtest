from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from config import CONFIG
from src.backtest import Trade


def _annualize_factor(periods_per_year: int = CONFIG.trading_days_per_year) -> float:
    return np.sqrt(periods_per_year)


def total_return(equity: pd.Series) -> float:
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series, periods_per_year: int = CONFIG.trading_days_per_year) -> float:
    n_years = len(equity) / periods_per_year
    if n_years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0)


def sharpe(returns: pd.Series, periods_per_year: int = CONFIG.trading_days_per_year) -> float:
    r = returns.dropna()
    if r.std(ddof=0) == 0 or len(r) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=0) * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = CONFIG.trading_days_per_year) -> float:
    r = returns.dropna()
    downside = r[r < 0]
    if len(downside) == 0 or downside.std(ddof=0) == 0:
        return float("inf") if r.mean() > 0 else 0.0
    return float(r.mean() / downside.std(ddof=0) * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> tuple[float, int]:
    """Returns (max_dd_pct, duration_in_bars)."""
    peak = equity.cummax()
    dd = equity / peak - 1.0
    mdd = float(dd.min())
    end = dd.idxmin()
    start = equity.loc[:end].idxmax()
    duration = equity.index.get_loc(end) - equity.index.get_loc(start)
    return mdd, int(duration)


def trade_stats(trades: List[Trade]) -> dict:
    if not trades:
        return {
            "n_trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "expectancy_usd": 0.0, "avg_bars_held": 0.0,
            "longs": 0, "shorts": 0,
            "stops": 0, "flips": 0,
        }
    pnls = np.array([t.pnl_usd for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    pf = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")
    return {
        "n_trades": len(trades),
        "win_rate": float((pnls > 0).mean()),
        "profit_factor": pf,
        "expectancy_usd": float(pnls.mean()),
        "avg_bars_held": float(np.mean([t.bars_held for t in trades])),
        "longs": int(sum(1 for t in trades if t.direction == 1)),
        "shorts": int(sum(1 for t in trades if t.direction == -1)),
        "stops": int(sum(1 for t in trades if t.exit_reason == "stop")),
        "flips": int(sum(1 for t in trades if t.exit_reason == "flip")),
    }


def summarize(equity: pd.Series, returns: pd.Series, trades: List[Trade]) -> dict:
    mdd, dur = max_drawdown(equity)
    return {
        "total_return_pct": total_return(equity) * 100,
        "cagr_pct": cagr(equity) * 100,
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_drawdown_pct": mdd * 100,
        "max_drawdown_duration_bars": dur,
        **trade_stats(trades),
    }
