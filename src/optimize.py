from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from config import CONFIG
from src.backtest import run_backtest
from src.metrics import sharpe, summarize
from src.seasonality import monthly_bias


def split_train_test(df: pd.DataFrame, train_frac: float = CONFIG.train_frac):
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def grid_search(
    df_train: pd.DataFrame,
    n_grid: Iterable[int] = CONFIG.grid_n,
    k_grid: Iterable[float] = CONFIG.grid_k_atr,
    precomputed_bias: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for n in n_grid:
        for k in k_grid:
            try:
                res = run_backtest(df_train, hilo_n=int(n), atr_k=float(k),
                                   precomputed_bias=precomputed_bias)
                s = sharpe(res.returns)
                summ = summarize(res.equity, res.returns, res.trades)
                rows.append({
                    "hilo_n": int(n),
                    "atr_k": float(k),
                    "sharpe": s,
                    "total_return_pct": summ["total_return_pct"],
                    "max_drawdown_pct": summ["max_drawdown_pct"],
                    "n_trades": summ["n_trades"],
                })
            except Exception as e:
                rows.append({
                    "hilo_n": int(n), "atr_k": float(k),
                    "sharpe": float("nan"), "total_return_pct": float("nan"),
                    "max_drawdown_pct": float("nan"), "n_trades": 0,
                    "error": str(e),
                })
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)


def walk_forward(
    df: pd.DataFrame,
    n_grid: Iterable[int] = CONFIG.grid_n,
    k_grid: Iterable[float] = CONFIG.grid_k_atr,
    train_frac: float = CONFIG.train_frac,
):
    """Single split walk-forward: optimize on train, evaluate on test."""
    df_train, df_test = split_train_test(df, train_frac)

    # Precompute seasonal bias on FULL history so the OOS slice can still
    # leverage years from before the test window started.
    bias_full = monthly_bias(
        df,
        min_years=CONFIG.seasonality_min_years,
        threshold=CONFIG.seasonality_threshold,
    ) if CONFIG.seasonality_enabled else None

    grid_is = grid_search(df_train, n_grid, k_grid, precomputed_bias=bias_full)
    best = grid_is.iloc[0]
    best_n = int(best["hilo_n"])
    best_k = float(best["atr_k"])

    res_test = run_backtest(df_test, hilo_n=best_n, atr_k=best_k, precomputed_bias=bias_full)
    test_summary = summarize(res_test.equity, res_test.returns, res_test.trades)

    # Also evaluate the full grid on test for the heatmap (in-sample vs out-of-sample comparison).
    grid_oos = grid_search(df_test, n_grid, k_grid, precomputed_bias=bias_full)

    return {
        "best_n": best_n,
        "best_k": best_k,
        "best_is_sharpe": float(best["sharpe"]),
        "test_summary": test_summary,
        "grid_in_sample": grid_is,
        "grid_out_of_sample": grid_oos,
        "df_train": df_train,
        "df_test": df_test,
    }
