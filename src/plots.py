from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import RESULTS_DIR
from src.indicators import hilo_activator


def plot_equity_vs_buyhold(
    equity: pd.Series,
    buy_hold: pd.Series,
    out_path: Path = RESULTS_DIR / "equity_curve.png",
    title: str = "Strategy vs Buy & Hold (SB=F)",
) -> Path:
    peak = equity.cummax()
    dd = equity / peak - 1.0

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    axes[0].plot(equity.index, equity.values, label="Strategy", linewidth=1.6, color="#1f77b4")
    axes[0].plot(buy_hold.index, buy_hold.values, label="Buy & Hold SB=F",
                 linewidth=1.4, color="#888", alpha=0.8)
    axes[0].set_ylabel("Equity (USD)")
    axes[0].set_title(title)
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.3)

    axes[1].fill_between(dd.index, dd.values * 100, 0, color="#d62728", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_grid_heatmaps(
    grid_is: pd.DataFrame,
    grid_oos: pd.DataFrame,
    out_path: Path = RESULTS_DIR / "heatmap.png",
) -> Path:
    pivot_is = grid_is.pivot(index="hilo_n", columns="atr_k", values="sharpe")
    pivot_oos = grid_oos.pivot(index="hilo_n", columns="atr_k", values="sharpe")

    vmin = float(np.nanmin([pivot_is.values.min(), pivot_oos.values.min()]))
    vmax = float(np.nanmax([pivot_is.values.max(), pivot_oos.values.max()]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    sns.heatmap(pivot_is, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, vmin=vmin, vmax=vmax, ax=axes[0])
    axes[0].set_title("Sharpe — In-Sample (train)")
    axes[0].set_xlabel("k_atr")
    axes[0].set_ylabel("hilo_n")

    sns.heatmap(pivot_oos, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, vmin=vmin, vmax=vmax, ax=axes[1])
    axes[1].set_title("Sharpe — Out-of-Sample (test)")
    axes[1].set_xlabel("k_atr")
    axes[1].set_ylabel("hilo_n")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_signals_on_price(
    df: pd.DataFrame,
    hilo_n: int,
    last_n_bars: int = 504,
    out_path: Path = RESULTS_DIR / "signals.png",
) -> Path:
    h = hilo_activator(df, hilo_n)
    sub = df.tail(last_n_bars)
    hsub = h.tail(last_n_bars)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(sub.index, sub["Close"], label="Close", color="black", linewidth=1.0)
    ax.plot(hsub.index, hsub["sma_high"], label=f"SMA High({hilo_n})",
            color="#d62728", linewidth=1.0, alpha=0.8)
    ax.plot(hsub.index, hsub["sma_low"], label=f"SMA Low({hilo_n})",
            color="#2ca02c", linewidth=1.0, alpha=0.8)

    up_mask = hsub["trend"] == 1
    dn_mask = hsub["trend"] == -1
    ax.fill_between(hsub.index, sub["Close"].min(), sub["Close"].max(),
                    where=up_mask, color="#2ca02c", alpha=0.06)
    ax.fill_between(hsub.index, sub["Close"].min(), sub["Close"].max(),
                    where=dn_mask, color="#d62728", alpha=0.06)

    ax.set_title(f"SB=F — HiLo Activator (N={hilo_n}) — last {last_n_bars} bars")
    ax.set_ylabel("Price (USD/lb)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
