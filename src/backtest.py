from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from config import CONFIG
from src.strategy import build_signal_frame


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    direction: int          # +1 long, -1 short
    entry_price: float
    exit_price: float
    contracts: float
    pnl_usd: float
    exit_reason: str        # "flip", "stop", "end"
    bars_held: int


@dataclass
class BacktestResult:
    equity: pd.Series        # mark-to-market equity (USD), daily
    returns: pd.Series       # daily simple returns of strategy
    trades: List[Trade]
    buy_hold_equity: pd.Series
    params: dict


def _round_trip_costs(contracts: float, cfg) -> float:
    """Total USD cost for opening + closing a position of `contracts` size.

    Slippage is charged on BOTH legs (entry and exit), commission once per round-trip.
    """
    slip = cfg.slippage_ticks * cfg.tick_value_usd * abs(contracts) * 2.0
    comm = cfg.commission_per_round_trip * abs(contracts)
    return slip + comm


def run_backtest(
    df: pd.DataFrame,
    hilo_n: int = CONFIG.hilo_n,
    atr_period: int = CONFIG.atr_period,
    atr_k: float = CONFIG.atr_k,
    initial_capital: float = CONFIG.initial_capital,
    risk_per_trade: float = CONFIG.risk_per_trade,
    cfg=CONFIG,
    precomputed_bias: pd.Series | None = None,
) -> BacktestResult:
    """Bar-by-bar simulation.

    Logic per bar t (executing on OPEN[t] using signal from t-1):
      1. If a position is open, first check ATR stop intrabar (using High/Low of t).
      2. If no position OR stopped out, check whether t-1 HiLo trend triggers entry.
      3. Mark-to-market equity at CLOSE[t].

    Stop-and-reverse semantics:
      - When trend flips opposite to current position -> close current at OPEN[t]
        and immediately open the opposite direction.
      - When ATR stop is hit -> close at stop price; do NOT reverse automatically.
        Wait for next HiLo flip to re-enter.
    """
    sf = build_signal_frame(df, hilo_n, atr_period, precomputed_bias=precomputed_bias)
    if len(sf) < 2:
        raise ValueError("Not enough data after indicators.")

    dates = sf.index.to_numpy()
    open_ = sf["Open"].to_numpy()
    high = sf["High"].to_numpy()
    low = sf["Low"].to_numpy()
    close = sf["Close"].to_numpy()
    target = sf["target_pos"].to_numpy()
    atr_v = sf["atr"].to_numpy()

    n = len(sf)
    equity = np.empty(n)
    equity[0] = initial_capital
    cash = initial_capital

    pos = 0                  # +1 long, -1 short, 0 flat
    contracts = 0.0
    entry_price = 0.0
    stop_price = 0.0
    entry_idx = -1
    blocked_after_stop = 0   # last trend value at moment of stop-out, blocks re-entry until flip

    trades: List[Trade] = []

    def _close_position(exit_price: float, exit_idx: int, reason: str) -> float:
        """Returns realized P&L (USD)."""
        nonlocal pos, contracts, entry_price, entry_idx
        gross = pos * (exit_price - entry_price) * contracts * cfg.contract_size_lbs
        costs = _round_trip_costs(contracts, cfg)
        net = gross - costs
        trades.append(Trade(
            entry_date=pd.Timestamp(dates[entry_idx]),
            exit_date=pd.Timestamp(dates[exit_idx]),
            direction=pos,
            entry_price=entry_price,
            exit_price=exit_price,
            contracts=contracts,
            pnl_usd=net,
            exit_reason=reason,
            bars_held=exit_idx - entry_idx,
        ))
        pos = 0
        contracts = 0.0
        entry_price = 0.0
        entry_idx = -1
        return net

    def _open_position(direction: int, price: float, idx: int, atr_at_entry: float):
        nonlocal pos, contracts, entry_price, stop_price, entry_idx
        risk_dollars = cash * risk_per_trade
        stop_distance_price = atr_k * atr_at_entry
        if stop_distance_price <= 0:
            return False
        loss_per_contract = stop_distance_price * cfg.contract_size_lbs
        size = risk_dollars / loss_per_contract
        if size <= 0:
            return False
        pos = direction
        contracts = size
        entry_price = price
        entry_idx = idx
        stop_price = entry_price - direction * stop_distance_price
        return True

    for i in range(1, n):
        signal_prev = target[i - 1]

        # --- 1) ATR stop check on intrabar range
        if pos != 0:
            stop_hit = False
            if pos == 1 and low[i] <= stop_price:
                fill = min(open_[i], stop_price) if open_[i] < stop_price else stop_price
                cash += _close_position(fill, i, "stop")
                blocked_after_stop = signal_prev
                stop_hit = True
            elif pos == -1 and high[i] >= stop_price:
                fill = max(open_[i], stop_price) if open_[i] > stop_price else stop_price
                cash += _close_position(fill, i, "stop")
                blocked_after_stop = signal_prev
                stop_hit = True

            if not stop_hit and signal_prev != 0 and signal_prev != pos:
                # Stop-and-reverse: close at this bar's open, then open opposite.
                cash += _close_position(open_[i], i, "flip")
                _open_position(int(signal_prev), open_[i], i, atr_v[i - 1])

        # --- 2) Entry when flat
        if pos == 0 and signal_prev != 0:
            # Don't re-enter same direction we just got stopped on, until HiLo flips.
            if blocked_after_stop != 0 and signal_prev == blocked_after_stop:
                pass
            else:
                _open_position(int(signal_prev), open_[i], i, atr_v[i - 1])
                blocked_after_stop = 0

        # --- 3) Mark-to-market at close
        if pos != 0:
            unrealized = pos * (close[i] - entry_price) * contracts * cfg.contract_size_lbs
            equity[i] = cash + unrealized
        else:
            equity[i] = cash

    # Force-close at end of data
    if pos != 0:
        cash += _close_position(close[-1], n - 1, "end")
        equity[-1] = cash

    eq = pd.Series(equity, index=sf.index, name="equity")
    rets = eq.pct_change().fillna(0.0)
    rets.name = "returns"

    bh = (close / close[0]) * initial_capital
    bh_series = pd.Series(bh, index=sf.index, name="buy_hold_equity")

    return BacktestResult(
        equity=eq,
        returns=rets,
        trades=trades,
        buy_hold_equity=bh_series,
        params={
            "hilo_n": hilo_n,
            "atr_period": atr_period,
            "atr_k": atr_k,
            "initial_capital": initial_capital,
            "risk_per_trade": risk_per_trade,
        },
    )


def trades_to_frame(trades: List[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(columns=[
            "entry_date", "exit_date", "direction", "entry_price",
            "exit_price", "contracts", "pnl_usd", "exit_reason", "bars_held",
        ])
    return pd.DataFrame([t.__dict__ for t in trades])
