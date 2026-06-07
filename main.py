from __future__ import annotations

import json

import pandas as pd

from config import CONFIG, RESULTS_DIR
from src.backtest import run_backtest, trades_to_frame
from src.data import describe, load_prices
from src.metrics import summarize
from src.optimize import walk_forward
from src.plots import (
    plot_equity_vs_buyhold,
    plot_grid_heatmaps,
    plot_signals_on_price,
)
from src.seasonality import monthly_bias


def _print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def _print_dict(d: dict, decimals: int = 4) -> None:
    for k, v in d.items():
        if isinstance(v, float):
            print(f"  {k:<32s} {v:.{decimals}f}")
        else:
            print(f"  {k:<32s} {v}")


def main() -> None:
    _print_section("1) DATA")
    df = load_prices()
    info = describe(df)
    _print_dict(info, decimals=4)

    _print_section("2) WALK-FORWARD GRID SEARCH (train 70% / test 30%)")
    print(f"  Grid: hilo_n={list(CONFIG.grid_n)}  atr_k={list(CONFIG.grid_k_atr)}")
    print(f"  Total combinations: {len(CONFIG.grid_n) * len(CONFIG.grid_k_atr)}")
    wf = walk_forward(df)

    print(f"\n  Best on TRAIN: hilo_n={wf['best_n']}  atr_k={wf['best_k']}  "
          f"Sharpe IS={wf['best_is_sharpe']:.3f}")

    print("\n  Top 5 in-sample combinations:")
    print(wf["grid_in_sample"].head(5).to_string(index=False))

    print("\n  Out-of-sample performance with best train params:")
    _print_dict(wf["test_summary"])

    _print_section("3) FULL-PERIOD BACKTEST (best params from train)")
    bias_full = monthly_bias(
        df,
        min_years=CONFIG.seasonality_min_years,
        threshold=CONFIG.seasonality_threshold,
    ) if CONFIG.seasonality_enabled else None
    final = run_backtest(df, hilo_n=wf["best_n"], atr_k=wf["best_k"],
                         precomputed_bias=bias_full)
    full_summary = summarize(final.equity, final.returns, final.trades)
    _print_dict(full_summary)

    bh_total = float(final.buy_hold_equity.iloc[-1] / final.buy_hold_equity.iloc[0] - 1.0) * 100
    print(f"\n  Buy & Hold SB=F total return: {bh_total:.2f}%")
    print(f"  Strategy total return:         {full_summary['total_return_pct']:.2f}%")

    _print_section("4) ARTIFACTS")
    eq_path = plot_equity_vs_buyhold(
        final.equity, final.buy_hold_equity,
        title=f"HiLo Activator (N={wf['best_n']}, k_atr={wf['best_k']}) vs Buy & Hold SB=F",
    )
    print(f"  equity curve  -> {eq_path}")

    hm_path = plot_grid_heatmaps(wf["grid_in_sample"], wf["grid_out_of_sample"])
    print(f"  heatmap       -> {hm_path}")

    sg_path = plot_signals_on_price(df, hilo_n=wf["best_n"])
    print(f"  signals plot  -> {sg_path}")

    trades_df = trades_to_frame(final.trades)
    trades_path = RESULTS_DIR / "trades.csv"
    trades_df.to_csv(trades_path, index=False)
    print(f"  trades csv    -> {trades_path}")

    eq_csv = RESULTS_DIR / "equity_curve.csv"
    pd.DataFrame({
        "equity": final.equity,
        "buy_hold": final.buy_hold_equity,
        "returns": final.returns,
    }).to_csv(eq_csv)
    print(f"  equity csv    -> {eq_csv}")

    summary_path = RESULTS_DIR / "summary.json"
    with open(summary_path, "w") as fh:
        json.dump({
            "data": info,
            "best_params": {"hilo_n": wf["best_n"], "atr_k": wf["best_k"]},
            "in_sample_sharpe": wf["best_is_sharpe"],
            "out_of_sample_summary": wf["test_summary"],
            "full_period_summary": full_summary,
            "buy_hold_total_return_pct": bh_total,
        }, fh, indent=2, default=float)
    print(f"  summary json  -> {summary_path}")


if __name__ == "__main__":
    main()
