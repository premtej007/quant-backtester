"""End-to-end demo: generate data, run several strategies, print a comparison
table, and save an equity-curve + drawdown chart.

Run from the repo root:
    python examples/run_backtest.py
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

# allow running as a script without installing the package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester import (
    Backtest, compare, data,
    BuyAndHold, SMACrossover, MeanReversion, Momentum,
)
from backtester.metrics import drawdown_series


def main() -> None:
    # A mildly mean-reverting path so trend and reversion strategies differ.
    prices = data.generate_gbm(n=1500, mu=0.10, sigma=0.22,
                               mean_reversion=3.0, seed=7)

    strategies = [
        BuyAndHold(),
        SMACrossover(fast=20, slow=100),
        MeanReversion(lookback=20, z_cap=2.0),
        Momentum(lookback=60, allow_short=True),
    ]

    results = [Backtest(prices, s, cost_bps=1.0, slippage_bps=0.5).run()
               for s in strategies]

    for r in results:
        print(r)
        print()

    table = compare(results)
    print("=== comparison ===")
    with __import__("pandas").option_context("display.float_format", "{:.3f}".format):
        print(table)

    os.makedirs("data", exist_ok=True)
    table.to_csv("data/results.csv")

    # --- plot equity curves + drawdowns ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for r in results:
        ax1.plot(r.equity.index, r.equity.values, label=r.name, linewidth=1.3)
    ax1.set_title("Equity Curves (initial capital = 100,000)")
    ax1.set_ylabel("Equity")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    for r in results:
        dd = drawdown_series(r.equity)
        ax2.plot(dd.index, dd.values, label=r.name, linewidth=1.0)
    ax2.set_title("Drawdown")
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = "data/equity_curves.png"
    fig.savefig(out, dpi=130)
    print(f"\nsaved chart -> {out}")
    print("saved table -> data/results.csv")


if __name__ == "__main__":
    main()
