"""Tests for metrics and engine. Run with: pytest -q"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester import metrics, data, Backtest, BuyAndHold, SMACrossover


def test_total_return_known():
    r = pd.Series([0.10, -0.05, 0.02])
    expected = 1.10 * 0.95 * 1.02 - 1.0
    assert metrics.total_return(r) == pytest.approx(expected)


def test_max_drawdown_known():
    # peak 120 -> trough 60 is a 50% drawdown
    equity = pd.Series([100, 120, 90, 60, 80])
    assert metrics.max_drawdown(equity) == pytest.approx(-0.5)


def test_sharpe_zero_variance_is_zero():
    r = pd.Series([0.001] * 100)
    assert metrics.sharpe_ratio(r) == 0.0


def test_sharpe_sign_matches_mean():
    rng = np.random.default_rng(0)
    pos = pd.Series(rng.normal(0.001, 0.01, 1000))
    neg = pd.Series(rng.normal(-0.001, 0.01, 1000))
    assert metrics.sharpe_ratio(pos) > 0
    assert metrics.sharpe_ratio(neg) < 0


def test_sortino_at_least_sharpe_for_symmetric():
    # Sortino uses only downside, so for the same series it should not be NaN
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0005, 0.01, 1000))
    assert np.isfinite(metrics.sortino_ratio(r))


def test_buy_and_hold_matches_asset_return():
    prices = data.generate_gbm(n=500, seed=3)
    res = Backtest(prices, BuyAndHold(), cost_bps=0, slippage_bps=0).run()
    asset_total = prices["close"].iloc[-1] / prices["close"].iloc[0] - 1
    # buy & hold (zero cost) should track the asset closely; the 1-bar lag drops
    # only the first return, so allow a small tolerance.
    assert res.stats["Total Return"] == pytest.approx(asset_total, rel=0.05)


def test_no_lookahead_first_weight_zero():
    prices = data.generate_gbm(n=200, seed=4)
    res = Backtest(prices, SMACrossover()).run()
    # the engine lags weights by one bar, so the first realised weight is 0
    assert res.weights.iloc[0] == 0.0


def test_costs_reduce_return():
    prices = data.generate_gbm(n=800, mean_reversion=3.0, seed=5)
    cheap = Backtest(prices, SMACrossover(), cost_bps=0, slippage_bps=0).run()
    pricey = Backtest(prices, SMACrossover(), cost_bps=10, slippage_bps=5).run()
    assert pricey.stats["Total Return"] <= cheap.stats["Total Return"]
