"""Trading strategies.

A strategy maps a close-price series to a series of **target weights** in
[-1, 1] (fraction of capital; negative = short). Weights are computed using
information available *up to and including* each bar; the engine then lags them
by one bar before applying returns, so there is no look-ahead bias.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class Strategy:
    name = "base"

    def generate_weights(self, close: pd.Series) -> pd.Series:
        raise NotImplementedError


@dataclass
class BuyAndHold(Strategy):
    name: str = "Buy & Hold"

    def generate_weights(self, close: pd.Series) -> pd.Series:
        return pd.Series(1.0, index=close.index)


@dataclass
class SMACrossover(Strategy):
    """Trend following: long when fast SMA is above slow SMA."""
    fast: int = 20
    slow: int = 100
    allow_short: bool = False
    name: str = "SMA Crossover"

    def generate_weights(self, close: pd.Series) -> pd.Series:
        fast = close.rolling(self.fast).mean()
        slow = close.rolling(self.slow).mean()
        w = np.where(fast > slow, 1.0, -1.0 if self.allow_short else 0.0)
        return pd.Series(w, index=close.index).fillna(0.0)


@dataclass
class MeanReversion(Strategy):
    """Z-score mean reversion: fade deviations from a rolling mean.

    weight = -clip(z / z_cap, -1, 1), so the position grows as price moves
    away from its mean and flips sign across the mean.
    """
    lookback: int = 20
    z_cap: float = 2.0
    name: str = "Mean Reversion"

    def generate_weights(self, close: pd.Series) -> pd.Series:
        ma = close.rolling(self.lookback).mean()
        sd = close.rolling(self.lookback).std(ddof=0)
        z = (close - ma) / sd.replace(0, np.nan)
        w = -(z / self.z_cap).clip(-1.0, 1.0)
        return w.fillna(0.0)


@dataclass
class Momentum(Strategy):
    """Time-series momentum: hold the sign of the trailing return."""
    lookback: int = 60
    allow_short: bool = True
    name: str = "Momentum"

    def generate_weights(self, close: pd.Series) -> pd.Series:
        trailing = close.pct_change(self.lookback)
        if self.allow_short:
            w = np.sign(trailing)
        else:
            w = (trailing > 0).astype(float)
        return pd.Series(w, index=close.index).fillna(0.0)
