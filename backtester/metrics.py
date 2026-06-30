"""Risk and performance metrics for strategy return series.

All functions take a pandas Series of *periodic* (e.g. daily) simple returns and
assume `periods_per_year` observations per year for annualisation (252 for daily
equity data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def total_return(returns: pd.Series) -> float:
    return float((1.0 + returns).prod() - 1.0)


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    n = len(returns)
    if n == 0:
        return 0.0
    growth = (1.0 + returns).prod()
    if growth <= 0:
        return -1.0
    return float(growth ** (periods_per_year / n) - 1.0)


def annual_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0,
                 periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio. `risk_free` is an annual rate."""
    if len(returns) < 2:
        return 0.0
    rf_per_period = risk_free / periods_per_year
    excess = returns - rf_per_period
    sd = excess.std(ddof=1)
    if not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0,
                  periods_per_year: int = TRADING_DAYS) -> float:
    """Like Sharpe but penalises only downside deviation."""
    rf_per_period = risk_free / periods_per_year
    excess = returns - rf_per_period
    downside = excess[excess < 0]
    dd = np.sqrt((downside ** 2).mean()) if len(downside) else 0.0
    if dd == 0:
        return 0.0
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Drawdown at each point relative to the running peak (<= 0)."""
    running_max = equity.cummax()
    return equity / running_max - 1.0


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown_series(equity).min())


def calmar_ratio(returns: pd.Series, equity: pd.Series,
                 periods_per_year: int = TRADING_DAYS) -> float:
    mdd = abs(max_drawdown(equity))
    if mdd == 0:
        return 0.0
    return float(cagr(returns, periods_per_year) / mdd)


def hit_rate(returns: pd.Series) -> float:
    active = returns[returns != 0]
    if len(active) == 0:
        return 0.0
    return float((active > 0).mean())


def summary(returns: pd.Series, equity: pd.Series,
            risk_free: float = 0.0,
            periods_per_year: int = TRADING_DAYS) -> dict:
    """Bundle the headline stats into an ordered dict."""
    return {
        "Total Return":  total_return(returns),
        "CAGR":          cagr(returns, periods_per_year),
        "Volatility":    annual_volatility(returns, periods_per_year),
        "Sharpe":        sharpe_ratio(returns, risk_free, periods_per_year),
        "Sortino":       sortino_ratio(returns, risk_free, periods_per_year),
        "Max Drawdown":  max_drawdown(equity),
        "Calmar":        calmar_ratio(returns, equity, periods_per_year),
        "Hit Rate":      hit_rate(returns),
    }
