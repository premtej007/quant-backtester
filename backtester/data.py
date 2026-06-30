"""Price data sources.

Provides a reproducible synthetic generator (geometric Brownian motion with an
optional mean-reverting overlay) plus a CSV loader, so the backtester runs with
zero external data or network access. An optional yfinance loader is included
for real tickers when you run locally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_gbm(
    n: int = 1500,
    start_price: float = 100.0,
    mu: float = 0.08,
    sigma: float = 0.20,
    periods_per_year: int = 252,
    mean_reversion: float = 0.0,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a synthetic OHLCV-style price path.

    Parameters
    ----------
    mu, sigma          : annual drift and volatility.
    mean_reversion     : 0 = pure GBM (trending). Higher values pull log-price
                         back toward its drift line, creating mean-reverting
                         behaviour useful for testing reversion strategies.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / periods_per_year

    log_price = np.log(start_price)
    drift_line = log_price
    prices = np.empty(n)

    for t in range(n):
        shock = rng.normal((mu - 0.5 * sigma ** 2) * dt, sigma * np.sqrt(dt))
        drift_line += (mu - 0.5 * sigma ** 2) * dt
        log_price += shock
        if mean_reversion > 0:
            log_price += mean_reversion * (drift_line - log_price) * dt
        prices[t] = np.exp(log_price)

    idx = pd.bdate_range("2018-01-01", periods=n)
    close = pd.Series(prices, index=idx, name="close")

    # Synthesise plausible OHLCV around the close for completeness.
    intraday = sigma * np.sqrt(dt)
    high = close * (1 + np.abs(rng.normal(0, intraday, n)))
    low = close * (1 - np.abs(rng.normal(0, intraday, n)))
    open_ = close.shift(1).fillna(close.iloc[0])
    volume = rng.integers(1_000_000, 5_000_000, n)

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def load_csv(path: str, date_col: str = "Date", close_col: str = "Close") -> pd.DataFrame:
    """Load a CSV with at least a date column and a close column."""
    df = pd.read_csv(path, parse_dates=[date_col]).set_index(date_col).sort_index()
    df = df.rename(columns={close_col: "close"})
    if "close" not in df.columns:
        raise ValueError(f"no '{close_col}' column found in {path}")
    return df


def load_yfinance(ticker: str, start: str = "2018-01-01", end: str | None = None) -> pd.DataFrame:
    """Load real data via yfinance (optional dependency, needs network)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("install yfinance to use real tickers: pip install yfinance") from exc

    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df.columns = [c.lower() for c in df.columns]
    return df
