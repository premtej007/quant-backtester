"""quant-backtester: a small, lookahead-safe, event-driven backtesting engine."""
from .engine import Backtest, BacktestResult, compare
from .strategy import BuyAndHold, SMACrossover, MeanReversion, Momentum
from . import data, metrics

__all__ = [
    "Backtest", "BacktestResult", "compare",
    "BuyAndHold", "SMACrossover", "MeanReversion", "Momentum",
    "data", "metrics",
]
