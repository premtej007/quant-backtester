"""Event-driven backtest engine.

The engine takes a price frame and a strategy, applies a one-bar execution lag
(trade on the next bar after a signal) to avoid look-ahead bias, charges linear
transaction costs and slippage on every change in position, and returns an
equity curve plus a full set of performance statistics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import metrics
from .strategy import Strategy


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series          # equity curve, starts at initial_capital
    returns: pd.Series         # periodic net strategy returns
    weights: pd.Series         # realised (lagged) target weights
    stats: dict = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [f"{self.name}"]
        for k, v in self.stats.items():
            pct = k in {"Total Return", "CAGR", "Volatility", "Max Drawdown", "Hit Rate"}
            lines.append(f"  {k:<14}{v:>10.2%}" if pct else f"  {k:<14}{v:>10.2f}")
        return "\n".join(lines)


class Backtest:
    def __init__(
        self,
        data: pd.DataFrame,
        strategy: Strategy,
        initial_capital: float = 100_000.0,
        cost_bps: float = 1.0,        # commission per side, basis points of traded notional
        slippage_bps: float = 0.5,    # modelled slippage per side
        risk_free: float = 0.0,
        periods_per_year: int = 252,
    ):
        if "close" not in data.columns:
            raise ValueError("data must contain a 'close' column")
        self.data = data
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.cost_rate = (cost_bps + slippage_bps) / 1e4
        self.risk_free = risk_free
        self.ppy = periods_per_year

    def run(self) -> BacktestResult:
        close = self.data["close"].astype(float)
        asset_ret = close.pct_change().fillna(0.0)

        # Signal computed at bar t is executed at t+1 -> lag the weights.
        target = self.strategy.generate_weights(close)
        realised_w = target.shift(1).fillna(0.0)

        # Transaction cost is proportional to the change in position.
        turnover = realised_w.diff().abs().fillna(realised_w.abs())
        cost = turnover * self.cost_rate

        strat_ret = realised_w * asset_ret - cost
        equity = self.initial_capital * (1.0 + strat_ret).cumprod()

        stats = metrics.summary(strat_ret, equity, self.risk_free, self.ppy)
        stats["Turnover"] = float(turnover.sum())
        stats["# Trades"] = int((realised_w.diff().fillna(0) != 0).sum())

        return BacktestResult(
            name=self.strategy.name,
            equity=equity,
            returns=strat_ret,
            weights=realised_w,
            stats=stats,
        )


def compare(results: list[BacktestResult]) -> pd.DataFrame:
    """Stack the stats of several runs into a comparison table."""
    return pd.DataFrame({r.name: r.stats for r in results}).T
