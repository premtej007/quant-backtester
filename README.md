# quant-backtester

A small, dependency-light **event-driven backtesting engine** in Python for
testing systematic trading strategies. It is explicitly **look-ahead safe**,
charges realistic transaction costs and slippage, and reports a full set of
risk-adjusted performance statistics.

![equity curves](assets/equity_curves.png)

## Why this project

A backtester is only useful if it is honest. The two ways people fool themselves
— look-ahead bias and ignored trading costs — are handled here by construction:

* **No look-ahead.** A signal computed on bar `t` is executed on bar `t+1`; the
  engine lags every weight by one bar before applying returns.
* **Costs by construction.** Linear commission + slippage are charged on every
  change in position, proportional to turnover.

The result is a framework that makes strategies look as good as they actually
are, and no better.

## Features

* Event-driven engine with one-bar execution lag (no look-ahead).
* Long/short target-weight strategies in `[-1, 1]`.
* Transaction cost + slippage model (basis points per side).
* Metrics: total return, CAGR, annual volatility, **Sharpe**, **Sortino**,
  **max drawdown**, Calmar, hit rate, turnover, trade count.
* Built-in strategies: Buy & Hold, SMA Crossover, Z-score Mean Reversion,
  Time-series Momentum.
* Reproducible synthetic data generator (GBM with optional mean reversion) so it
  runs with **no network or external data**; optional yfinance loader for real
  tickers.

## Quick start

```bash
pip install -r requirements.txt
python examples/run_backtest.py     # runs 4 strategies, prints stats, saves chart
pytest -q                           # run the test suite
```

## Usage

```python
from backtester import Backtest, SMACrossover, data

prices = data.generate_gbm(n=1500, mu=0.10, sigma=0.22, seed=7)
result = Backtest(prices, SMACrossover(fast=20, slow=100),
                  cost_bps=1.0, slippage_bps=0.5).run()

print(result)                 # formatted stats
print(result.stats["Sharpe"])
result.equity.plot()          # equity curve
```

Use a real ticker (local, needs `yfinance`):

```python
from backtester import data, Backtest, Momentum
prices = data.load_yfinance("AAPL", start="2018-01-01")
print(Backtest(prices, Momentum(lookback=60)).run())
```

## Writing a strategy

Subclass `Strategy` and return target weights from a close-price series. The
engine handles lagging, costs, and accounting.

```python
import pandas as pd
from backtester.strategy import Strategy

class Breakout(Strategy):
    name = "Breakout"
    def __init__(self, window=55):
        self.window = window
    def generate_weights(self, close: pd.Series) -> pd.Series:
        high = close.rolling(self.window).max()
        return (close >= high).astype(float)   # long on new highs
```

## Layout

```
backtester/
    data.py        synthetic GBM generator, CSV / yfinance loaders
    strategy.py    Strategy base + 4 strategies
    engine.py      Backtest engine, BacktestResult, compare()
    metrics.py     Sharpe, Sortino, drawdown, Calmar, ...
examples/
    run_backtest.py
tests/
    test_metrics.py
```

## Notes & honest caveats

* The synthetic generator is for *plumbing* validation, not alpha discovery — a
  strategy that "works" on random data is meaningless. Plug in real data via the
  loaders to evaluate anything seriously.
* The cost model is linear; market impact and borrow costs are not modelled.
* Single-asset by design. Multi-asset portfolios are a natural next extension.

## License

MIT
