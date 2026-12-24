"""Same next-close book as BacktestEngine, without a Python loop over every name.

A session is still marked at that close. The prior session's target is filled
at this close, and only a changed target is traded. Costs are the same Tiger
schedule. The reported result is checked against BacktestEngine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.costs import trade_cost
from factors.point_in_time import local_session_prices


def engine_returns(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    initial_capital: float = 100_000.0,
    market: str = "us",
) -> pd.Series:
    """Net daily return of the next-close book."""
    prices = local_session_prices(prices)
    weights = weights.reindex(index=prices.index, columns=prices.columns).fillna(0.0)
    marks = prices.ffill().to_numpy(dtype=float)
    target = weights.to_numpy(dtype=float)
    dates = prices.index
    shares = np.zeros(marks.shape[1], dtype=float)
    cash = float(initial_capital)
    last_signal = None
    previous_equity = float(initial_capital)
    returns = np.zeros(len(dates), dtype=float)

    for i in range(len(dates)):
        mark = marks[i]
        if i >= 1:
            signal = target[i - 1]
            changed = last_signal is None or not np.array_equal(signal, last_signal)
            if changed and float(np.abs(signal).sum()) > 0:
                held_value = _held_value(shares, mark)
                equity_marked = cash + held_value
                desired = np.zeros_like(shares)
                tradable = (signal != 0) & np.isfinite(mark) & (mark > 0)
                desired[tradable] = signal[tradable] * equity_marked / mark[tradable]
                cash, shares = _trade(cash, shares, desired, mark, dates[i], market)
                last_signal = signal.copy()
            elif changed:
                cash, shares = _trade(
                    cash, shares, np.zeros_like(shares), mark, dates[i], market
                )
                last_signal = signal.copy()

        equity = cash + _held_value(shares, mark)
        if i == 0:
            equity = float(initial_capital)
            returns[i] = 0.0
        else:
            returns[i] = equity / previous_equity - 1.0
        previous_equity = equity

    return pd.Series(returns, index=dates, name="return")


def _held_value(shares: np.ndarray, mark: np.ndarray) -> float:
    held = shares != 0
    if not held.any():
        return 0.0
    prices = mark[held]
    if np.any(~np.isfinite(prices) | (prices <= 0)):
        bad = np.flatnonzero(held)[np.flatnonzero(~np.isfinite(prices) | (prices <= 0))[0]]
        raise ValueError(f"column {bad} is held and has no price to mark.")
    return float(np.dot(shares[held], prices))


def _trade(
    cash: float,
    shares: np.ndarray,
    desired: np.ndarray,
    mark: np.ndarray,
    day: pd.Timestamp,
    market: str,
) -> tuple[float, np.ndarray]:
    delta = desired - shares
    cost = 0.0
    traded_cash = 0.0
    for j in np.flatnonzero(np.abs(delta) >= 1e-12):
        price = mark[j]
        if not np.isfinite(price) or price <= 0:
            continue
        quantity = float(delta[j])
        trade_value = abs(quantity) * float(price)
        side = "buy" if quantity > 0 else "sell"
        cost += trade_cost(abs(quantity), trade_value, side, day, market)
        traded_cash += quantity * float(price)
    cash = cash - traded_cash - cost
    return cash, desired.copy()
