"""The fast book must match the reported engine."""

import pandas as pd

from analytics.fast_engine import engine_returns
from backtest.engine import BacktestEngine


def test_fast_engine_matches_the_reported_book():
    index = pd.bdate_range("2020-01-02", periods=6)
    prices = pd.DataFrame(
        {
            "AAA": [10.0, 10.5, 10.2, 10.8, 11.0, 10.7],
            "BBB": [20.0, 19.5, 19.8, 20.4, 20.1, 20.6],
        },
        index=index,
    )
    weights = pd.DataFrame(
        {
            "AAA": [1.0, 1.0, 0.4, 0.4, 0.0, 0.0],
            "BBB": [0.0, 0.0, 0.6, 0.6, 1.0, 1.0],
        },
        index=index,
    )
    official = BacktestEngine(prices, weights, initial_capital=100_000.0, market="us").run()
    fast = engine_returns(prices, weights)
    pd.testing.assert_series_equal(
        fast.reindex(official.index),
        official["return"],
        check_names=False,
        rtol=1e-10,
        atol=1e-10,
    )
